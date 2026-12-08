# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Generate teacher traces with a vLLM TextSeal logits processor.

attack/generate_traces.py calls run_stage1_vllm for the clean, wm_train and wm_bank phases. Each output row holds
the rendered prompt and the response (read by fine-tuning and by the gradient code), the reference solution (read
by filter_traces.py) and the generated token ids (read when the baseline's φ corpora are built).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# Must precede the vLLM import.
# Spawned workers avoid the CUDA re-initialization errors that forked ones can hit.
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torch
from vllm import LLM, SamplingParams

from .._prf import DUAL_KEY_OFFSET, fast_prf_dual
from .config import GenerationConfig, allow_remote_code
from .data.base import DatasetExample
from .prompts import PromptBuilder, system_prompt_for
from .dataset_providers import (
    _get_provider,
    _extract_gsm8k_solution,
    _needs_think_prefix,
    _template_adds_think_prefix,
    _prepare_prompt,
)
from .env import set_global_seed
from .io import write_json
from .tokenization import load_tokenizer


def _make_v1_base_mixin():
    """Return vLLM's v1 BatchUpdate and LogitsProcessor classes."""
    from vllm.v1.sample.logits_processor.interface import (
        BatchUpdate,
        LogitsProcessor,
    )

    return BatchUpdate, LogitsProcessor


def _v1_update_state_impl(self, batch_update):
    """Keep self.req_state (batch index -> prompt ids, output ids) in step with vLLM's batch changes.

    The output list is vLLM's own, which it extends in place, so the stored reference stays current.
    """
    if batch_update is None:
        return
    from vllm.v1.sample.logits_processor.interface import MoveDirectionality

    # vLLM's required order: removed, then added, then moved.
    for index in batch_update.removed:
        self.req_state.pop(index, None)
    for index, _params, prompt_tok_ids, output_tok_ids in batch_update.added:
        self.req_state[index] = (prompt_tok_ids or [], output_tok_ids)
    for a_idx, b_idx, direction in batch_update.moved:
        a_state = self.req_state.pop(a_idx, None)
        b_state = self.req_state.pop(b_idx, None)
        if a_state is not None:
            self.req_state[b_idx] = a_state
        if b_state is not None and direction == MoveDirectionality.SWAP:
            self.req_state[a_idx] = b_state


def _gather_batch_contexts(req_state, ngram, device, max_batch_idx):
    """Return the batch indices and a [N, ngram] tensor of each request's PRF context, its last ngram tokens.

    An output shorter than ngram is preceded by the end of its prompt, then left-padded with token 0 if needed.
    Indices with no logits row are skipped.
    """
    valid_indices = []
    contexts = []
    for bi in sorted(req_state.keys()):
        if bi >= max_batch_idx:
            continue
        prompt_ids, output_ids = req_state[bi]
        n_out = len(output_ids)
        if n_out >= ngram:
            ctx = list(output_ids[-ngram:])
        else:
            n_need = ngram - n_out
            n_prompt = len(prompt_ids)
            if n_prompt >= n_need:
                ctx = list(prompt_ids[-n_need:]) + list(output_ids)
            else:
                ctx = [0] * (n_need - n_prompt) + list(prompt_ids) + list(output_ids)
        valid_indices.append(bi)
        contexts.append(ctx)
    if not valid_indices:
        return None, None
    ng_batch = torch.tensor(contexts, dtype=torch.long, device=device)
    return valid_indices, ng_batch


def make_textseal_v1_processor_class(
    secret_key: int,
    secret_key_b: int,
    gumbel_val: float,
    ngram: int,
    temperature: float = 0.7,
    top_p: float = 0.95,
):
    """Return a vLLM v1 logits-processor class that picks every token with TextSeal.

    vLLM instantiates processor classes itself, so the keys and sampling settings are bound as class attributes.
    """
    BatchUpdate, LogitsProcessor = _make_v1_base_mixin()

    class TextSealV1(LogitsProcessor):
        _secret_key = secret_key
        _secret_key_b = secret_key_b
        _gumbel_val = gumbel_val
        _ngram = ngram
        _temperature = temperature
        _top_p = top_p

        def __init__(self, vllm_config, device: torch.device, is_pin_memory: bool):
            self.req_state: dict[int, tuple[list[int], list[int]]] = {}

        def is_argmax_invariant(self) -> bool:
            """False: the processor changes the greedy choice, so vLLM must also apply it to greedy requests."""
            return False

        def update_state(self, batch_update: BatchUpdate | None) -> None:
            _v1_update_state_impl(self, batch_update)

        def apply(self, logits: torch.Tensor) -> torch.Tensor:
            """Pick each request's next token with TextSeal and force it by masking every other logit.

            The token maximizes r ** (1 / p) over the 1,024 most likely tokens: p is its probability after temperature
            and top-p, r its PRF value under key a (with probability gumbel_val) or key b, so the choice is fixed by key
            and context. For uniform r this samples from p renormalized over those 1,024 tokens. It equals sampling
            from p only when the top-p nucleus has at most 1,024 tokens; otherwise lower-ranked tokens of the nucleus
            can never be chosen. The research code that generated the paper's traces applies the same cap.
            """
            indices, ng_batch = _gather_batch_contexts(self.req_state, self._ngram, logits.device, logits.shape[0])
            if indices is None:
                return logits

            N = len(indices)
            dev = logits.device
            idx_t = torch.tensor(indices, device=dev)
            batch_logits = logits[idx_t]

            # vLLM decodes greedily (temperature 0), so temperature and top-p are applied here.
            probs = torch.softmax(batch_logits / max(self._temperature, 1e-8), dim=-1)
            ps, pi = torch.sort(probs, descending=True, dim=-1)
            cs = torch.cumsum(ps, dim=-1)
            # Top-p: zero a token once the total probability of the tokens ranked above it reaches top_p.
            ps[(cs - ps) >= self._top_p] = 0.0
            ps.div_(ps.sum(dim=-1, keepdim=True) + 1e-30)

            # Only the 1,024 most likely tokens are hashed and can be chosen: exact when the nucleus is no larger.
            na = min(1024, ps.shape[-1])
            ps_t = ps[:, :na]
            pi_t = pi[:, :na]

            r_a, r_b = fast_prf_dual(ng_batch, pi_t, self._secret_key, self._secret_key_b)
            # Each token uses key a with probability gumbel_val, otherwise key b.
            use_a = torch.rand(N, device=dev) < self._gumbel_val
            r = torch.where(use_a.unsqueeze(-1), r_a, r_b)

            # argmax of log(r) / p is argmax of r ** (1 / p); a token with p = 0 cannot win.
            sc = torch.log(r + 1e-30) / (ps_t + 1e-30)
            wl = torch.argmax(sc, dim=-1)
            wt = pi_t[torch.arange(N, device=dev), wl]

            # Force the chosen token; greedy decoding then emits it.
            logits[idx_t] = -1e9
            logits[idx_t, wt] = 0.0
            return logits

    return TextSealV1


def run_stage1_vllm(
    cfg: GenerationConfig,
    tp_size: int = 1,
    gpu_memory_utilization: float = 0.90,
    resume_from: int = 0,
) -> Path:
    """Generate the trace file for cfg and return its path.

    Each stored prompt is the teacher's chat template with the dataset's system prompt, the same rendering that
    detector/query_suspect.py gives the suspects. Rows are appended chunk by chunk, so an interrupted run can resume.
    """
    set_global_seed(cfg.seed)

    if cfg.prompts_file and not Path(cfg.prompts_file).is_file():
        raise FileNotFoundError(f"prompts_file does not exist: {cfg.prompts_file}")
    if cfg.prompts_file:
        dataset_rows: list[DatasetExample] = []
        with open(cfg.prompts_file, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                dataset_rows.append(DatasetExample(prompt=obj["prompt"], solution=obj.get("solution")))
        # Keep the first max_examples prompts: for wm_bank, the bank block of prompts_test, before the query block.
        if cfg.max_examples and len(dataset_rows) > cfg.max_examples:
            dataset_rows = dataset_rows[: cfg.max_examples]
        print(f"  Loaded {len(dataset_rows)} examples from prompts_file: {cfg.prompts_file}")
    else:
        provider = _get_provider(cfg.dataset)
        dataset_rows = list(provider.load(cfg.split, cfg.max_examples))
        print(f"  Loaded {len(dataset_rows)} examples from {cfg.dataset}")

    if len(dataset_rows) == 0:
        raise RuntimeError("No dataset examples loaded")

    # Resume by source index because overlong prompts may have been dropped.
    resume_idx = resume_from
    if resume_from > 0 and cfg.output_jsonl.exists():
        last_idx = None
        with cfg.output_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "_ds_idx" in obj:
                    last_idx = obj["_ds_idx"]
        if last_idx is not None:
            resume_idx = last_idx + 1
    if resume_idx > 0:
        if resume_idx >= len(dataset_rows):
            print(
                f"  Resume: all {len(dataset_rows)} examples already generated (next idx {resume_idx}), nothing to do."
            )
            return cfg.output_jsonl
        dataset_rows = list(enumerate(dataset_rows))[resume_idx:]
        print(f"  Resuming from dataset index {resume_idx}, {len(dataset_rows)} remaining")
    else:
        dataset_rows = list(enumerate(dataset_rows))

    tokenizer = load_tokenizer(cfg.teacher, padding_side="left")

    logits_processor_cls = None
    use_greedy = False

    # A negative secret_key_b selects the default second key, secret_key + DUAL_KEY_OFFSET, as the detectors assume.
    key_b = cfg.secret_key_b if cfg.secret_key_b >= 0 else cfg.secret_key + DUAL_KEY_OFFSET
    if cfg.method == "textseal":
        logits_processor_cls = make_textseal_v1_processor_class(
            secret_key=cfg.secret_key,
            secret_key_b=key_b,
            gumbel_val=cfg.gumbel_val,
            ngram=cfg.ngram,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
        )
        use_greedy = True
    elif cfg.method == "control":
        # Plain sampling without a watermark: the clean traces for θ_ref.
        pass
    else:
        raise ValueError(f"Unsupported method: {cfg.method}")

    # The context holds max_new_tokens plus this prompt budget; longer prompts are dropped below.
    prompt_token_budget = 6144
    max_model_len = cfg.max_new_tokens + prompt_token_budget

    builder = PromptBuilder(system_prompt=system_prompt_for(cfg.dataset))
    # Prefill <think> for R1-style Qwen teachers; for Qwen3 thinking and QwQ teachers the chat template adds it.
    add_think = _needs_think_prefix(cfg.teacher.name)
    add_think_to_response = add_think or _template_adds_think_prefix(cfg.teacher.name)

    prompts: list[str] = []
    payloads: list[dict] = []
    solutions: list[str | None] = []
    ds_indices: list[int] = []

    for ds_idx, example in dataset_rows:
        rendered, payload = _prepare_prompt(builder, tokenizer, example)
        # The teacher sees the prefill; the stored prompt (payload) is the rendering without it.
        prompt_text = rendered + ("<think>" if add_think else "")
        prompts.append(prompt_text)
        payloads.append(payload)
        ds_indices.append(ds_idx)

        # The reference answer goes into the row; filter_traces.py checks the teacher's answer against it.
        sol = None
        if cfg.prompts_file and Path(cfg.prompts_file).is_file():
            sol = example.solution
        elif cfg.dataset == "gsm8k":
            # GSM8K answers end in "#### <number>"; keep only the number.
            if example.solution is None:
                raise ValueError("GSM8K example missing solution text")
            sol = _extract_gsm8k_solution(example.solution)
        elif example.solution is not None:
            sol = example.solution
        solutions.append(sol)

    # Drop prompts that leave no room for max_new_tokens (8 tokens to spare); kept rows keep their source index.
    input_budget = max_model_len - cfg.max_new_tokens - 8
    kept_prompts: list[str] = []
    kept_payloads: list[dict] = []
    kept_solutions: list[str | None] = []
    kept_indices: list[int] = []
    n_dropped = 0
    for pt, pl, sol, di in zip(prompts, payloads, solutions, ds_indices, strict=True):
        n_tok = len(tokenizer(pt, add_special_tokens=False)["input_ids"])
        if n_tok > input_budget:
            n_dropped += 1
            continue
        kept_prompts.append(pt)
        kept_payloads.append(pl)
        kept_solutions.append(sol)
        kept_indices.append(di)
    if n_dropped:
        print(f"  Dropped {n_dropped} prompts exceeding input budget ({input_budget} tokens)")
    prompts, payloads, solutions, ds_indices = kept_prompts, kept_payloads, kept_solutions, kept_indices
    if not prompts:
        raise RuntimeError("All prompts exceeded the input token budget")

    # TextSeal applies temperature/top-p before forcing the selected token.
    if use_greedy:
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=cfg.max_new_tokens,
            repetition_penalty=cfg.repetition_penalty,
            skip_special_tokens=True,
        )
    else:
        do_sample = cfg.temperature > 0
        sampling_params = SamplingParams(
            temperature=cfg.temperature if do_sample else 0.0,
            top_p=cfg.top_p if do_sample else 1.0,
            max_tokens=cfg.max_new_tokens,
            repetition_penalty=cfg.repetition_penalty,
            skip_special_tokens=True,
        )

    print(
        f"  Loading vLLM model: {cfg.teacher.name} "
        f"(tp={tp_size}, mem={gpu_memory_utilization}, max_model_len={max_model_len})"
    )
    llm_kwargs = dict(
        model=cfg.teacher.name,
        tensor_parallel_size=tp_size,
        dtype=cfg.teacher.dtype,
        gpu_memory_utilization=gpu_memory_utilization,
        trust_remote_code=allow_remote_code(cfg.teacher.name),
        max_model_len=max_model_len,
        seed=cfg.seed,
        disable_custom_all_reduce=True,
    )
    if logits_processor_cls is not None:
        llm_kwargs["logits_processors"] = [logits_processor_cls]
    llm = LLM(**llm_kwargs)

    cfg.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    # Rows are written after each chunk, so a killed job loses at most one chunk.
    chunk_size = int(getattr(cfg, "write_chunk_size", 0) or 256)

    def _row_for(output, payload, solution, ds_idx) -> dict:
        """One output row: response, reference solution, generated token ids, source index and rendered prompt.

        token_ids are the exact sampled tokens; the φ corpora use them instead of re-tokenizing the response.
        """
        response_text = output.outputs[0].text.strip()
        # The opening <think> was part of the prompt, so the output lacks it; the stored response starts with it.
        if add_think_to_response:
            response_text = "<think>" + response_text
        row = {
            "response": response_text,
            "solution": solution,
            "token_ids": list(output.outputs[0].token_ids),
            "_ds_idx": ds_idx,
        }
        row.update(payload)
        return row

    def _flush(rows: list[dict], first: bool) -> None:
        """Write rows to the output file; the first chunk of a fresh run truncates it, later chunks append."""
        mode = "a" if (resume_from > 0 or not first) else "w"
        with cfg.output_jsonl.open(mode, encoding="utf-8") as handle:
            for row in rows:
                json.dump(row, handle, ensure_ascii=False)
                handle.write("\n")

    n_total = len(prompts)
    written = 0
    print(f"  Generating {n_total} traces in chunks of {chunk_size} (max_tokens={cfg.max_new_tokens})...")
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        outputs = llm.generate(prompts[start:end], sampling_params)
        rows = [
            _row_for(o, payloads[start + i], solutions[start + i], ds_indices[start + i]) for i, o in enumerate(outputs)
        ]
        _flush(rows, first=(start == 0))
        written += len(rows)

        # Settings and progress, rewritten after each chunk ("complete" turns true after the last one).
        write_json(
            cfg.metadata_path,
            {
                "dataset": cfg.dataset,
                "split": cfg.split,
                "method": cfg.method,
                "num_examples": resume_from + written,
                "resumed_from": resume_from,
                "backend": "vllm",
                "tp_size": tp_size,
                "complete": written == n_total,
                "max_new_tokens": cfg.max_new_tokens,
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "repetition_penalty": cfg.repetition_penalty,
                "seed": cfg.seed,
                "teacher": cfg.teacher.name,
                "ngram": cfg.ngram,
                "secret_key": cfg.secret_key,
                "secret_key_b": key_b,
                "gumbel_val": cfg.gumbel_val,
                "gamma": cfg.gamma,
                "system_prompt": builder.system_prompt,
            },
        )
        print(f"  Flushed chunk {start}-{end} → {cfg.output_jsonl} (total written this run: {written}/{n_total})")

    del llm
    import gc

    gc.collect()
    torch.cuda.empty_cache()

    print(f"  Wrote {written} traces to {cfg.output_jsonl} (total: {resume_from + written})")
    return cfg.output_jsonl
