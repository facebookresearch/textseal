# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
WM-Basin (arXiv:2610.37266): the computations behind DistillationDetector's WM-Basin test (detect_wmbasin).

A set of answers gives one vector: the mean over the answers of the gradient of log p(answer | prompt) with respect to
the LoRA weights of a probe model, randomly projected to `dim` coordinates (mean_gradient). The teacher's answers under
each key of a bank, the true key and K - 1 decoys, give one vector per key. The suspect's vector and the bank's are
centred on the mean of clean models' vectors and lose their top principal directions (fit_dehub), and the true key's
rank among the K keys gives p = rank / K (rank_test).
"""

import functools
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=8)
def _sha256(path: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns  # cache keys: a rewritten file is hashed again
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(adapter) -> str:
    """
    The first 8 hex digits of the sha256 of the adapter's weights (adapter_model.safetensors) and configuration
    (adapter_config.json: lora_alpha, use_rslora, r, target modules... change the effective weights), the
    configuration with its keys sorted and its lists of names sorted (PEFT saves target_modules from a set).
    """
    path = Path(adapter) / "adapter_model.safetensors"
    stat = path.stat()
    config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    config = {k: sorted(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else v
              for k, v in config.items()}
    weights = _sha256(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    return hashlib.sha256(f"{weights}\n{json.dumps(config, sort_keys=True)}".encode()).hexdigest()[:8]


def load_probe(base_model: str, adapter: str, device) -> torch.nn.Module:
    """base_model with the LoRA adapter in float32, in eval mode (no dropout), with only the LoRA weights trainable."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.bfloat16, device_map=device, use_cache=False)
    try:  # an adapter saved with a larger vocabulary than the base model's embeddings
        n_vocab = len(AutoTokenizer.from_pretrained(adapter))
    except (OSError, ValueError, TypeError) as e:  # no (readable) tokenizer saved with the adapter
        logger.debug("no tokenizer with the adapter %s (%s)", adapter, e)
    else:
        if model.get_input_embeddings().weight.shape[0] < n_vocab:
            model.resize_token_embeddings(n_vocab)
    model = PeftModel.from_pretrained(model, str(adapter)).float().eval()
    for name, param in model.named_parameters():
        param.requires_grad = "lora_A" in name or "lora_B" in name
    return model


def param_order(model) -> tuple[list[tuple[str, int]], int]:
    """The trainable weights in name order with their sizes, and their total: vectors are flattened in this order."""
    order = [(name, param.numel()) for name, param in sorted(model.named_parameters()) if param.requires_grad]
    return order, sum(numel for _, numel in order)


class BlockProjector:
    """
    Random ±1 projection, divided by sqrt(dim), with the signs of each block of columns drawn from seed + block index
    on the CPU (the same map on any device). Slow for large models; for CPUs and machines without fast_jl.
    """

    backend = "block"
    MAX_ELEMS = 1 << 28  # signs per block

    def __init__(self, n_params: int, dim: int, seed: int, device):
        self.n_params, self.dim, self.seed, self.device = n_params, dim, seed, device
        self.block = max(1, self.MAX_ELEMS // max(1, dim))

    def project(self, flat: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.dim, device=self.device, dtype=torch.float32)
        for index, start in enumerate(range(0, self.n_params, self.block)):
            size = min(self.block, self.n_params - start)
            generator = torch.Generator(device="cpu").manual_seed(self.seed + index)
            signs = (torch.randint(0, 2, (self.dim, size), generator=generator).float() * 2 - 1).to(self.device)
            out += signs @ flat[start:start + size].float()
        return out / math.sqrt(self.dim)


class FastProjector:
    """trak's fast_jl Rademacher projection on CUDA, one projector per block of at most 10^9 weights (seed + index)."""

    backend = "fast_jl"
    BLOCK = 1_000_000_000  # CudaProjector indexes with int32

    def __init__(self, n_params: int, dim: int, seed: int, device):
        from trak.projectors import CudaProjector, ProjectionType

        self.dim, self.device, self.blocks = dim, device, []
        for index, start in enumerate(range(0, n_params, self.BLOCK)):
            size = min(self.BLOCK, n_params - start)
            projector = CudaProjector(grad_dim=size, proj_dim=dim, seed=seed + index,
                                      proj_type=ProjectionType.rademacher, device=str(device), max_batch_size=8)
            self.blocks.append((start, size, projector))

    def project(self, flat: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(self.dim, device=self.device, dtype=torch.float32)
        for start, size, projector in self.blocks:
            segment = flat[start:start + size].contiguous().view(1, -1)
            out += projector.project(segment, model_id=0).reshape(-1).float()  # model_id 0: the seed fixes the map
        return out


SLOW_PROJECTOR_LIMIT = 10_000_000  # weights; beyond, the block projector takes hours per vector


def get_projector(n_params: int, dim: int, seed: int, device, backend: str = "auto"):
    """
    fast_jl (CUDA) or the block projector, two different maps of the same seed. "auto": fast_jl when available, else
    the block projector for probes of at most SLOW_PROJECTOR_LIMIT weights.
    """
    if backend not in ("auto", "fast_jl", "block"):
        raise ValueError(f"unknown projector backend {backend!r}")
    if backend == "block":
        return BlockProjector(n_params, dim, seed, device)
    try:
        return FastProjector(n_params, dim, seed, device)
    except Exception as e:  # no trak, fast_jl or CUDA
        if backend == "fast_jl" or n_params > SLOW_PROJECTOR_LIMIT:
            raise RuntimeError(f"fast_jl is unavailable ({e}): install traker[fast] on a CUDA machine, or choose "
                               "projector='block' (slow, and another map)") from e
        logger.warning("fast_jl unavailable (%s): block projector", e)
        return BlockProjector(n_params, dim, seed, device)


def _collate(rows, pad_id: int, device):
    """Right-padded prompt + answer rows, labels -100 on the prompt and the padding: log p reads the answer."""
    length = max(len(p) + len(a) for p, a in rows)
    ids, mask, labels = [], [], []
    for prompt, answer in rows:
        pad = length - len(prompt) - len(answer)
        ids.append(prompt + answer + [pad_id] * pad)
        mask.append([1] * (len(prompt) + len(answer)) + [0] * pad)
        labels.append([-100] * len(prompt) + answer + [-100] * pad)
    return tuple(torch.tensor(x, dtype=torch.long, device=device) for x in (ids, mask, labels))


@torch.enable_grad()
def mean_gradient(model, tokenizer, texts, prompts, projector, order, n_texts: int | None, n_tokens: int,
                  min_tokens: int, batch_size: int = 4, max_seq_length: int = 4096,
                  device="cuda") -> tuple[np.ndarray, int]:
    """
    The projected mean gradient of log p(answer | prompt) over the first n_texts answers (None: all) with at least
    min_tokens tokens, each cut to its first n_tokens tokens (the prompt is cut from the left to fit max_seq_length;
    without a prompt the first token has no context and is not read): (vector, number of answers used). prompts: one
    per answer, "" for none.
    """
    rows = []
    for text, prompt in zip(texts, prompts):
        answer = tokenizer.encode(text, add_special_tokens=False) if text else []
        if not answer or len(answer) < min_tokens:
            continue
        answer = answer[:n_tokens]
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False) if prompt else []
        room = max(0, max_seq_length - len(answer))
        if len(prompt_ids) > room:
            prompt_ids = prompt_ids[len(prompt_ids) - room:]
        rows.append((prompt_ids, answer))
        if n_texts is not None and len(rows) == n_texts:
            break
    if not rows:
        return np.zeros(projector.dim), 0
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    model.zero_grad(set_to_none=True)  # .grad sums the batches' gradients
    for start in range(0, len(rows), batch_size):
        ids, mask, labels = _collate(rows[start:start + batch_size], pad_id, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
            logits = model(input_ids=ids, attention_mask=mask).logits.float()
        target = labels[:, 1:]
        log_p = torch.log_softmax(logits[:, :-1], dim=-1).gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        (-(log_p * (target != -100)).sum()).backward()
    grads = {name: param.grad for name, param in model.named_parameters()}
    flat = torch.cat([grads[name].detach().float().reshape(-1) if grads.get(name) is not None
                      else torch.zeros(numel, device=device) for name, numel in order]) / len(rows)
    scale = float(flat.abs().max())  # the projector may accumulate in float16
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError(f"degenerate gradient (max |g| = {scale})")
    vector = -projector.project(flat / scale) * scale  # .grad holds the gradient of -log p
    if not torch.isfinite(vector).all():
        raise ValueError("the projected gradient has non-finite values")
    return vector.double().cpu().numpy(), len(rows)


def fit_dehub(clean: np.ndarray, n_directions: int) -> tuple[np.ndarray, np.ndarray]:
    """The clean vectors' mean and top principal directions (rows), at most as many as the centred pool's rank."""
    clean = np.asarray(clean, dtype=np.float64)
    if clean.ndim != 2 or not np.isfinite(clean).all():
        raise ValueError(f"the clean pool must be a finite (n, d) array, not shape {clean.shape}")
    mean = clean.mean(axis=0)
    if n_directions == 0:
        return mean, np.zeros((0, clean.shape[1]))
    singular, directions = np.linalg.svd(clean - mean, full_matrices=False)[1:]
    rank = int((singular > singular[0] * 1e-10).sum()) if singular.size and singular[0] > 0 else 0
    return mean, directions[:min(n_directions, rank)]


def apply_dehub(x: np.ndarray, mean: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """x (a vector or rows) centred on mean, without its components along directions; unchanged without directions."""
    x = np.asarray(x, dtype=np.float64)
    if directions.shape[0] == 0:
        return x
    x = x - mean
    return x - (x @ directions.T) @ directions


def rank_test(g: np.ndarray, bank: np.ndarray, keys: list[int], true_key: int, clean: np.ndarray | None = None,
              n_directions: int = 100) -> dict:
    """
    Score psi_k = <g, xi_k> / ||xi_k|| of each bank key (rows of bank) after removing the clean mean and top directions
    from both sides. p = rank of the true key / K, ties counted against it: exact when the true key's score is
    exchangeable with the decoys', never below 1 / K. z (decoys' mean and spread) is a diagnostic.
    """
    if true_key not in keys:
        raise KeyError(f"true key {true_key} is not in the bank ({len(keys)} keys)")
    g, bank, n_used = np.asarray(g, dtype=np.float64), np.asarray(bank, dtype=np.float64), 0
    if clean is not None and n_directions > 0:
        mean, directions = fit_dehub(clean, n_directions)
        g, bank, n_used = apply_dehub(g, mean, directions), apply_dehub(bank, mean, directions), directions.shape[0]
    scores = (g[None, :] @ bank.T)[0] / (np.linalg.norm(bank, axis=1) + 1e-12)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite scores: check the suspect's vector and the bank")
    i = keys.index(true_key)
    rank, decoys = int((scores >= scores[i]).sum()), np.delete(scores, i)
    sd = float(decoys.std(ddof=1))
    return {"p_value": rank / len(keys), "rank": rank, "n_keys": len(keys), "n_directions": int(n_used),
            "z_score": float((scores[i] - decoys.mean()) / sd) if sd > 1e-30 else float("nan")}


def load_bank(path) -> tuple[list[int], np.ndarray, dict]:
    """(keys, one vector per key as rows (float64), the record with the settings the bank was built with)."""
    record = torch.load(str(path), map_location="cpu", weights_only=True)
    vectors = record["xi"] if "xi" in record else record["proj"]
    return [int(k) for k in record["keys"]], vectors.float().numpy().astype(np.float64), record


DATE = "26 Jul 2024"  # date_string for chat templates that print a date (Llama 3), so the format does not change daily


def _render(tokenizer, questions: list[str], system_prompt: str = "") -> list[str]:
    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return [tokenizer.apply_chat_template(system + [{"role": "user", "content": q.rstrip() + "\n"}],
                                          add_generation_prompt=True, tokenize=False, date_string=DATE)
            for q in questions]


def render(tokenizer, questions: list[str], system_prompt: str = "") -> list[str]:
    """
    Questions in the teacher's format, as WM-Basin's paper renders them: each question with one trailing newline,
    after the system turn (none when system_prompt is empty), in the tokenizer's chat template up to where the answer
    starts. A question already in that format is refused: rendered twice, it would pass the format check.
    """
    head, tail = frame(tokenizer, system_prompt)
    done = sum(formatted(q, head, tail) for q in questions)
    if done:
        raise ValueError(f"{done} questions are already in the teacher's format: pass the plain questions")
    return _render(tokenizer, questions, system_prompt)


def frame(tokenizer, system_prompt: str = "") -> tuple[str, str]:
    """The text render() puts before and after a question: render(q) == head + q.rstrip() + tail."""
    marker = "@@QUESTION@@"
    head, found, tail = _render(tokenizer, [marker], system_prompt)[0].partition(marker)
    if not found:
        raise ValueError("the chat template does not keep the question as it is")
    return head, tail


def formatted(text: str, head: str, tail: str) -> bool:
    """Whether text starts with what the template puts before a question or ends with what it puts after it."""
    text, head, tail = text.strip(), head.strip(), tail.strip()
    return bool(head) and text.startswith(head) or bool(tail) and text.endswith(tail)


def end_of_turn(tokenizer, answers: list[str], eos_token_ids=()) -> list[str]:
    """
    Answers as WM-Basin reads them: each cut at its first end-of-turn token (eos_token_ids or the tokenizer's
    eos_token_id) and decoded without special tokens. Cut the suspect's, the teacher's and the clean models'
    answers this way.
    """
    eos = {*eos_token_ids, tokenizer.eos_token_id} - {None}
    out = []
    for answer in answers:
        ids = tokenizer.encode(answer, add_special_tokens=False)
        end = next((i for i, t in enumerate(ids) if t in eos), len(ids))
        out.append(tokenizer.decode(ids[:end], skip_special_tokens=True))
    return out


def prompt_hash(prompt: str) -> str:
    """sha256 of a prompt with its whitespace folded: the bank records its prompts' hashes."""
    return hashlib.sha256(" ".join(prompt.split()).encode()).hexdigest()


class WMBasinProbe:
    """
    WM-Basin's probe and how it reads answers: model_name with the LoRA adapter (a local folder) fine-tuned on
    unwatermarked teacher answers, read with the teacher's tokenizer, each answer after its prompt in the teacher's
    format (system_prompt), the first n_tokens tokens of answers with at least min_tokens tokens, the gradient
    projected to project_dim coordinates (projector: "fast_jl" on CUDA, "block" for small probes, or "auto"). The
    model loads on first use.
    """

    def __init__(self, model_name: str, adapter: str, system_prompt: str = "", n_tokens: int = 512,
                 min_tokens: int = 512, batch_size: int = 4, max_seq_length: int = 4096, project_dim: int = 8192,
                 project_seed: int = 42, projector: str = "auto", device: str | None = None):
        if min_tokens < n_tokens:
            raise ValueError("min_tokens must be at least n_tokens (every answer read fills the token window)")
        self.model_name, self.adapter, self.system_prompt = model_name, adapter, system_prompt
        self.n_tokens, self.min_tokens, self.batch_size = n_tokens, min_tokens, batch_size
        self.max_seq_length = max_seq_length
        self.project_dim, self.project_seed, self.projector = project_dim, project_seed, projector
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded = None  # (model, order, projector)

    def load(self) -> tuple:
        """The probe model, its gradient layout and the projector, loaded once."""
        if self._loaded is None:
            model = load_probe(self.model_name, self.adapter, self.device)
            order, n_params = param_order(model)
            self._loaded = (model, order, get_projector(n_params, self.project_dim, self.project_seed, self.device,
                                                        self.projector))
        return self._loaded

    def settings(self) -> dict:
        """What a vector depends on, under the field names of the bank's record (the projector's once loaded)."""
        record = {"base_model": self.model_name, "ref_lora": str(self.adapter),
                  "ref_fingerprint": fingerprint(self.adapter), "n_tokens": self.n_tokens,
                  "min_tokens": self.min_tokens, "max_seq_length": self.max_seq_length,
                  "project_dim": self.project_dim, "project_seed": self.project_seed, "adam_precondition": False,
                  "sign": "grad_log_p", "normalized": False, "clean_subtracted": False}
        backend = self._loaded[2].backend if self._loaded is not None else None
        if backend is not None or self.projector != "auto":
            record["projector_backend"] = backend or self.projector
        return record

    def gradient(self, tokenizer, texts: list[str], prompts: list[str], n_texts: int | None = None) -> tuple:
        """mean_gradient of the answers after their prompts, over at most n_texts answers: (vector, answers used)."""
        model, order, projector = self.load()
        return mean_gradient(model, tokenizer, texts, prompts, projector, order, n_texts=n_texts,
                             n_tokens=self.n_tokens, min_tokens=self.min_tokens, batch_size=self.batch_size,
                             max_seq_length=self.max_seq_length, device=self.device)
