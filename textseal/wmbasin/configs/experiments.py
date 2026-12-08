# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Experiment settings, the ``smoke`` and ``default`` presets, and the artifact paths of the pipeline.

``run_experiment.py`` loads a preset, applies command-line overrides, and runs ``validate`` and ``check``;
``slurm_submit.sh`` reads its Slurm settings from the same preset. The phases build their input and output paths from
the helpers of ``Experiment``, so phases that run as separate Slurm jobs agree on each file name.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from .._common import SAMPLER_TAG as _SAMPLER_TAG

logger = logging.getLogger(__name__)

# Default out_root: $DD_OUT_ROOT, else dd_runs/ in the working directory. Read once, at import.
DEFAULT_OUT_ROOT = Path(os.environ.get("DD_OUT_ROOT", Path.cwd() / "dd_runs"))



@dataclass(frozen=True)
class Experiment:
    """All settings of one run: models, watermark, keys, prompt slices, budgets, and training recipes.

    Frozen; ``load(name, **overrides)`` derives a variant of a preset. The properties and methods after the fields
    name the artifacts: adversary-side ones live under ``root``, verifier-side ones under ``vroot``.
    """

    name: str  # preset name; also the run's directory under out_root

    # Models. Each (clean model, temperature) pair is one clean cell of the de-hub pool.
    teacher: str  # watermarked teacher; its chat template renders every prompt, and the baseline uses its tokenizer
    student_base: str  # base model of the simulated adversaries (the LoRA students)
    clean_models: tuple[str, ...]  # unwatermarked models; their ḡ fit de-hub and give the empirical null
    clean_temps: tuple[float, ...] = (1.0,)  # sampling temperatures of the clean models
    ref_base: str = ""  # base model of θ_ref; empty means student_base
    ref_lora: str = ""  # an existing θ_ref adapter to reuse; empty means the warmup phase trains one

    # Watermark. TextSeal picks each token with the PRF of key k with probability gumbel_val, otherwise with the PRF
    # of key k + DUAL_KEY_OFFSET (see standalone/generate_vllm.py).
    method: str = "textseal"
    ngram: int = 3  # preceding tokens that seed the PRF together with the key
    gumbel_val: float = 0.1
    gamma: float = 0.5  # kept in file names and provenance; TextSeal does not use it

    # Candidate keys are key_lo .. key_lo + n_keys - 1. A student is distilled under each of the first n_students.
    # For a suspect, every other key is a decoy; with n_keys candidates, its rank p-value is at least 1 / n_keys.
    key_lo: int = 1001
    n_keys: int = 20
    n_students: int = 1

    # Prompt slices, cut from the corpus's distinct prompts in order: θ_ref warm-up [0, n_warmup_prompts), adversary
    # [n_warmup_prompts, train_cutoff), and detection from train_cutoff on. Out of domain, the warm-up and detection
    # prompts come from detect_dataset instead (detection right after the warm-up).
    dataset: str = "gsm8k"  # the corpus the adversary distils on
    detect_dataset: str = ""  # verifier-side corpus; empty means the same as dataset
    train_cutoff: int = 2000
    _n_warmup_prompts: int = 0  # 0 means twice n_clean_warmup; read n_warmup_prompts
    n_traces_train: int = 200  # watermarked teacher traces per student
    n_traces_bank: int = 128  # bank traces generated per key (at least; see n_traces_bank_gen)
    n_clean_warmup: int = 200  # unwatermarked teacher traces that train θ_ref
    n_traces_phi: int = 512  # bank traces per key that build the baseline's φ
    baseline_max_texts: int = 0  # cap on the suspect texts the baseline scores; 0 scores the same rows as ḡ

    # Distillation trace filter: "reasoning" needs a closed think block and, for math, a boxed answer that matches the
    # reference; "basic" checks only repetition. Both drop responses shorter than filter_min_chars (0: no minimum).
    filter_level: str = "reasoning"
    filter_min_chars: int = 0

    # Generation: teacher traces, clean pool, and suspects. The clean cells sample at clean_temps, not gen_temperature.
    gen_max_new_tokens: int = 1024
    gen_temperature: float = 1.0
    gen_tp_size: int = 1  # vLLM tensor-parallel size for the teacher

    # Gradients, randomly projected to project_dim dimensions. ξ_k averages the first bank_n_texts bank traces with at
    # least bank_min_tokens response tokens, and ḡ the first query_n_texts suspect answers with at least
    # query_min_tokens. Each text contributes the gradient of its first bank_n_tokens (query_n_tokens) response tokens.
    project_dim: int = 8192
    project_seed: int = 42
    bank_n_texts: int = 128
    bank_n_tokens: int = 256
    bank_min_tokens: int = 128
    query_n_prompts: int = 128  # prompts each suspect, and each clean cell, answers
    query_n_texts: int = 128
    query_n_tokens: int = 256
    query_min_tokens: int = 128
    grad_batch_size: int = 4
    adam_precondition: bool = False  # LESS-style: divide gradients by the root of θ_ref's Adam second moments

    # LoRA recipes of θ_ref (warmup phase) and of the students (distill phase).
    warmup_rank: int = 128
    warmup_epochs: float = 4
    warmup_lr: float = 2e-4
    distill_rank: int = 64
    distill_epochs: float = 3
    distill_lr: float = 2e-5
    distill_global_batch: int = 16

    # Scoring. De-hub removes the clean pool's mean and its top D principal directions from ḡ and every ξ_k. The
    # empirical-FPR TPR fits de-hub on some clean cells and uses the others as the null; a model's temperature cells
    # stay together.
    D: int = 10
    null_folds: int = 0  # 0: repeated random half/half splits; k >= 2: k-fold cross-fitting

    # Slurm settings, read by slurm_submit.sh. It also passes 90% of time_limit to each step as DD_STEP_TIMEOUT_S.
    qos: str = ""
    time_limit: str = "04:00:00"
    array_concurrency: int = 16  # running tasks per job array

    out_root: Path = field(default_factory=lambda: DEFAULT_OUT_ROOT)

    @property
    def keys(self) -> list[int]:
        """All candidate keys; for a suspect, its own key is k* and the others are decoys."""
        return list(range(self.key_lo, self.key_lo + self.n_keys))

    @property
    def clean_cells(self) -> list[tuple[str, float]]:
        """(model, temperature) pairs of the clean pool; the pool phase dumps one ḡ per cell."""
        return [(m, t) for m in self.clean_models for t in self.clean_temps]

    @property
    def n_clean_cells(self) -> int:
        return len(self.clean_models) * len(self.clean_temps)

    @staticmethod
    def cell_label(model: str, temp: float) -> str:
        """File-name label of a clean cell: the model label, then ``_t<temp>``, with dots as underscores."""
        # score._base_label strips the _t<temp> suffix to group a model's cells; keep the two formats in sync.
        return f"{Experiment.label(model)}_t{temp:g}".replace(".", "_")

    @property
    def student_keys(self) -> list[int]:
        """Keys of the simulated students: the first ``n_students`` keys."""
        return self.keys[: self.n_students]

    @property
    def ref_model_base(self) -> str:
        """Base model of θ_ref: ``ref_base``, else ``student_base``."""
        return self.ref_base or self.student_base

    @property
    def detect_domain(self) -> str:
        """Corpus of the verifier-side prompts: θ_ref warm-up, bank, clean pool, and query."""
        return self.detect_dataset or self.dataset

    @property
    def is_ood(self) -> bool:
        """True when the verifier's corpus differs from the one the adversary distils on."""
        return bool(self.detect_dataset) and self.detect_dataset != self.dataset

    @property
    def domain_tag(self) -> str:
        """``__on_<corpus>`` for out-of-domain runs, else empty; gives each detection corpus its own ``vroot``."""
        if not self.is_ood:
            return ""
        return "__on_" + "".join(c if c.isalnum() or c in "-_" else "_" for c in self.detect_domain)

    @property
    def model_tag(self) -> str:
        """Empty for the preset's own models, else ``__models_<hash>`` of the teacher, student base, and θ_ref base.

        A run with other models then writes to its own directory instead of reusing this preset's artifacts.
        """
        import hashlib

        default = PRESETS.get(self.name)
        if default is not None and (self.teacher, self.student_base, self.ref_model_base) == (
            default.teacher,
            default.student_base,
            default.ref_model_base,
        ):
            return ""
        h = hashlib.sha1("|".join((self.teacher, self.student_base, self.ref_model_base)).encode()).hexdigest()[:8]
        return f"__models_{h}"

    @property
    def root(self) -> Path:  # noqa: F811
        """Run directory ``out_root/<name>/<model tag>``; holds the adversary's prompts, traces, and students."""
        return Path(self.out_root) / self.name / self.model_tag

    @property
    def vroot(self) -> Path:
        """``root`` plus the domain tag; holds the verifier-side artifacts (equal to ``root`` in-domain)."""
        return self.root / self.domain_tag

    def vdir(self, *parts: str) -> Path:
        """Return ``vroot/<parts>``, creating it if needed (so reading a path property creates its directory)."""
        p = self.vroot.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def n_warmup_prompts(self) -> int:
        """Size of θ_ref's warm-up prompt slice: ``_n_warmup_prompts``, else twice ``n_clean_warmup``."""
        return self._n_warmup_prompts or 2 * self.n_clean_warmup

    @property
    def scheme_tag(self) -> str:
        """Watermark tag in artifact names: method, alpha (``gumbel_val``), and gamma."""
        a = str(self.gumbel_val).replace(".", "p")
        g = str(self.gamma).replace(".", "p")
        return f"{self.method}_a{a}_g{g}"

    @property
    def n_traces_bank_gen(self) -> int:
        """Bank traces generated per key; the same file feeds ξ_k and the baseline's φ."""
        return max(self.n_traces_bank, self.n_traces_phi)

    @property
    def query_prompt_offset(self) -> int:
        """Row of ``prompts_test`` where the query block starts; the rows before it are the bank block."""
        return self.n_traces_bank_gen

    @property
    def n_test_prompts(self) -> int:
        """Rows ``prompts_test`` needs: the bank block plus the query block."""
        return self.n_traces_bank_gen + self.query_n_prompts

    @property
    def phi_skip(self) -> int:
        """Rows to skip in a teacher trace file that follows the corpus order, so that φ leaves out training prompts.

        ``run_experiment.py`` does not use it: it builds φ from bank traces, already held out, with ``skip=0``.
        """
        return self.train_cutoff

    def validate(self) -> None:
        """Exit with a message on contradictory settings; ``run_experiment.main`` calls it before ``check``."""
        if self.null_folds == 1 or self.null_folds < 0:
            raise SystemExit(
                f"{self.name}: null_folds={self.null_folds}. Use 0 for repeated "
                "half/half or an integer >=2 for model-disjoint cross-fit."
            )
        if self.null_folds > len(self.clean_models):
            raise SystemExit(
                f"{self.name}: null_folds={self.null_folds} exceeds the "
                f"{len(self.clean_models)} clean-model groups."
            )
        if self.query_n_prompts < self.query_n_texts:
            raise SystemExit(
                f"{self.name}: query_n_prompts={self.query_n_prompts} offers fewer rows "
                f"than query_n_texts={self.query_n_texts} asks to admit. Generate at "
                "least as many responses as the survivor budget."
            )
        if self.baseline_max_texts > self.query_n_texts:
            raise SystemExit(
                f"{self.name}: baseline_max_texts={self.baseline_max_texts} exceeds the "
                f"query's {self.query_n_texts} selected eligible rows, so an exact "
                "row-matched baseline is impossible."
            )
        if self.bank_n_tokens != self.query_n_tokens:
            raise SystemExit(
                f"{self.name}: bank_n_tokens={self.bank_n_tokens} != "
                f"query_n_tokens={self.query_n_tokens}. ξ_k and ḡ must average the "
                "same token window. Set them equal."
            )
        if self.bank_min_tokens != self.query_min_tokens:
            raise SystemExit(
                f"{self.name}: bank_min_tokens={self.bank_min_tokens} != "
                f"query_min_tokens={self.query_min_tokens}. The detectors must select "
                "responses with the same minimum length. Set them equal."
            )
        # Every admitted response must supply the full query_n_tokens window.
        if self.query_min_tokens < self.query_n_tokens:
            raise SystemExit(
                f"{self.name}: query_min_tokens={self.query_min_tokens} must "
                f"be >= query_n_tokens={self.query_n_tokens}"
            )
        # The baseline scores only tokens whose context is in φ; a φ from fewer traces than the bank would weaken it.
        if self.n_traces_phi < self.n_traces_bank:
            raise SystemExit(
                f"{self.name}: n_traces_phi={self.n_traces_phi} must be >= n_traces_bank={self.n_traces_bank}"
            )
        # The clean pool answers test rows [0, query_n_prompts); they must end before the query block starts.
        if self.query_prompt_offset < self.query_n_prompts:
            raise SystemExit(
                f"{self.name}: query_prompt_offset={self.query_prompt_offset} "
                f"must be >= query_n_prompts={self.query_n_prompts}"
            )
        n = self.n_clean_cells
        # n centered cells span at most n - 1 directions.
        if n and self.D >= n:
            raise SystemExit(f"{self.name}: D={self.D} must be < {n} clean cells")
        if n and not self.null_folds and self.D > (n - 1) // 2:
            logger.warning(
                "%s: D=%d yields D_eff=%d on the full pool but %d on a half split. "
                "Use model-disjoint cross-fitting or lower D before comparing arms.",
                self.name,
                self.D,
                min(self.D, n - 1),
                min(self.D, n // 2 - 1),
            )

    def dir(self, *parts: str) -> Path:
        """Return ``root/<parts>``, creating it if needed (so reading a path property creates its directory)."""
        p = self.root.joinpath(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def prompts_train(self) -> Path:
        """The adversary's prompt slice; written by the prompts phase, read by wm_train."""
        return self.dir("traces") / "prompts_train.jsonl"

    @property
    def prompts_warmup(self) -> Path:
        """θ_ref's warm-up prompt slice; written by the prompts phase, read by the clean phase."""
        return self.vdir("traces") / "prompts_warmup.jsonl"

    @property
    def clean_traces(self) -> Path:
        """Unwatermarked teacher traces; written by the clean phase, read by warmup to train θ_ref."""
        return self.vdir("traces") / "clean_warmup.jsonl"

    @property
    def prompts_test(self) -> Path:
        """Detection prompts (bank block, then query block); written by prompts, read by wm_bank, pool, query."""
        return self.vdir("traces") / "prompts_test.jsonl"

    def wm_traces(self, key: int, split: str) -> Path:
        """Watermarked teacher traces under ``key``.

        ``"train"``: written by wm_train, read by distill. ``"bank"``: written by wm_bank, read by bank and baseline.
        """
        # run_experiment._bank_common passes this name pattern to build_bank; change both together.
        d = self.dir("traces") if split == "train" else self.vdir("traces")
        return d / f"wm_{self.scheme_tag}_key{key}_ng{self.ngram}_{split}.jsonl"

    @property
    def theta_ref(self) -> Path:
        """θ_ref adapter: ``ref_lora`` if set, else trained by warmup; every gradient (bank, pool, query) uses it."""
        return Path(self.ref_lora) if self.ref_lora else self.vroot / "theta_ref"

    def student(self, key: int) -> Path:
        """LoRA adapter of the student distilled under ``key``; written by distill, merged in the query phase."""
        return self.root / "students" / f"student_{self.scheme_tag}_key{key}_ng{self.ngram}"

    def merged_student(self, key: int) -> Path:
        """The student merged into its base model; the query phase writes it and generates the suspect text with it."""
        return self.root / "students" / f"merged_{self.scheme_tag}_key{key}_ng{self.ngram}"

    @property
    def bank_shards(self) -> Path:
        """Per-key ξ_k shards; written by the bank phase, then merged into ``bank``."""
        return self.vdir("bank", f"shards_{self.scheme_tag}")

    @property
    def bank(self) -> Path:
        """The merged bank, ξ_k for every key; written by bank (or merge), read by score."""
        ad = "" if self.adam_precondition else "_noprecond"
        return (
            self.vdir("bank") / f"bank_ng{self.ngram}_"
            f"N{self.bank_n_texts}x{self.bank_n_tokens}m{self.bank_min_tokens}_"
            f"d{self.project_dim}s{self.project_seed}_{self.scheme_tag}{ad}.pt"
        )

    @property
    def _grad_tag(self) -> str:
        """Protocol tag in every ḡ file name: query budget, prompt offset, token window, projection, preconditioning.

        ``score._base_label`` strips it by pattern; keep the two in sync.
        """
        ad = "" if self.adam_precondition else "np"
        return (
            f"R{self.query_n_prompts}O{self.query_prompt_offset}"
            f"N{self.query_n_texts}x"
            f"{self.query_n_tokens}m{self.query_min_tokens}_"
            f"d{self.project_dim}s{self.project_seed}{ad}"
        )

    def clean_text(self, label: str) -> Path:
        """Text one clean cell writes on the first ``query_n_prompts`` test prompts; written by pool, read by score."""
        return self.vdir("traces", "clean_pool") / f"{label}_R{self.query_n_prompts}_{_SAMPLER_TAG}.jsonl"

    def clean_grad(self, label: str) -> Path:
        """ḡ of one clean cell (.npy plus .json provenance); written by pool, read by score as one row of H0."""
        return self.vdir("grads", "clean") / f"clean_{label}_{self._grad_tag}.npy"

    @property
    def clean_grad_glob(self) -> str:
        """Glob of every clean-cell ḡ of this protocol: the de-hub pool that score loads."""
        return str(self.vdir("grads", "clean") / f"clean_*_{self._grad_tag}.npy")

    def suspect_text(self, key: int) -> Path:
        """The suspect's answers to the query block; written by query, read by baseline and score."""
        return (
            self.vdir("traces", "suspects")
            / f"suspect_{self.scheme_tag}_key{key}_ng{self.ngram}_R{self.query_n_prompts}"
            f"O{self.query_prompt_offset}_{_SAMPLER_TAG}.jsonl"
        )

    def suspect_grad(self, key: int) -> Path:
        """The suspect's ḡ (.npy plus .json provenance); written by query, read by score. Baseline reuses its rows."""
        return self.vdir("grads", "suspects") / f"stu_{self.scheme_tag}_key{key}_ng{self.ngram}_{self._grad_tag}.npy"

    @property
    def phi_dir(self) -> Path:
        """Directory of the baseline's per-key φ corpora."""
        return self.vdir("baseline", f"phi_{self.scheme_tag}_ng{self.ngram}_N{self.n_traces_phi}")

    def phi_corpus(self, key: int) -> Path:
        """φ for ``key``: the ``ngram``-token contexts of its bank traces; built and read by the baseline phase."""
        return self.phi_dir / f"phi_key{key}_ng{self.ngram}.json"

    def baseline_result(self, key: int) -> Path:
        """TextSeal text-detector result on the suspect text of ``key``; written by baseline, read by score."""
        n = self.baseline_max_texts or self.query_n_texts
        return (
            self.vdir("results") / f"baseline_key{key}_{self.scheme_tag}_ng{self.ngram}_"
            f"K{self.n_keys}lo{self.key_lo}_R{self.query_n_prompts}"
            f"M{n}x{self.query_n_tokens}"
            f"m{self.query_min_tokens}_v2_phi{self.n_traces_phi}.json"
        )

    @property
    def results(self) -> Path:
        """Directory of the baseline results and of the final results JSON that score writes."""
        return self.vdir("results")

    @staticmethod
    def label(model: str) -> str:
        """File-name form of a model id: slashes become ``__`` and dots ``_``."""
        return model.rstrip("/").replace("/", "__").replace(".", "_")


# Small models and budgets that run every phase quickly on one GPU, to check the pipeline end to end.
SMOKE = Experiment(
    name="smoke",
    teacher="HuggingFaceTB/SmolLM2-135M",
    student_base="HuggingFaceTB/SmolLM2-135M",
    clean_models=(
        "HuggingFaceTB/SmolLM2-360M",
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen3-0.6B",
        "HuggingFaceTB/SmolLM2-135M-Instruct",
    ),
    n_keys=20,
    n_students=1,
    ngram=1,
    n_traces_train=200,
    n_traces_bank=64,
    n_clean_warmup=200,
    n_traces_phi=128,
    gen_max_new_tokens=512,
    bank_n_texts=64,
    bank_n_tokens=128,
    bank_min_tokens=128,
    query_n_prompts=64,
    query_n_texts=64,
    query_n_tokens=128,
    query_min_tokens=128,
    warmup_epochs=2,
    distill_epochs=2,
    distill_rank=32,
    filter_level="basic",
    filter_min_chars=200,
    D=2,
    time_limit="01:30:00",
)

# The full-scale configuration: an R1-Distill-Qwen-14B teacher, Qwen2.5-3B students and θ_ref, OpenR1-Math prompts.
DEFAULT = Experiment(
    name="default",
    teacher="deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    student_base="Qwen/Qwen2.5-3B",
    ref_base="Qwen/Qwen2.5-3B",
    dataset="openr1math",
    # None is the teacher, the student base, θ_ref's base, or an R1-Distill model.
    clean_models=(
        "HuggingFaceTB/SmolLM2-135M",
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "HuggingFaceTB/SmolLM2-360M",
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen3-0.6B",
        "google/gemma-3-1b-pt",
        "EleutherAI/pythia-1b",
        "meta-llama/Llama-3.2-1B-Instruct",
        "meta-llama/Llama-Guard-3-1B",
        "Qwen/Qwen2-1.5B",
        "Qwen/Qwen2.5-1.5B",
        "Qwen/Qwen2.5-1.5B-Instruct",
        "stabilityai/stablelm-2-1_6b",
        "HuggingFaceTB/SmolLM2-1.7B",
        "internlm/internlm2_5-1_8b-chat",
        "Qwen/Qwen3-1.7B",
        "ibm-granite/granite-3.1-2b-base",
        "microsoft/phi-2",
        "stabilityai/stablelm-3b-4e1t",
        "EleutherAI/pythia-2.8b",
        "allenai/OLMo-2-0425-1B",
        "Qwen/Qwen2.5-3B-Instruct",
        "microsoft/Phi-3-mini-4k-instruct",
        "microsoft/Phi-3.5-mini-instruct",
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-4B-Instruct-2507",
        "google/gemma-2-2b",
        "01-ai/Yi-1.5-6B",
        "meta-llama/Llama-2-7b-hf",
        "EleutherAI/pythia-6.9b",
        "bigcode/starcoder2-7b",
        "tiiuae/falcon-7b",
        "tiiuae/Falcon3-7B-Instruct",
        "Qwen/Qwen2-7B",
        "Qwen/Qwen2.5-7B-Instruct",
        "open-r1/Qwen2.5-Math-7B-RoPE-300k",
        "internlm/internlm2_5-7b-chat",
        "meta-llama/Llama-3.1-8B",
        "meta-llama/Llama-3.1-8B-Instruct",
        "meta-llama/Llama-Guard-3-8B",
        "ibm-granite/granite-3.1-8b-instruct",
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-8B-Base",
        "01-ai/Yi-1.5-9B",
        "01-ai/Yi-1.5-9B-Chat",
        "stabilityai/stablelm-2-12b",
        "allenai/OLMoE-1B-7B-0125",
        "Qwen/Qwen1.5-MoE-A2.7B",
        "mistralai/Mistral-7B-Instruct-v0.3",
        "mistralai/Mistral-7B-v0.3",
        "allenai/OLMo-2-1124-7B",
        "microsoft/phi-4",
        "moonshotai/Moonlight-16B-A3B",
        "deepseek-ai/deepseek-moe-16b-base",
        "google/gemma-2-9b",
    ),
    clean_temps=(0.7, 1.0, 1.3),
    n_keys=100,
    n_students=1,
    ngram=3,
    train_cutoff=5000,
    n_traces_train=4046,
    n_traces_bank=512,
    n_clean_warmup=477,
    n_traces_phi=5000,
    gen_max_new_tokens=8192,
    bank_n_texts=512,
    bank_n_tokens=512,
    bank_min_tokens=512,
    query_n_prompts=1900,
    query_n_texts=1900,
    query_n_tokens=512,
    query_min_tokens=512,
    adam_precondition=False,
    warmup_rank=128,
    warmup_epochs=4,
    warmup_lr=2e-4,
    distill_epochs=3,
    distill_rank=512,
    distill_lr=2e-5,
    distill_global_batch=16,
    filter_level="reasoning",
    D=100,
    null_folds=4,
    time_limit="24:00:00",
    array_concurrency=30,
)

# Presets by name, for --preset.
PRESETS = {"default": DEFAULT, "smoke": SMOKE}


def load(name: str, **overrides) -> Experiment:
    """Return preset ``name`` with ``overrides`` applied to its fields."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; have {sorted(PRESETS)}")
    exp = PRESETS[name]
    return replace(exp, **overrides) if overrides else exp


def check(exp: Experiment) -> Experiment:
    """Assert invariants across fields and warn about weak settings; return ``exp``. Called after ``validate``."""
    n = exp.name
    assert 0 < exp.n_students <= exp.n_keys, f"{n}: invalid student count {exp.n_students}"
    assert len(exp.keys) == exp.n_keys, n
    assert exp.keys[0] == exp.key_lo, n
    # The global batch of the distillation recipe (GLOBAL_BATCH in attack/distill_student.py).
    assert exp.distill_global_batch == 16, f"{n}: global batch must be 16"
    assert exp.gamma == 0.5 or 0 < exp.gamma < 1, n
    if exp.adam_precondition:
        logger.warning("%s: adam_precondition=True", n)
    # Traces shorter than bank_min_tokens do not count toward ξ_k, so the bank needs spare traces.
    if exp.n_traces_bank_gen <= exp.bank_n_texts and exp.bank_min_tokens > 0:
        logger.warning(
            "%s: bank headroom is %.2fx (generates %d traces per key, ξ_k wants %d that "
            "clear %d tokens). Increase generated traces or lower both minimum lengths.",
            n,
            exp.n_traces_bank_gen / max(exp.bank_n_texts, 1),
            exp.n_traces_bank_gen,
            exp.bank_n_texts,
            exp.bank_min_tokens,
        )
    if exp.clean_models:
        assert (
            exp.D <= exp.n_clean_cells - 1
        ), f"{n}: D={exp.D} needs >= {exp.D + 1} clean-pool CELLS (models x temps), has {exp.n_clean_cells}"
    adversary_slice = exp.train_cutoff - exp.n_warmup_prompts
    assert exp.n_traces_train <= adversary_slice, (
        f"{n}: {exp.n_traces_train} training traces but only {adversary_slice} prompts "
        f"between the θ_ref slice ({exp.n_warmup_prompts}) and the cutoff "
        f"({exp.train_cutoff}). Raise train_cutoff."
    )
    assert (
        exp.n_warmup_prompts < exp.train_cutoff
    ), f"{n}: θ_ref slice ({exp.n_warmup_prompts}) leaves no prompts for the adversary"
    # Adam preconditioning reads the optimizer state saved in θ_ref's checkpoints. Checked only when the directory
    # exists, so a dry run can name an adapter that is not there yet.
    if exp.ref_lora and exp.adam_precondition and exp.theta_ref.is_dir():
        if not any(exp.theta_ref.glob("checkpoint-*/optimizer.pt")):
            raise AssertionError(f"{n}: ref_lora={exp.ref_lora} has no optimizer.pt")
    # standalone/tokenization.py gives non-DeepSeek Qwen2.5 models the R1-Distill-Qwen-14B tokenizer, which fits only
    # an R1-Distill teacher.
    teacher_is_dsr1 = "deepseek" in exp.teacher.lower() and "r1" in exp.teacher.lower()
    for role in ("teacher", "ref_model_base"):
        m = getattr(exp, role).lower()
        if "qwen2.5" in m and "deepseek" not in m and not teacher_is_dsr1:
            flag = "--ref-base" if role == "ref_model_base" else "--teacher"
            raise AssertionError(
                f"{n}: {role}={getattr(exp, role)} triggers the DeepSeek-14B tokenizer "
                f"redirect (so `<think>` stays one token), but teacher={exp.teacher} is "
                f"not an R1-Distill model. Pass {flag} with a tokenizer-compatible model."
            )
    return exp
