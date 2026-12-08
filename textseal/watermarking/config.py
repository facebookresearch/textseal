# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Configuration dataclasses for post-hoc watermarking system.
"""

from dataclasses import dataclass, field
from typing import Optional


DUAL_KEY_OFFSET = 12345


MODEL_NAMES = [
    # HF
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM3-3B",
    # Gemma-3
    "google/gemma-3-4b-it",
    "google/gemma-3-27b-it",
    # Llama 3
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
    # Qwen2.5
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
    # Qwen3
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-14B",
    "Qwen/Qwen3-32B",
    # Reasoning Models 
    # DeepSeek-R1 distilled
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    # Qwen reasoning models
    "Qwen/QwQ-32B-Preview",
    "Qwen/QwQ-32B",
    "Qwen/Qwen3-4B-Thinking-2507",
    "Qwen/Qwen3-30B-A3B-Thinking-2507",
    # Qwen 3.5
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-9B",
    # Mistral reasoning models
    "mistralai/Ministral-3-14B-Reasoning-2512",
    "mistralai/Ministral-3-3B-Reasoning-2512",
    # Microsoft reasoning models
    "microsoft/Phi-4-reasoning-plus",
    # OpenAI GPT-OSS (open-weight reasoning models with harmony format)
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]


@dataclass
class WatermarkConfig:
    """Unified watermark configuration for both training and post-hoc watermarking."""

    # Core watermark parameters
    secret_key: int = 852774
    ngram: int = 1

    # Watermark type and method
    watermark_type: str = "gumbelmax"  # "greenlist", "gumbelmax", "dipmark", "synthid", "watermax", "textseal", "textseal2", "automark", "textgrain", "none"
    method: str = "uniform"  # "binary", "uniform": the pseudorandom function method
    prf: str = "textseal"  # Keyed hash of the uniform method: "textseal" (13-bit) or "hires" (53-bit splitmix64, needs ngram=3)

    # Generation-specific parameters
    gamma: float = 0.5  # greenlist fraction
    delta: float = 2.0  # strength parameter in Green-list/Red-list
    alpha: float = 0.2  # interval parameter in DiPMark
    depth: int = 30  # number of tournaments in SynthID
    after_topp: bool = True  # For greenlist: apply bias after top-p filtering if True
    k_morphmark: float = 1.30  # For MorphMark
    p_0: float = 0.15  # For MorphMark
    rho: float = 0.9  # Copulas (textseal2, automark): weight of the keyed Gaussian vs fresh noise
    synthid_hash: str = "textseal"  # SynthID g-values: "textseal" (TextSeal's PRF) or "official" (google-deepmind/synthid-text)
    textgrain_beta: float = 0.5  # textGrain: target fraction of the next-token entropy removed
    textgrain_blocks: int = 256  # textGrain: vocabulary blocks B
    textgrain_columns: int = 256  # textGrain: columns m
    textgrain_solver: str = "torch"  # textGrain coupling solver: "torch" (float64) or "chunked32" / "chunked64" (Triton)
    textgrain_key_b_offset: int = 4200  # textGrain: key B = secret_key + offset (speculative decoding)
    # Repeated windows within an answer: "reuse" (same keyed values), "skip" (sample without watermark),
    # "per_key" (textseal: use the other key, then sample without watermark)
    repeated_windows: str = "reuse"

    # Speculative decoding (textseal.watermarking.speculative)
    num_speculative_tokens: int = 8  # Drafts per target call (0: target only)
    verification: str = "block"  # "block" (Sun et al., 2025) or "token"
    spec_decision: str = "residual_j"  # textseal2: block "residual_j" | "fresh_stop" | "tau_stop" | "agreement" | "j_only" | "raw_j"; token "residual" | "agreement"
    textgrain_verify_watermarked: bool = False  # textgrain: verify the watermarked laws (textGrain's own recipe)

    # WaterMax-specific parameters
    chunk_size: int = 4  # L: number of tokens per chunk in WaterMax
    num_drafts: int = 4  # m: number of draft sequences to generate per chunk
    base_watermark: str = "greenlist"  # Base watermark for WaterMax scoring ("greenlist", "gumbelmax", "synthid")

    # Training-specific parameters
    attenuation: str = "interpolate"
    attenuation_weight: float = 0.0
    backprop_on_nonzero: bool = False

    # Detection parameters
    scoring_method: str = "v2"  # "v1" (dedup by window), "v2" (dedup by window+target), "none" or others (no dedup)

    # Dual-key parameters (textseal; greenlist/synthid with key_routing)
    secret_key_b: int = -1  # Key B (-1 = auto: secret_key + DUAL_KEY_OFFSET)
    mixing_alpha: float = 0.5  # Probability of using Key A per token (0.5 = equal)
    key_routing: bool = False  # greenlist/synthid: route each token to key A or B, as textseal does

    def __post_init__(self):
        if self.key_routing and not (self.watermark_type in ("textseal", "greenlist", "textgrain")
                                     or self.watermark_type.startswith("synthid")):
            raise ValueError(f"key_routing applies to greenlist, synthid and textgrain, not {self.watermark_type!r}")
        if self.prf not in ("textseal", "hires"):
            raise ValueError(f"Unknown prf {self.prf!r}")
        if self.repeated_windows not in ("reuse", "skip", "per_key"):
            raise ValueError(f"Unknown repeated_windows {self.repeated_windows!r}")

    @property
    def dual_key(self) -> bool:
        return self.watermark_type in ("textseal", "textseal2") or self.key_routing

    @property
    def key_a(self) -> int:
        return self.secret_key

    @property
    def key_b(self) -> int:
        if self.secret_key_b >= 0:
            return self.secret_key_b
        return self.secret_key + DUAL_KEY_OFFSET


@dataclass
class ModelConfig:
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"  # HuggingFace model name
    use_flash_attention: bool = False  # use Flash Attention 2
    compile_model: bool = False  # use torch.compile
    cache_dir: Optional[str] = None  # HuggingFace cache dir


@dataclass
class ReasoningConfig:
    """Configuration for reasoning mode (model thinks before answering)."""
    enabled: bool = False  # Enable reasoning mode (uses enable_thinking in chat template)
    start_token: str = "<think>"  # Token marking start of reasoning trace
    end_token: str = "</think>"  # Token marking end of reasoning trace (for splitting output)
    max_tokens: int = 0  # Max reasoning tokens before forcing end_token (0 = unlimited)


@dataclass
class ProcessingConfig:
    max_gen_len: int = 1024  # max generation length
    temperature: float = 0.9  # sampling temperature
    top_p: float = 0.95  # top-p sampling
    generation_mode: bool = False  # False = rephrase mode, True = generation mode (use text as prompt)
    target_chunk_size: int = 2000  # target chunk size (chars)
    max_chunk_size: int = 1024  # max chunk size (tokens)
    overlap_ratio: float = 0.15  # chunk overlap ratio (0.0-1.0)
    
    # Context-aware chunking parameters
    use_context_chunks: bool = False  # Include previous chunks as context for coherence
    num_context_chunks: int = 4  # Number of previous chunks to include as context
    max_context_tokens: int = 1000  # Maximum tokens for context from previous chunks
    
    # Beam search parameters (None = standard sampling)
    beam_width: Optional[int] = None  # Number of beams (None or 1 = standard sampling)
    candidates_per_beam: Optional[int] = None  # Candidates per beam (default: beam_width)
    stochastic_beam: bool = False  # Stochastic (True) vs deterministic (False) beam search
    use_biased_for_scoring: bool = False  # Score with watermarked (True) vs original (False) model
    
    # Reasoning
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)


@dataclass
class PromptConfig:
    system_message: str = ""  # Custom system message override (auto-generated per mode if empty)
    prefill_answer: str = ""  # prefill answer in the prompt
    preserve_style: bool = True  # emphasize style preservation
    preserve_length: bool = False  # preserve approximate length
    preserve_format: bool = True  # preserve formatting


@dataclass
class EvaluationConfig:
    enable_semantic_similarity: bool = True  # compute semantic similarity
    enable_rouge: bool = True  # compute ROUGE
    enable_bleu: bool = True  # compute BLEU
    enable_perplexity: bool = False  # compute perplexity with separate quality model
    quality_model_name: str = "mistralai/Mistral-7B-v0.3"  # Base model for perplexity evaluation (use base, not instruct; must be different from watermarking models)
    detection_threshold: float = 1e-3  # p-value threshold
    enable_code_evaluation: bool = False  # evaluate functional correctness for code
    entropy_threshold: Optional[float] = None  # if set, only score tokens with entropy < threshold (backward compat)
    enable_detection_only: bool = False  # only do watermark detection
    
    # Multi-test support: Run multiple statistical tests per rephrasing
    # Can be comma-separated strings (e.g., "none,1.5,2.0") or lists
    test_entropy_thresholds: Optional[str] = None  # Comma-separated entropy thresholds (e.g., "none,1.5,2.0,2.5")
    test_watermark_types: Optional[str] = None  # Comma-separated watermark types (e.g., "synthid,synthid-weighted")
    
    def __post_init__(self):
        """Parse comma-separated strings into lists."""
        # Parse entropy thresholds
        if isinstance(self.test_entropy_thresholds, str):
            parts = [p.strip() for p in self.test_entropy_thresholds.split(',')]
            self.test_entropy_thresholds = [
                None if p.lower() in ['none', 'null', ''] else float(p) 
                for p in parts
            ]
        
        # Parse watermark types
        if isinstance(self.test_watermark_types, str):
            self.test_watermark_types = [
                p.strip() for p in self.test_watermark_types.split(',')
            ]
