# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Model and LoRA-adapter loading.

``load_causal_lm`` loads the model that the warmup and distill phases fine-tune. ``load_peft_compat`` attaches θ_ref for
every gradient, and each student adapter that the query phase merges. ``best_attn_implementation`` picks the attention
kernel.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM

from .config import ModelSpec, allow_remote_code

# Names accepted in ModelSpec.dtype.
_DTYPE_ALIASES = {
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def resolve_dtype(name: str) -> torch.dtype:
    """Map a dtype name such as ``bf16`` or ``float32`` to the torch dtype."""
    key = name.lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(f"Unsupported dtype: {name}")
    return _DTYPE_ALIASES[key]


def load_peft_compat(base_model, lora_dir):
    """Attach the LoRA adapter in ``lora_dir`` to ``base_model``, dropping config keys the installed PEFT rejects.

    An adapter saved by another PEFT version can carry ``adapter_config.json`` keys that the installed ``LoraConfig``
    rejects with ``TypeError``. The adapter is then loaded from a temporary copy without those keys.
    """
    import json
    import shutil
    import tempfile
    from pathlib import Path

    from peft import PeftModel
    from peft.config import PeftConfig

    config_path = Path(lora_dir) / "adapter_config.json"
    if config_path.exists():
        raw = json.loads(config_path.read_text())
        try:
            PeftConfig.from_pretrained(str(lora_dir))
        except TypeError:
            import inspect

            from peft import LoraConfig

            valid = set(inspect.signature(LoraConfig.__init__).parameters)
            patched = {k: v for k, v in raw.items() if k in valid}
            stripped = set(raw) - set(patched)
            if stripped:
                print(f"  [PEFT compat] Stripped unknown config keys: {stripped}")
            tmp_dir = tempfile.mkdtemp(prefix="peft_compat_")
            for item in Path(lora_dir).iterdir():
                if item.is_file():
                    shutil.copy2(item, Path(tmp_dir) / item.name)
            (Path(tmp_dir) / "adapter_config.json").write_text(json.dumps(patched, indent=2))
            model = PeftModel.from_pretrained(base_model, tmp_dir)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return model
    return PeftModel.from_pretrained(base_model, str(lora_dir))


def best_attn_implementation() -> str:
    """Return ``"flash_attention_2"`` when flash-attn is installed and CUDA is available, else ``"sdpa"``.

    Transformers raises when flash attention is requested without the package, and requirements.txt does not list it.
    Used for fine-tuning and for the Transformers generation fallback of ``detector/query_suspect.py``.
    """
    import importlib.util

    if importlib.util.find_spec("flash_attn") is None:
        return "sdpa"
    try:
        import torch

        if not torch.cuda.is_available():
            return "sdpa"
    except Exception:
        return "sdpa"
    return "flash_attention_2"


def load_causal_lm(spec: ModelSpec) -> AutoModelForCausalLM:
    """Load a causal LM in ``spec.dtype`` for fine-tuning (``finetune.run_stage3``), with the KV cache off."""
    import os

    dtype = resolve_dtype(spec.dtype)
    # Under DDP (torchrun sets LOCAL_RANK) the trainer places each rank's copy; device_map="auto" would spread the
    # model over every visible GPU.
    is_ddp = "LOCAL_RANK" in os.environ
    model = AutoModelForCausalLM.from_pretrained(
        spec.name,
        torch_dtype=dtype,
        trust_remote_code=allow_remote_code(spec.name),
        use_cache=False,
        attn_implementation=best_attn_implementation(),
        **({} if is_ddp else {"device_map": "auto"}),
    )
    model.eval()
    return model
