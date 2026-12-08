# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Process-wide seeding for teacher generation and fine-tuning.

``generate_vllm.run_stage1_vllm`` and ``finetune.run_stage3`` call ``set_global_seed`` first, so the clean, wm_train,
wm_bank, warmup, and distill phases start from a fixed random state.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch on every GPU; also set a few environment defaults unless already set."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Expandable segments reduce CUDA memory fragmentation.
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_SDP_ATTENTION", "never")
