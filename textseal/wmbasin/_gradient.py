# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Shared reference-model gradients and random projection.

Each vector is the mean, over a set of texts, of the gradient of log p(response | prompt) with respect to the
LoRA weights of θ_ref, the clean probe, randomly projected to d coordinates (PROJECT_DIM by default). build_bank
computes the key directions ξ_k with it and query_suspect the suspect and clean-pool vectors ḡ, so all of them
share coordinates.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import math
import os
import re
import time
from pathlib import Path
from collections.abc import Sequence

import torch
from torch import Tensor

from .standalone.config import allow_remote_code
from .standalone.model_loader import load_peft_compat

logger = logging.getLogger(__name__)

# The full gradient has one coordinate per LoRA weight. A random ±1 projection to PROJECT_DIM coordinates keeps
# inner products approximately (Johnson-Lindenstrauss) and makes each vector small enough to store and compare.
# The dimension and the seed fix the map, so the bank, the clean pool and the query must share both.
PROJECT_DIM = 8192
PROJECT_SEED = 42
ADAM_EPS = 1e-8  # ε of the optional Adam preconditioner 1/(√v + ε)


@functools.lru_cache(maxsize=32)
def _fingerprint_file(
    path: str,
    size: int,
    mtime_ns: int,
    ctime_ns: int,
    inode: int,
    optimizer_path: str,
    optimizer_size: int,
    optimizer_mtime_ns: int,
    optimizer_ctime_ns: int,
    optimizer_inode: int,
) -> str:
    """Return 8 hex digits of SHA-256 over the adapter bytes and the optimizer file's path, size, times and inode.

    The adapter's size, times and inode only key the cache, so a rewritten adapter is hashed again.
    """
    del size, mtime_ns, ctime_ns, inode
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    h.update(repr((optimizer_path, optimizer_size, optimizer_mtime_ns, optimizer_ctime_ns, optimizer_inode)).encode())
    return h.hexdigest()[:8]


def ref_fingerprint(ref_lora: str | Path) -> str:
    """Fingerprint the adapter and selected optimizer state.

    ξ_k and ḡ are comparable only when taken at the same θ_ref, so shards, banks and gradient sidecars store this
    value and their consumers refuse a mismatch. Returns "noref" when there is no adapter file.
    """
    p = Path(ref_lora) / "adapter_model.safetensors"
    if not p.exists():
        return "noref"
    st = p.stat()
    # The optimizer state adam_precond would read; it is identified by path and file status, not hashed.
    opt = _last_checkpoint(ref_lora) / "optimizer.pt"
    if opt.is_file():
        ost = opt.stat()
        opt_sig = (str(opt.resolve()), ost.st_size, ost.st_mtime_ns, ost.st_ctime_ns, ost.st_ino)
    else:
        opt_sig = (str(opt), -1, -1, -1, -1)
    return _fingerprint_file(str(p.resolve()), st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, *opt_sig)


def load_ref_model(base_model: str, ref_lora: str, device) -> torch.nn.Module:
    """Load the unmerged probe LoRA with only adapter weights trainable.

    Gradients are taken with respect to the LoRA A/B weights only. The weights are cast to float32 so the gradients
    accumulate in float32, and eval() turns off LoRA dropout so no random mask enters the gradient.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        device_map=device,
        trust_remote_code=allow_remote_code(base_model),
        use_cache=False,
    )
    # Match embedding shapes before loading the adapter.
    try:
        wtok = AutoTokenizer.from_pretrained(ref_lora, trust_remote_code=allow_remote_code(base_model))
        if model.get_input_embeddings().weight.shape[0] < len(wtok):
            model.resize_token_embeddings(len(wtok))
    except Exception as e:
        logger.debug("no tokenizer alongside %s (%s)", ref_lora, e)

    model = load_peft_compat(model, ref_lora).float()
    model.eval()
    for name, p in model.named_parameters():
        p.requires_grad = ("lora_A" in name) or ("lora_B" in name)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("θ_ref loaded: %s + %s (%d trainable params)", base_model, ref_lora, n_train)
    return model


def _last_checkpoint(ref_lora: str | Path) -> Path:
    """Return the highest-numbered checkpoint-N directory, where the trainer saved optimizer.pt, else ref_lora."""
    root = Path(ref_lora)
    ckpts = [d for d in root.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")] if root.is_dir() else []
    if not ckpts:
        return root
    return max(ckpts, key=lambda d: int(re.search(r"checkpoint-(\d+)", d.name).group(1)))


def adam_precond(
    ref_lora: str | Path,
    model,
    device,
    eps: float = ADAM_EPS,
    clamp_mult: float = 100.0,
) -> dict[str, Tensor]:
    """Load LESS scalers from positional optimizer state; missing state returns {}.

    Each trainable parameter with Adam state gets 1/(√v + eps), v being Adam's second-moment estimate; this rescales
    the gradient the way Adam rescales its updates. Off by default, and bank, pool and query must agree on it.
    """
    opt_path = _last_checkpoint(ref_lora) / "optimizer.pt"
    if not opt_path.exists():
        return {}
    opt = torch.load(str(opt_path), map_location="cpu", weights_only=True)
    state = opt.get("state", {})
    param_ids: list = []
    for grp in opt.get("param_groups", []):
        param_ids.extend(grp.get("params", []))
    if not param_ids:
        param_ids = sorted(state.keys())

    # The state is keyed by position, not by name, so it is matched to the live trainable parameters in order;
    # the count and shape checks catch an adapter with a different layout.
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if len(trainable) != len(param_ids):
        raise ValueError(
            f"Adam v mapping mismatch in {opt_path}: {len(param_ids)} optimizer params vs "
            f"{len(trainable)} live trainable params — model loaded with a different adapter?"
        )
    scalers: dict[str, Tensor] = {}
    for (name, p), pid in zip(trainable, param_ids, strict=True):
        st = state.get(pid)
        if st is None or "exp_avg_sq" not in st:
            continue
        v = st["exp_avg_sq"]
        if tuple(v.shape) != tuple(p.shape):
            raise ValueError(
                f"Adam v shape {tuple(v.shape)} != param {name} {tuple(p.shape)} — "
                "optimizer<->param order is misaligned."
            )
        scalers[name] = 1.0 / (v.to(device=device, dtype=torch.float32).sqrt() + eps)
    # Near-zero v gives huge scalers; capping them at clamp_mult times the median keeps a few weights from
    # dominating the gradient.
    if clamp_mult and clamp_mult > 0 and scalers:
        cap = float(torch.cat([s.flatten() for s in scalers.values()]).median().item()) * clamp_mult
        scalers = {n: s.clamp(max=cap) for n, s in scalers.items()}
    logger.info("Adam precondition ON: %d scalers from %s", len(scalers), opt_path)
    return scalers


def param_order(model) -> tuple[list[tuple[str, int]], int]:
    """Return the name-sorted trainable layout shared by bank and query.

    The projection mixes coordinates by position, so every vector must flatten the parameters in this order.
    Also returns P, the number of trainable weights, which is the projector's input size.
    """
    order, total = [], 0
    for name, p in sorted(model.named_parameters()):
        if p.requires_grad:
            order.append((name, p.numel()))
            total += p.numel()
    return order, total


def _flatten_grads(model, order, device, precond=None) -> Tensor:
    """Concatenate .grad in the given order, applying the Adam scalers if given.

    A parameter without a gradient contributes zeros, so every vector keeps the same layout.
    """
    gmap = {n: p.grad for n, p in model.named_parameters()}
    parts = []
    for name, numel in order:
        g = gmap.get(name)
        if g is None:
            parts.append(torch.zeros(numel, device=device))
            continue
        gf = g.detach().float()
        if precond is not None and name in precond:
            gf = gf * precond[name].to(gf.device)
        parts.append(gf.reshape(-1))
    return torch.cat(parts)


class _BlockProjector:
    """Chunked Rademacher fallback for tests and small models.

    Each call regenerates the ±1 sign blocks from seed + block index instead of storing a d x P matrix.
    """

    backend = "block"
    MAX_ELEMS = 1 << 28  # 268M fp32 = ~1 GB per sign matrix

    def __init__(self, P: int, d: int, seed: int, device):
        self.P, self.d, self.seed, self.device = P, d, seed, device
        self.block = max(1, self.MAX_ELEMS // max(1, d))
        if P > 10_000_000:
            logger.warning("Block projector: P=%d d=%d blocks=%d", P, d, -(-P // self.block))

    def project(self, flat: Tensor) -> Tensor:
        out = torch.zeros(self.d, device=self.device, dtype=torch.float32)
        off, bi = 0, 0
        while off < self.P:
            bsz = min(self.block, self.P - off)
            # A CPU generator gives the same signs on any device.
            gen = torch.Generator(device="cpu").manual_seed(self.seed + bi)
            signs = (torch.randint(0, 2, (self.d, bsz), generator=gen).float() * 2 - 1).to(self.device)
            out += signs @ flat[off : off + bsz].float()
            del signs
            off += bsz
            bi += 1
        return out / math.sqrt(self.d)


class _FastProjector:
    """Chunked fast_jl CUDA projector.

    Each block of at most BLOCK coordinates has its own projector, seeded seed + block index; outputs are summed.
    """

    backend = "fast_jl"
    BLOCK = 1_000_000_000  # < 2^31 so CudaProjector's int32 indexing is safe

    def __init__(self, P: int, d: int, seed: int, device):
        from trak.projectors import CudaProjector, ProjectionType

        self.P, self.d, self.device = P, d, device
        self.blocks = []
        off, bi = 0, 0
        while off < P:
            bsz = min(self.BLOCK, P - off)
            self.blocks.append(
                (
                    off,
                    bsz,
                    CudaProjector(
                        grad_dim=bsz,
                        proj_dim=d,
                        seed=seed + bi,
                        proj_type=ProjectionType.rademacher,
                        device=str(device),
                        max_batch_size=8,
                    ),
                )
            )
            off += bsz
            bi += 1

    def project(self, flat: Tensor) -> Tensor:
        out = torch.zeros(self.d, device=self.device, dtype=torch.float32)
        for off, bsz, proj in self.blocks:
            seg = flat[off : off + bsz].contiguous().view(1, -1)
            # trak adds 1e4 * model_id to the seed; model_id=0 keeps the map fixed by seed + block index.
            out += proj.project(seg, model_id=0).reshape(-1).float()
        return out


# The block fallback draws its signs on the CPU and is very slow for large P; above this size get_projector
# refuses it unless DD_ALLOW_SLOW_PROJECTOR is set.
SLOW_PROJECTOR_MAX_P = int(os.environ.get("DD_SLOW_PROJECTOR_MAX_P", 10_000_000))


def get_projector(P: int, d: int = PROJECT_DIM, seed: int = PROJECT_SEED, device="cpu"):
    """Use fast_jl when available; backends define different random maps.

    The map is fixed by (backend, P, d, seed), so bank, pool and query must agree on all four. Callers record
    projector.backend so that vectors from different backends are never compared.
    """
    try:
        proj = _FastProjector(P, d, seed, device)
        logger.info("Projection: fast_jl (%d block(s), P=%d, d=%d)", len(proj.blocks), P, d)
        return proj
    except Exception as e:
        n_blocks = -(-P // max(1, _BlockProjector.MAX_ELEMS // max(1, d)))
        if P > SLOW_PROJECTOR_MAX_P and not os.environ.get("DD_ALLOW_SLOW_PROJECTOR"):
            raise SystemExit(f"fast_jl unavailable ({e}); install traker[fast] or set DD_ALLOW_SLOW_PROJECTOR=1") from e
        logger.warning("fast_jl unavailable (%s) → block fallback, %d blocks", e, n_blocks)
        return _BlockProjector(P, d, seed, device)


def _tokenize_indexed(tokenizer, records, n_tokens: int, min_tokens: int, max_seq_length: int):
    """Return (source_row, prompt_ids, response_ids) for each record that passes the length filter.

    A response must have min_tokens tokens in full before it is cut to its first n_tokens. The baseline's
    tokenize_responses applies the same rule, so both detectors can score the same rows and tokens.
    """
    out = []
    for source_row, rec in enumerate(records):
        resp = rec.get("response") or rec.get("gen_text") or rec.get("text") or ""
        if not resp:
            continue
        rid = tokenizer.encode(resp, add_special_tokens=False)
        if len(rid) < min_tokens:
            continue
        rid = rid[:n_tokens]
        pid = tokenizer.encode(rec.get("prompt", ""), add_special_tokens=False) if rec.get("prompt") else []
        # Preserve the scored response window; truncate only its prompt.
        max_prompt = max(0, max_seq_length - len(rid))
        if len(pid) > max_prompt:
            pid = pid[len(pid) - max_prompt :]
        out.append((source_row, pid, rid))
    return out


def token_rows_sha256(rows: Sequence[Sequence[int]]) -> str:
    """Hash token-ID rows, row boundaries included; the baseline compares it with the query sidecar's hash."""
    h = hashlib.sha256()
    for row in rows:
        h.update(",".join(str(int(token)) for token in row).encode())
        h.update(b"\n")
    return h.hexdigest()


def _collate(batch, pad_id: int, device):
    """Right-pad prompt + response rows; labels are -100 on the prompt and padding, so log p covers the response."""
    maxlen = max(len(p) + len(r) for p, r in batch)
    seqs, masks, labels = [], [], []
    for pid, rid in batch:
        ids = pid + rid
        pad = maxlen - len(ids)
        seqs.append(ids + [pad_id] * pad)
        labels.append([-100] * len(pid) + list(rid) + [-100] * pad)
        masks.append([1] * len(ids) + [0] * pad)
    t = lambda x: torch.tensor(x, dtype=torch.long, device=device)  # noqa: E731
    return t(seqs), t(masks), t(labels)


@torch.enable_grad()
def avg_loggrad(
    model,
    tokenizer,
    records: Sequence[dict],
    projector,
    order,
    n_texts: int,
    n_tokens: int = 1000,
    min_tokens: int = 1000,
    batch_size: int = 4,
    device="cuda",
    max_seq_length: int = 4096,
    precond: dict[str, Tensor] | None = None,
    log_every: int = 20,
    selected_indices: list[int] | None = None,
    selected_token_ids: list[list[int]] | None = None,
) -> tuple[Tensor, float, int]:
    """Return projected mean ∇log p, its norm, and admitted-text count.

    Uses the first n_texts records that pass the length filter. selected_indices and selected_token_ids, when
    given, receive the source rows and token IDs used, which the query sidecar records.
    """
    indexed = _tokenize_indexed(tokenizer, records, n_tokens, min_tokens, max_seq_length)[:n_texts]
    if selected_indices is not None:
        selected_indices.extend(i for i, _, _ in indexed)
    if selected_token_ids is not None:
        selected_token_ids.extend(list(rid) for _, _, rid in indexed)
    examples = [(pid, rid) for _, pid, rid in indexed]
    if not examples:
        return torch.zeros(projector.d), 0.0, 0

    # Padding is masked out of attention and loss, so any token ID can fill it.
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0

    # .grad sums the gradients of all batches below; dividing by n_scored then gives the mean over texts.
    model.zero_grad(set_to_none=True)
    n_scored, t0 = 0, time.time()
    for bstart in range(0, len(examples), batch_size):
        batch = examples[bstart : bstart + batch_size]
        input_ids, attn, labels = _collate(batch, pad_id, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(str(device).startswith("cuda"))):
            out = model(input_ids=input_ids, attention_mask=attn)
        logits = out.logits.float()
        shift_labels = labels[:, 1:]
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        tok_logp = log_probs.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        loss = -(tok_logp * (shift_labels != -100)).sum()
        loss.backward()
        n_scored += len(batch)
        del out, logits, log_probs, tok_logp, loss
        if (bstart // batch_size + 1) % log_every == 0:
            logger.info("  [grad] %d/%d texts (%.1fs)", n_scored, len(examples), time.time() - t0)

    flat = _flatten_grads(model, order, device, precond=precond)
    flat = flat / max(1, n_scored)
    # Avoid fp16 accumulation overflow inside the projector.
    scale = float(flat.abs().max().item())
    if not math.isfinite(scale) or scale == 0.0:
        raise ValueError(
            f"gradient is degenerate before projection (max|g|={scale}); "
            "check the model, the Adam preconditioner, and the text"
        )
    vec = projector.project(flat / scale) * scale
    del flat
    vec = -vec  # p.grad = Σ∇NLL, so the ∇log p direction is its negative
    if not torch.isfinite(vec).all():
        n_bad = int((~torch.isfinite(vec)).sum())
        raise ValueError(
            f"projected ḡ has {n_bad}/{vec.numel()} non-finite entries even after "
            f"rescaling (max|g|={scale:.4g}). Refusing to write a poisoned gradient."
        )
    logger.info(
        "avg ∇log p: %d texts in %.1fs (bs=%d, ‖·‖=%.4g)", n_scored, time.time() - t0, batch_size, float(vec.norm())
    )
    return vec.detach().float().cpu(), float(vec.norm().item()), n_scored
