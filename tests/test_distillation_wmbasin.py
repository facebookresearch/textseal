# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Tests of WM-Basin (textseal.watermarking.wmbasin and DistillationDetector's wmbasin methods) from the
specification, on a tiny CPU probe (a saved tiny Llama with a LoRA adapter): the projected mean gradient against
torch.autograd, the block projector's matrix and size limit, de-hub against an SVD, the rank test against its formula,
render and frame against the chat template, the probe's settings, the bank file, the checks of a bank, a clean pool
and the prompts (before any gradient), and the input checks (questions formatted twice, the bank's watermark
scheme, decoys sharing keys with the true key, clean pools that record their prompts, the template date, end_of_turn).
Skipped without peft (textseal[wmbasin]).

Run directly:    python tests/test_distillation_wmbasin.py
"""

import atexit
import copy
import dataclasses
import hashlib
import json
import math
import os
import pickle
import shutil
import tempfile
import time

import numpy as np
import torch

from tests.tiny import IntTokenizer, tiny_llama
from textseal.watermarking import wmbasin
from textseal.watermarking.config import DUAL_KEY_OFFSET, WatermarkConfig
from textseal.watermarking.detector import DistillationDetector, WMBasinFeatures

try:
    import peft
except ImportError:
    peft = None
    if __name__ != "__main__":
        import pytest

        pytest.skip("peft is not installed (pip install textseal[wmbasin])", allow_module_level=True)

V, DIM, TRUE_KEY = 64, 32, 1003  # vocabulary, projection dimension, the teacher's key
WORDS = {"<user>": 61, "<assistant>": 62}  # the chat template's words; any other non-integer word is 63
CHAT_TEMPLATE = ("{% for m in messages %}{% if not loop.first %} {% endif %}<{{ m['role'] }}> {{ m['content'] }}"
                 "{% endfor %}{% if add_generation_prompt %} <assistant>{% endif %}")
CHECKED = ("base_model", "ref_fingerprint", "tokenizer", "render_head", "render_tail", "n_tokens", "min_tokens",
           "max_seq_length", "project_dim", "project_seed", "projector_backend", "adam_precondition", "sign",
           "normalized", "clean_subtracted")
_CACHE = {}


class ProbeTokenizer(IntTokenizer):
    """The teacher's (and probe's) tokenizer: space-separated ids (answers use 1 to 60), a pad id, and CHAT_TEMPLATE,
    whose words are ids 61 to 63."""

    pad_token_id = 0

    def __init__(self, name_or_path="int-probe"):
        self.name_or_path, self.calls = name_or_path, []

    def encode(self, text, **kwargs):
        return [int(t) if t.isdigit() else WORDS.get(t, 63) for t in text.split()]

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=True, **kwargs):
        """CHAT_TEMPLATE's rendering; records each call."""
        self.calls.append((copy.deepcopy(messages), add_generation_prompt, tokenize, kwargs))
        return " ".join(f"<{m['role']}> {m['content']}" for m in messages) + " <assistant>" * add_generation_prompt


class CleanTokenizer(ProbeTokenizer):
    """A suspect's tokenizer with an end-of-turn id and special ids that decode(skip_special_tokens=True) drops."""

    def __init__(self, eos_token_id, special_ids):
        super().__init__("clean")
        self.eos_token_id, self.special_ids = eos_token_id, set(special_ids)

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        return " ".join(str(int(i)) for i in ids if not (skip_special_tokens and int(i) in self.special_ids))


class Boom(Exception):
    pass


class Unpicklable:
    pass


def explode(*args, **kwargs):
    raise Boom("gradient computed before the checks")


TOK = ProbeTokenizer()


def tmpdir():
    path = tempfile.mkdtemp(prefix="wmbasin_test_")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def lora(seed, out):
    from peft import LoraConfig, get_peft_model

    base = tiny_llama(0)
    torch.manual_seed(seed)  # after tiny_llama, which seeds torch itself
    model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
                                            init_lora_weights=False))
    model.save_pretrained(out)
    return out


def probe_paths():
    """(model_name, adapter): a saved tiny Llama and a LoRA adapter with nonzero A and B."""
    if "paths" not in _CACHE:
        root = tmpdir()
        tiny_llama(0).save_pretrained(os.path.join(root, "probe"))
        _CACHE["paths"] = os.path.join(root, "probe"), lora(1, os.path.join(root, "adapter"))
    return _CACHE["paths"]


def make_probe(model_name=None, adapter=None, **kwargs):
    args = {"n_tokens": 8, "min_tokens": 8, "project_dim": DIM, "batch_size": 2, "projector": "block", "device": "cpu"}
    args.update(kwargs)
    return wmbasin.WMBasinProbe(model_name or probe_paths()[0], adapter or probe_paths()[1], **args)


def shared_probe():
    if "probe" not in _CACHE:
        _CACHE["probe"] = make_probe()
    return _CACHE["probe"]


def teacher_config(key=TRUE_KEY, **changes):
    return WatermarkConfig(**{"watermark_type": "textseal2", "secret_key": key, "ngram": 3, "prf": "hires", **changes})


def scheme(cfg):
    """What a bank records of the teacher's watermark (textseal2: also rho and key B's policy)."""
    return {k: getattr(cfg, k) for k in ("watermark_type", "ngram", "method", "prf", "repeated_windows", "rho",
                                         "secret_key_b")}


def detector(key=TRUE_KEY, tokenizer=TOK, **changes):
    return DistillationDetector(tokenizer, teacher_config(key, **changes))


def hf_tokenizer(directory, template=CHAT_TEMPLATE):
    """A Hugging Face tokenizer with TOK's ids and a chat template, saved to directory and loaded back."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    vocab = {"<pad>": 0, **{str(i): i for i in range(1, 61)}, "<user>": 61, "<assistant>": 62, "<other>": 63}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<other>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<other>")
    tokenizer.chat_template = template
    tokenizer.save_pretrained(directory)
    return AutoTokenizer.from_pretrained(directory)


def frame(question, system=""):
    """A question in the teacher's format under CHAT_TEMPLATE."""
    return (f"<system> {system} " if system else "") + f"<user> {question.rstrip()}\n <assistant>"


def questions(first, n):
    return [TOK.decode([first, k + 1, k + 2]) for k in range(n)]


def hashes(prompts):
    return sorted({hashlib.sha256(" ".join(p.split()).encode()).hexdigest() for p in prompts})


def reference():
    """The probe from load_probe, its layout, the block projector and its matrix M (columns: M e_i)."""
    if "reference" not in _CACHE:
        model = wmbasin.load_probe(*probe_paths(), "cpu")
        order, n_params = wmbasin.param_order(model)
        projector = wmbasin.get_projector(n_params, DIM, 42, "cpu", "block")
        matrix = torch.stack([projector.project(e) for e in torch.eye(n_params)], 1).double().numpy()
        _CACHE["reference"] = model, order, projector, matrix
    return _CACHE["reference"]


def autograd_vector(texts, prompts=None, n_texts=512, n_tokens=8, min_tokens=8, max_seq_length=4096):
    """M times the mean over the used answers of the gradient of sum_t log p(token t | prefix) (torch.autograd, one
    answer at a time): (vector, n_used). Without a prompt the first token has no context and is not read."""
    model, order, _, matrix = reference()
    params, total, used = dict(model.named_parameters()), 0.0, 0
    for text, prompt in zip(texts, prompts or [""] * len(texts)):
        ids = TOK.encode(text)
        if used == n_texts or not text or len(ids) < min_tokens:
            continue
        ids, prefix = ids[:n_tokens], (TOK.encode(prompt) if prompt else [])
        prefix = prefix[max(0, len(prefix) - max(0, max_seq_length - len(ids))):]
        seq, start = torch.tensor(prefix + ids), max(len(prefix), 1)
        log_probs = torch.log_softmax(model(seq[None]).logits[0].float(), -1)[start - 1:-1]
        log_p = log_probs.gather(1, seq[start:, None]).sum()
        grads = torch.autograd.grad(log_p, [params[name] for name, _ in order], allow_unused=True)
        total = total + torch.cat([(g if g is not None else torch.zeros(n)).reshape(-1).double()
                                   for (_, n), g in zip(order, grads)])
        used += 1
    return (matrix @ (total / used).numpy(), used) if used else (np.zeros(DIM), 0)


def rank_formula(g, bank, keys, true_key, clean=None, n_directions=0):
    """The rank test's formula, with de-hub from numpy's SVD."""
    g, bank, removed = np.asarray(g, dtype=np.float64), np.asarray(bank, dtype=np.float64), 0
    if clean is not None and n_directions > 0:
        mean = clean.mean(0)
        _, s, vt = np.linalg.svd(clean - mean, full_matrices=False)
        directions = vt[:min(n_directions, int((s > s[0] * 1e-10).sum()))]
        g, bank, removed = *((x - mean) - ((x - mean) @ directions.T) @ directions for x in (g, bank)), len(directions)
    scores = bank @ g / (np.linalg.norm(bank, axis=1) + 1e-12)
    i = keys.index(true_key)
    rank, decoys = int((scores >= scores[i]).sum()), np.delete(scores, i)
    return {"p_value": rank / len(keys), "rank": rank, "n_keys": len(keys), "n_directions": removed,
            "z_score": (scores[i] - decoys.mean()) / decoys.std(ddof=1)}


def answers(rng, n, lo=8, hi=14):
    return [TOK.decode(rng.integers(1, 61, int(rng.integers(lo, hi))).tolist()) for _ in range(n)]


def close(a, b, rtol=1e-4):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=rtol * 1e-2 * max(1e-30, np.abs(b).max()))


def raises(error, fn, what, contains=()):
    try:
        fn()
    except error as e:
        missing = [c for c in contains if c not in str(e)]
        assert not missing, f"{what}: the message does not name {missing}: {e}"
        return
    except Exception as e:
        raise AssertionError(f"{what}: {type(e).__name__} instead of {error.__name__}: {e}") from e
    raise AssertionError(f"no {error.__name__}: {what}")


def same_test(result, expected):
    for f in ("rank", "n_keys", "n_directions"):
        assert result[f] == expected[f], (f, result, expected)
    assert math.isclose(result["p_value"], expected["p_value"], rel_tol=1e-12), (result, expected)
    assert math.isclose(result["z_score"], expected["z_score"], rel_tol=1e-6, abs_tol=1e-9), (result, expected)
    assert math.isclose(result["p_value"], 10 ** result["log10_p_value"], rel_tol=1e-9), result
    assert result["detected"] == (result["p_value"] <= 0.01), result


def suspect_features(rng, n=3):
    """WMBasinFeatures of suspect answers to questions outside the bank's (the shared probe)."""
    texts, prompts = answers(rng, n), [frame(q) for q in questions(11, n)]
    return detector().wmbasin_features(shared_probe(), texts, prompts), texts, prompts


def write_bank(path, keys, xi, settings, bank_prompts, n_scored=3, vectors="xi", **changes):
    """A bank file with a complete record (settings, prompt hashes, equal counts, detector()'s watermark scheme),
    changes applied (None drops)."""
    record = {**settings, "prompt_hashes": hashes(bank_prompts), "n_scored": [n_scored] * len(keys), "n_texts": 512,
              "watermark": scheme(teacher_config())}
    for field, value in changes.items():
        if value is None:
            record.pop(field, None)
        else:
            record[field] = value
    torch.save({**record, "keys": list(keys), vectors: torch.as_tensor(np.asarray(xi), dtype=torch.float32)}, path)
    return path


def as_clean(features, rows, bank_prompts):
    """Clean models' vectors as wmbasin_features() results: the settings of `features`, the bank prompts' hashes."""
    return [dataclasses.replace(features, gradient=row, prompt_hashes=hashes(bank_prompts)) for row in rows]


def clean_features(rng, bank_prompts, probe=None, n=20):
    """Clean models' vectors from their answers to the bank prompts (random gradients), and the gradients."""
    base = detector().wmbasin_features(probe or shared_probe(), answers(rng, len(bank_prompts)), bank_prompts)
    rows = rng.standard_normal((n, DIM))
    return [dataclasses.replace(base, gradient=row) for row in rows], rows


def save_pool(directory, rows, prefix="clean"):
    for i, row in enumerate(rows):
        np.save(os.path.join(directory, f"{prefix}_{i:02d}.npy"), row)
    return os.path.join(directory, f"{prefix}_*.npy")


# textseal.watermarking.wmbasin: numerics


def test_probe_loading_fingerprint_and_layout():
    adapter = probe_paths()[1]
    with open(os.path.join(adapter, "adapter_model.safetensors"), "rb") as f:
        weights = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.join(adapter, "adapter_config.json")) as f:
        config = {k: sorted(v) if isinstance(v, list) and all(isinstance(x, str) for x in v) else v
                  for k, v in json.load(f).items()}
    canonical = f"{weights}\n{json.dumps(config, sort_keys=True)}"
    assert wmbasin.fingerprint(adapter) == hashlib.sha256(canonical.encode()).hexdigest()[:8]
    model, order, _, _ = reference()
    assert not model.training
    named = dict(model.named_parameters())
    assert all(p.dtype == torch.float32 for p in named.values())
    trainable = sorted(n for n, p in named.items() if p.requires_grad)
    assert trainable and trainable == sorted(n for n in named if "lora_A" in n or "lora_B" in n), trainable
    assert order == [(n, named[n].numel()) for n in trainable]
    assert wmbasin.param_order(model)[1] == sum(named[n].numel() for n in trainable)


def test_projector():
    x, y = torch.randn(50, dtype=torch.float64), torch.randn(50, dtype=torch.float64)
    block = wmbasin.get_projector(50, 16, 3, "cpu", "block")
    assert block.backend == "block" and block.dim == 16
    out = block.project(x.float())
    assert out.dtype == torch.float32 and out.shape == (16,)
    matrix = torch.stack([block.project(e) for e in torch.eye(50)], 1).double()
    assert torch.allclose(matrix.abs(), torch.full_like(matrix, 1 / math.sqrt(16)), rtol=1e-6)
    combination = 2 * x - 3 * y
    assert torch.allclose(block.project(combination.float()).double(), matrix @ combination, rtol=1e-4, atol=1e-5)
    again = torch.stack([wmbasin.get_projector(50, 16, 3, "cpu", "block").project(e) for e in torch.eye(50)], 1)
    other = torch.stack([wmbasin.get_projector(50, 16, 4, "cpu", "block").project(e) for e in torch.eye(50)], 1)
    assert torch.equal(again.double(), matrix) and not torch.equal(other.double(), matrix)
    auto = wmbasin.get_projector(50, 16, 3, "cpu", "auto")  # no fast_jl on a CPU: block for a small probe
    assert auto.backend == "block" and torch.equal(auto.project(x.float()), out)
    assert wmbasin.get_projector(wmbasin.SLOW_PROJECTOR_LIMIT, 16, 3, "cpu", "auto").backend == "block"
    raises(RuntimeError, lambda: wmbasin.get_projector(wmbasin.SLOW_PROJECTOR_LIMIT + 1, 16, 3, "cpu", "auto"),
           "auto, a large probe, no fast_jl")
    raises(RuntimeError, lambda: wmbasin.get_projector(50, 16, 3, "cpu", "fast_jl"), "fast_jl unavailable")
    raises(ValueError, lambda: wmbasin.get_projector(50, 16, 3, "cpu", "gaussian"), "unknown backend")
    raises(TypeError, lambda: wmbasin.get_projector(50), "dim, seed and device are required")
    assert wmbasin.SLOW_PROJECTOR_LIMIT == 10_000_000 and isinstance(block, wmbasin.BlockProjector)


def test_mean_gradient_is_the_autograd_formula():
    rng = np.random.default_rng(1)
    model, order, projector, _ = reference()
    a = answers(rng, 4)
    texts = ["", TOK.decode([5, 6, 7]), a[0], TOK.decode(list(range(1, 15))), a[1], a[2], a[3]]  # empty, short, long
    prompts = [TOK.decode(rng.integers(1, 61, 6).tolist()) for _ in texts]
    for kwargs, p in (({"n_texts": 3}, None), ({"n_texts": 512, "max_seq_length": 11}, prompts)):  # prompt cut left
        g, n = wmbasin.mean_gradient(model, TOK, texts, p or [""] * len(texts), projector, order, n_tokens=8,
                                     min_tokens=8, batch_size=2, device="cpu", **kwargs)
        expected, n_expected = autograd_vector(texts, p, **kwargs)
        assert isinstance(g, np.ndarray) and g.shape == (DIM,) and n == n_expected, (g.shape, n, n_expected)
        assert close(g, expected), (kwargs, np.abs(g - expected).max() / np.abs(expected).max())
    g, n = wmbasin.mean_gradient(model, TOK, texts[:2], ["", ""], projector, order, 8, 8, 8, device="cpu")
    assert n == 0 and g.shape == (DIM,) and not g.any()
    for value in (0.0, float("nan")):  # zero LoRA: zero gradient; a NaN weight: non-finite gradient
        broken = copy.deepcopy(model)
        with torch.no_grad():
            for _, p in broken.named_parameters():
                if p.requires_grad:
                    p.fill_(value)
        raises(ValueError, lambda broken=broken: wmbasin.mean_gradient(
            broken, TOK, a, [""] * 4, projector, order, 8, 8, 8, device="cpu"), f"degenerate gradient ({value})")


def test_dehub():
    rng = np.random.default_rng(2)
    clean = rng.standard_normal((20, 10)) @ np.diag(np.linspace(3, 0.5, 10))
    mean, directions = wmbasin.fit_dehub(clean, 3)
    _, _, vt = np.linalg.svd(clean - clean.mean(0), full_matrices=False)
    assert np.allclose(mean, clean.mean(0)) and directions.shape == (3, 10)
    assert np.allclose(directions.T @ directions, vt[:3].T @ vt[:3], atol=1e-8)  # the same span
    assert np.allclose(directions @ directions.T, np.eye(3), atol=1e-8)
    assert wmbasin.fit_dehub(clean[:6], 8)[1].shape == (5, 10)  # capped by the centred rank
    mean0, none = wmbasin.fit_dehub(clean, 0)
    assert none.shape == (0, 10) and np.allclose(mean0, clean.mean(0))
    x, rows = rng.standard_normal(10), rng.standard_normal((4, 10))
    assert np.array_equal(wmbasin.apply_dehub(x, mean, none), x)  # no directions: unchanged, not centred
    expected = (rows - mean) - ((rows - mean) @ vt[:3].T) @ vt[:3]
    assert np.allclose(wmbasin.apply_dehub(rows, mean, directions), expected, atol=1e-8)
    assert np.allclose(wmbasin.apply_dehub(rows[1], mean, directions), expected[1], atol=1e-8)
    bad = clean.copy()
    bad[3, 4] = np.nan
    for value, what in ((clean[0], "a vector"), (bad, "a NaN")):
        raises(ValueError, lambda value=value: wmbasin.fit_dehub(value, 2), what)


def test_rank_test_and_bank_file():
    rng = np.random.default_rng(3)
    keys, bank, clean = [11, 12, 13, 14, 15, 16], rng.standard_normal((6, 10)), rng.standard_normal((20, 10))
    bank[4] = bank[2]  # a tie with the true key counts against it
    for t in range(4):
        g = bank[t] + 0.3 * rng.standard_normal(10)
        for clean_, n_dir in ((None, 100), (clean, 3), (clean, 0)):
            result = wmbasin.rank_test(g, bank, keys, 13, clean_, n_dir)
            expected = rank_formula(g, bank, keys, 13, clean_, n_dir)
            for f in ("rank", "n_keys", "n_directions"):
                assert result[f] == expected[f], (f, result, expected)
            assert math.isclose(result["p_value"], expected["p_value"]), (result, expected)
            assert math.isclose(result["z_score"], expected["z_score"], rel_tol=1e-6), (result, expected)
    assert wmbasin.rank_test(bank[2], bank, keys, 13)["rank"] == 2
    raises(KeyError, lambda: wmbasin.rank_test(bank[0], bank, keys, 99), "true key not in the bank")
    raises(ValueError, lambda: wmbasin.rank_test(np.full(10, np.nan), bank, keys, 13), "non-finite scores")
    for vectors in ("xi", "proj"):
        path = os.path.join(tmpdir(), "bank.pt")
        torch.save({"keys": keys, vectors: torch.as_tensor(bank, dtype=torch.float32), "n_tokens": 8}, path)
        got_keys, got, record = wmbasin.load_bank(path)
        assert got_keys == keys and got.dtype == np.float64 and np.allclose(got, bank.astype(np.float32))
        assert record["n_tokens"] == 8
    unsafe = os.path.join(tmpdir(), "unsafe.pt")
    torch.save({"keys": keys, "xi": torch.as_tensor(bank), "object": Unpicklable()}, unsafe)
    raises(pickle.UnpicklingError, lambda: wmbasin.load_bank(unsafe), "weights_only=True")


# textseal.watermarking.wmbasin: format and probe


def test_render_frame_and_prompt_hash():
    tok, asked = ProbeTokenizer(), ["1 2 3 4  \n\n", "5 6"]
    assert wmbasin.render(tok, asked) == [frame(q) for q in asked]  # each question as q.rstrip() + "\n"
    assert wmbasin.render(tok, asked[:1], "be brief") == [frame(asked[0], "be brief")]  # after the system turn
    loaded = hf_tokenizer(os.path.join(tmpdir(), "tokenizer"))  # the template itself, through Hugging Face
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "5 6\n"}]
    assert wmbasin.render(loaded, ["5 6 "], "sys") == [loaded.apply_chat_template(messages, add_generation_prompt=True,
                                                                                    tokenize=False)]
    for system in ("", "be brief"):
        head, tail = wmbasin.frame(tok, system)
        assert (head, tail) == ((f"<system> {system} " if system else "") + "<user> ", "\n <assistant>")
        assert all(wmbasin.render(tok, [q], system)[0] == head + q.rstrip() + tail for q in asked)
    raises(ValueError, lambda: wmbasin.frame(hf_tokenizer(os.path.join(tmpdir(), "t2"), "fixed text")),
           "a template that drops the question")
    prompt = frame("1 2 3")
    assert wmbasin.prompt_hash(prompt) == hashlib.sha256(" ".join(prompt.split()).encode()).hexdigest()
    assert wmbasin.prompt_hash(prompt.replace(" ", "  ")) == wmbasin.prompt_hash(prompt)


def test_probe_settings_and_gradient():
    raises(ValueError, lambda: make_probe(n_tokens=16, min_tokens=8), "min_tokens < n_tokens")
    adapter = probe_paths()[1]
    unloaded = make_probe(model_name=os.path.join(tmpdir(), "not-loaded"), projector="auto", min_tokens=9,
                          max_seq_length=99, project_seed=5)
    settings = unloaded.settings()  # does not load the model (its path does not exist)
    expected = {"ref_lora": adapter, "ref_fingerprint": wmbasin.fingerprint(adapter), "n_tokens": 8, "min_tokens": 9,
                "max_seq_length": 99, "project_dim": DIM, "project_seed": 5, "adam_precondition": False,
                "sign": "grad_log_p", "normalized": False, "clean_subtracted": False}
    assert {k: settings.get(k) for k in expected} == expected and "projector_backend" not in settings, settings
    assert str(settings["base_model"]).endswith("not-loaded"), settings
    assert make_probe(projector="block").settings()["projector_backend"] == "block"
    auto = make_probe(projector="auto")
    loaded = auto.load()
    assert auto.load()[0] is loaded[0] and auto.settings()["projector_backend"] == "block"  # loaded once
    rng = np.random.default_rng(4)
    texts, prompts = answers(rng, 4) + [TOK.decode([1, 2])], [frame(q) for q in questions(7, 5)]
    for n_texts, n_expected in ((None, 4), (2, 2)):
        g, n = auto.gradient(TOK, texts, prompts, n_texts)
        expected_g, n_ref = autograd_vector(texts, prompts, n_texts=n_texts or 512)
        assert n == n_ref == n_expected and close(g, expected_g), (n, n_ref)


# DistillationDetector: WM-Basin


def test_prompts_and_features():
    rng = np.random.default_rng(5)
    teacher, probe = detector(), shared_probe()
    asked = questions(7, 6)
    assert teacher.wmbasin_prompts(probe, asked) == wmbasin.render(TOK, asked, "")
    system = make_probe(system_prompt="be brief")
    assert teacher.wmbasin_prompts(system, asked[:1]) == [frame(asked[0], "be brief")]
    raises(TypeError, lambda: teacher.wmbasin_prompts(probe, asked[0]), "a single question")
    texts, prompts = answers(rng, 5) + [TOK.decode([1, 2])], [frame(q) for q in asked]
    prompts[1] = prompts[0]  # a repeated prompt: one hash
    features = teacher.wmbasin_features(probe, texts, prompts)
    assert isinstance(features, WMBasinFeatures)
    expected_g, n_read = autograd_vector(texts, prompts)
    assert close(features.gradient, expected_g) and (features.n_texts, features.n_texts_read) == (6, n_read) == (6, 5)
    assert features.prompt_hashes == hashes(prompts) and len(features.prompt_hashes) == 5
    assert features.settings == {**probe.settings(), "tokenizer": "int-probe", "render_head": "<user> ",
                                 "render_tail": "\n <assistant>"}, features.settings
    assert teacher.wmbasin_features(probe, texts, prompts, n_texts=2).n_texts_read == 2
    nameless = ProbeTokenizer()
    del nameless.name_or_path
    assert detector(tokenizer=nameless).wmbasin_features(probe, texts[:1], prompts[:1]).settings["tokenizer"] == ""
    raises(TypeError, lambda: teacher.wmbasin_features(probe, texts[0], prompts[:1]), "a single answer")
    for bad, what in ((None, "no prompts"), (prompts[0], "a single prompt"), (prompts[:2], "two prompts for six"),
                      (asked, "prompts outside the frame"), ([p + " 5" for p in prompts], "not ending with the tail")):
        raises(ValueError, lambda bad=bad: teacher.wmbasin_features(probe, texts, bad), what)


def test_build_wmbasin_bank():
    rng = np.random.default_rng(6)
    teacher, probe = detector(), shared_probe()
    bank_prompts = teacher.wmbasin_prompts(probe, questions(9, 3))
    by_key = {k: answers(rng, 3) for k in range(1000, 1006)}
    out = os.path.join(tmpdir(), "bank.pt")
    assert teacher.build_wmbasin_bank(probe, by_key, bank_prompts, out=out) == out and not os.path.exists(out + ".tmp")
    saved = torch.load(out, map_location="cpu", weights_only=False)
    assert saved["xi"].dtype == torch.float32 and tuple(saved["xi"].shape) == (6, DIM)
    assert [int(k) for k in saved["keys"]] == list(by_key) and list(saved["n_scored"]) == [3] * 6
    assert saved["n_texts"] == 512 and saved["prompt_hashes"] == hashes(bank_prompts), saved
    settings = teacher.wmbasin_features(probe, by_key[1000], bank_prompts).settings
    assert all(saved.get(k) == v for k, v in settings.items()), (saved, settings)
    keys, xi, _ = wmbasin.load_bank(out)
    for i, key in enumerate(keys):
        assert close(xi[i], autograd_vector(by_key[key], bank_prompts)[0]), key
    raises(ValueError, lambda: detector(key=7).build_wmbasin_bank(probe, by_key, bank_prompts, out=out),
           "the true key is not among the keys")
    uneven = {**by_key, 1001: by_key[1001][:2] + [TOK.decode([1, 2, 3])]}  # key 1001: 2 usable answers
    raises(ValueError, lambda: teacher.build_wmbasin_bank(probe, uneven, bank_prompts, out=os.path.join(tmpdir(), "u")),
           "unequal counts", contains=("2", "3"))
    even = teacher.build_wmbasin_bank(probe, uneven, bank_prompts, out=os.path.join(tmpdir(), "e.pt"), n_texts=2)
    _, even_xi, record = wmbasin.load_bank(even)
    assert record["n_texts"] == 2 and list(record["n_scored"]) == [2] * 6
    assert close(even_xi[3], autograd_vector(by_key[1003], bank_prompts, n_texts=2)[0])
    empty = {TRUE_KEY: [TOK.decode([1, 2, 3])] * 3, 1000: [TOK.decode([4, 5])] * 3}
    raises(ValueError, lambda: teacher.build_wmbasin_bank(probe, empty, bank_prompts, out=os.path.join(tmpdir(), "z")),
           "no key reaches min_tokens")


def test_detect_wmbasin_features_result():
    rng = np.random.default_rng(7)
    teacher = detector()
    features, _, _ = suspect_features(rng)
    keys, xi, pool = list(range(1000, 1006)), rng.standard_normal((6, DIM)), rng.standard_normal((20, DIM))
    bank_prompts = [frame(q) for q in questions(9, 3)]
    path = write_bank(os.path.join(tmpdir(), "bank.pt"), keys, xi, features.settings, bank_prompts)
    result = teacher.detect_wmbasin_features(features, path, as_clean(features, pool, bank_prompts), n_directions=4)
    same_test(result, rank_formula(features.gradient, xi.astype(np.float32), keys, TRUE_KEY, pool, 4))
    assert (result["n_texts"], result["n_texts_read"], result["n_tokens"]) == (3, 3, 3 * 8), result
    assert "unchecked" not in result, result
    hundred = rng.standard_normal((100, DIM))  # rank 1 of 100 is p = 0.01: detected
    hundred[3] = features.gradient
    path = write_bank(os.path.join(tmpdir(), "b.pt"), range(1000, 1100), hundred, features.settings, [frame("9 9 9")])
    clean = as_clean(features, pool, [frame("9 9 9")])
    result = teacher.detect_wmbasin_features(features, path, clean, n_directions=4)
    assert result["rank"] == 1 and result["p_value"] == 0.01 and result["detected"], result
    empty = dataclasses.replace(features, n_texts_read=0, gradient=np.zeros(DIM))
    result = teacher.detect_wmbasin_features(empty, path, clean, n_directions=4)
    assert (result["p_value"], result["log10_p_value"], result["z_score"], result["detected"], result["rank"],
            result["n_keys"], result["n_directions"]) == (1.0, 0.0, 0.0, False, None, 100, 0), result


def test_detect_wmbasin_checks():
    rng = np.random.default_rng(8)
    teacher = detector()
    features, _, _ = suspect_features(rng)
    settings, bank_prompts = features.settings, [frame(q) for q in questions(9, 3)]
    keys, xi, pool = list(range(1000, 1008)), rng.standard_normal((8, DIM)), rng.standard_normal((20, DIM))
    path = write_bank(os.path.join(tmpdir(), "bank.pt"), keys, xi, settings, bank_prompts)
    expected = rank_formula(features.gradient, xi.astype(np.float32), keys, TRUE_KEY, pool, 4)
    clean = as_clean(features, pool, bank_prompts)

    def detect(bank=path, clean_pool=clean, n_directions=4, allow_unchecked=False, features=features):
        return teacher.detect_wmbasin_features(features, bank, clean_pool, n_directions, allow_unchecked)

    raises(ValueError, lambda: detect(bank=None), "no bank")
    raises(ValueError, lambda: detect(clean_pool=None), "no clean pool")
    same_test(detect(clean_pool=None, n_directions=0), rank_formula(features.gradient, xi.astype(np.float32), keys,
                                                                    TRUE_KEY))  # without directions: no pool
    raises(KeyError, lambda: detector(key=7).detect_wmbasin_features(features, path, clean, 4), "true key not in bank")
    for field in CHECKED:  # a checked setting that differs
        value = settings[field]
        changed = (not value) if isinstance(value, bool) else value + 1 if isinstance(value, int) else f"{value}x"
        drifted = dataclasses.replace(features, settings={**settings, field: changed})
        raises(ValueError, lambda drifted=drifted: detect(features=drifted), f"{field} drift", contains=(field,))
    other_adapter = dataclasses.replace(features, settings={**settings, "ref_fingerprint": "0badf00d"})
    raises(ValueError, lambda: detect(features=other_adapter), "ref_fingerprint hint", contains=("adapter",))
    same_test(detect(features=dataclasses.replace(features, settings={**settings, "ref_lora": "/elsewhere"})),
              expected)  # ref_lora is never compared
    root = tmpdir()
    unchecked = {"render_tail": write_bank(os.path.join(root, "a.pt"), keys, xi, settings, bank_prompts,
                                           render_tail=None),
                 "tokenizer": write_bank(os.path.join(root, "b.pt"), keys, xi, settings, bank_prompts, tokenizer=""),
                 "projector_backend": write_bank(os.path.join(root, "c.pt"), keys, xi,
                                                 {**settings, "projector_backend": None}, bank_prompts),
                 "prompt_hashes": write_bank(os.path.join(root, "d.pt"), keys, xi, settings, bank_prompts,
                                             prompt_hashes=None)}
    for field, bank in unchecked.items():
        raises(ValueError, lambda bank=bank: detect(bank=bank), f"a bank without {field}", contains=(field,))
        result = detect(bank=bank, allow_unchecked=True)
        assert field in result.get("unchecked", ()), (field, result)
        same_test(result, expected)
    lacking = dataclasses.replace(features, settings={k: v for k, v in settings.items() if k != "sign"})
    raises(ValueError, lambda: detect(features=lacking), "features without sign", contains=("sign",))
    assert "sign" in detect(features=lacking, allow_unchecked=True)["unchecked"]
    uneven = write_bank(os.path.join(root, "uneven.pt"), keys, xi, settings, bank_prompts)
    torch.save({**torch.load(uneven, weights_only=False), "n_scored": [3] * 7 + [2]}, uneven)
    raises(ValueError, lambda: detect(bank=uneven), "unequal n_scored")
    overlap = dataclasses.replace(features, prompt_hashes=sorted(features.prompt_hashes + hashes(bank_prompts[:1])))
    raises(ValueError, lambda: detect(features=overlap), "a bank prompt among the suspect's")
    pool_dir = tmpdir()  # an array or a glob records nothing: allow_unchecked (its refusal: a test of its own)
    same_test(detect(clean_pool=save_pool(pool_dir, pool), allow_unchecked=True), expected)
    raises(FileNotFoundError, lambda: detect(clean_pool=os.path.join(pool_dir, "none_*.npy"), allow_unchecked=True),
           "a glob without match")
    same_test(detect(clean_pool=clean), expected)
    other = list(clean)
    other[5] = dataclasses.replace(clean[5], settings={**settings, "n_tokens": 7})
    raises(ValueError, lambda: detect(clean_pool=other), "a clean vector with other settings",
           contains=("clean vector",))
    raises(ValueError, lambda: detect(clean_pool=clean[:5]), "n = n_directions + 1")
    raises(ValueError, lambda: detect(clean_pool=pool[:, :DIM - 1], allow_unchecked=True), "another dimension")
    same_test(detect(clean_pool=clean[:6]), rank_formula(features.gradient, xi.astype(np.float32), keys, TRUE_KEY,
                                                         pool[:6], 4))  # n = n_directions + 2


def test_detect_wmbasin_checks_before_gradients():
    rng = np.random.default_rng(9)
    teacher, probe = detector(), shared_probe()
    features, texts, prompts = suspect_features(rng)
    bank_prompts = [frame(q) for q in questions(9, 3)]
    keys, xi, pool = list(range(1000, 1008)), rng.standard_normal((8, DIM)), rng.standard_normal((20, DIM))
    path = write_bank(os.path.join(tmpdir(), "bank.pt"), keys, xi, features.settings, bank_prompts)
    clean = as_clean(features, pool, bank_prompts)
    same_test(teacher.detect_wmbasin(probe, texts, prompts, path, clean, n_directions=4),
              rank_formula(features.gradient, xi.astype(np.float32), keys, TRUE_KEY, pool, 4))
    rigged = make_probe()
    rigged.gradient = explode
    original = wmbasin.mean_gradient
    wmbasin.mean_gradient = explode
    try:
        cases = (({"bank": None}, ValueError, prompts), ({"clean_pool": None}, ValueError, prompts),
                 ({"bank": write_bank(os.path.join(tmpdir(), "drift.pt"), keys, xi, features.settings, bank_prompts,
                                      n_tokens=7)}, ValueError, prompts),
                 ({}, ValueError, bank_prompts[:2] + prompts[2:3]))
        for kwargs, error, asked in cases:
            args = {"bank": path, "clean_pool": clean, **kwargs}
            raises(error, lambda args=args, asked=asked: teacher.detect_wmbasin(
                rigged, texts, asked, args["bank"], args["clean_pool"], 4), f"detect_wmbasin {sorted(kwargs)}")
        raises(KeyError, lambda: detector(key=7).detect_wmbasin(rigged, texts, prompts, path, clean, 4), "unknown key")
    finally:
        wmbasin.mean_gradient = original


# Input checks: questions formatted twice, the bank's watermark scheme, colliding decoys, clean pools, the template date,
# end_of_turn


def test_render_refuses_questions_already_in_the_teachers_format():
    tok, probe, teacher = ProbeTokenizer(), shared_probe(), detector()
    for question in (frame("1 2 3"), "<user> 1 2 3", "1 2 3 <assistant>", "\n <user> 1 2", "1 2 <assistant>  \n"):
        raises(ValueError, lambda q=question: wmbasin.render(tok, [q]), f"render {question!r}")
        raises(ValueError, lambda q=question: wmbasin.render(tok, ["5 6", q]), f"render {question!r} after a plain one")
        raises(ValueError, lambda q=question: teacher.wmbasin_prompts(probe, [q]), f"wmbasin_prompts {question!r}")
    system = make_probe(system_prompt="be brief")
    for question in (frame("1 2 3", "be brief"), "<system> be brief <user> 1 2", frame("1 2 3")):
        raises(ValueError, lambda q=question: wmbasin.render(tok, [q], "be brief"), f"render {question!r}, system")
        raises(ValueError, lambda q=question: teacher.wmbasin_prompts(system, [q]), f"wmbasin_prompts {question!r}")
    plain = ["1 2 3", "1 <user> 2 <assistant> 3", " 5 6 "]  # the template's words inside a question: plain
    assert wmbasin.render(tok, plain) == [frame(q) for q in plain]
    assert teacher.wmbasin_prompts(probe, plain) == [frame(q) for q in plain]
    headless = hf_tokenizer(os.path.join(tmpdir(), "headless"), "{% for m in messages %}{{ m['content'] }}{% endfor %}"
                            "{% if add_generation_prompt %} <assistant>{% endif %}")
    assert wmbasin.frame(headless) == ("", "\n <assistant>")
    assert wmbasin.render(headless, ["1 2 3"]) == ["1 2 3\n <assistant>"]  # an empty head is ignored
    raises(ValueError, lambda: wmbasin.render(headless, ["1 2 3 <assistant>"]), "the tail of a headless template")
    tailless = hf_tokenizer(os.path.join(tmpdir(), "tailless"), "{% for m in messages %}<user> {{ m['content'] }}"
                            "{% endfor %}")
    assert wmbasin.frame(tailless) == ("<user> ", "\n")
    assert wmbasin.render(tailless, ["1 2 3"]) == ["<user> 1 2 3\n"]  # a tail of whitespace only is ignored
    raises(ValueError, lambda: wmbasin.render(tailless, ["<user> 1 2 3"]), "the head of a tailless template")


def test_prompts_rendered_twice_are_refused_before_any_gradient():
    rng = np.random.default_rng(11)
    teacher, probe = detector(), shared_probe()
    bank_prompts = teacher.wmbasin_prompts(probe, questions(9, 3))
    prompts = teacher.wmbasin_prompts(probe, questions(11, 3))
    by_key = {k: answers(rng, 3) for k in range(1000, 1006)}
    path = teacher.build_wmbasin_bank(probe, by_key, bank_prompts, out=os.path.join(tmpdir(), "bank.pt"))
    texts = answers(rng, 3)
    twice = [frame(p) for p in bank_prompts]  # head + rendered prompt + tail: the bank's questions, formatted twice
    assert twice[0] == "<user> <user> 9 1 2\n <assistant>\n <assistant>"
    assert not set(hashes(twice)) & set(hashes(bank_prompts))  # the bank's prompt hashes do not catch them
    assert teacher.detect_wmbasin(probe, texts, prompts, path, None, n_directions=0)["n_texts_read"] == 3  # control
    raises(ValueError, lambda: teacher.detect_wmbasin(probe, texts, twice, path, None, n_directions=0),
           "the bank's own questions rendered twice: a p-value")
    rigged, system = make_probe(), make_probe(system_prompt="be brief")
    rigged.gradient = system.gradient = explode
    system_twice = [frame(p, "be brief") for p in teacher.wmbasin_prompts(system, questions(11, 3))]
    original = wmbasin.mean_gradient
    wmbasin.mean_gradient = explode
    try:
        cases = ((lambda: teacher.wmbasin_features(rigged, texts, twice), "wmbasin_features"),
                 (lambda: teacher.wmbasin_features(rigged, texts, prompts[:2] + [frame(prompts[2])]), "one of three"),
                 (lambda: teacher.wmbasin_features(system, texts, system_twice), "wmbasin_features, system prompt"),
                 (lambda: teacher.build_wmbasin_bank(rigged, by_key, twice, out=os.path.join(tmpdir(), "b.pt")),
                  "build_wmbasin_bank"),
                 (lambda: teacher.detect_wmbasin(rigged, texts, [frame(p) for p in prompts], path, None, 0),
                  "detect_wmbasin"))
        for call, what in cases:
            raises(ValueError, call, what)
    finally:
        wmbasin.mean_gradient = original


def test_bank_records_the_watermark_scheme():
    rng = np.random.default_rng(12)
    teacher, probe = detector(), shared_probe()
    bank_prompts = teacher.wmbasin_prompts(probe, questions(9, 3))
    path = teacher.build_wmbasin_bank(probe, {k: answers(rng, 3) for k in range(1000, 1006)}, bank_prompts,
                                      out=os.path.join(tmpdir(), "bank.pt"))
    saved = torch.load(path, map_location="cpu", weights_only=False)
    assert saved.get("watermark") == {"watermark_type": "textseal2", "ngram": 3, "method": "uniform", "prf": "hires",
                                      "repeated_windows": "reuse", "rho": 0.9, "secret_key_b": -1}, saved["watermark"]
    features, texts, prompts = suspect_features(rng)
    clean, _ = clean_features(rng, bank_prompts)
    assert "unchecked" not in teacher.detect_wmbasin_features(features, path, clean, 4)  # the same scheme
    for field, value in (("watermark_type", "textseal"), ("ngram", 4), ("prf", "textseal"), ("method", "binary")):
        other = detector(**{field: value})  # the same true key
        raises(ValueError, lambda other=other: other.detect_wmbasin_features(features, path, clean, 4),
               f"another {field}")
    other = detector(ngram=4)
    raises(ValueError, lambda: other.detect_wmbasin(probe, texts, prompts, path, clean, 4), "detect_wmbasin, ngram 4")
    bare = os.path.join(tmpdir(), "bare.pt")
    torch.save({k: v for k, v in saved.items() if k != "watermark"}, bare)
    raises(ValueError, lambda: teacher.detect_wmbasin_features(features, bare, clean, 4), "a bank without watermark")
    result = teacher.detect_wmbasin_features(features, bare, clean, 4, allow_unchecked=True)
    assert "watermark" in result.get("unchecked", ()), result


def test_decoys_must_not_share_keys_with_the_true_key():
    rng = np.random.default_rng(13)
    probe, teacher = shared_probe(), detector(key=20000)  # keys A and B: 20000 and 32345
    assert DUAL_KEY_OFFSET == 12345
    bank_prompts = teacher.wmbasin_prompts(probe, questions(9, 3))
    by_key = {20000: answers(rng, 3), 1000: answers(rng, 3), 1001: answers(rng, 3)}

    def out(name):
        return os.path.join(tmpdir(), name)

    for decoy in (20000 + DUAL_KEY_OFFSET, 20000 - DUAL_KEY_OFFSET):  # {k, k + 12345} meets {key A, key B}
        raises(ValueError, lambda decoy=decoy: teacher.build_wmbasin_bank(
            probe, {**by_key, decoy: by_key[1000]}, bank_prompts, out=out("c.pt")), f"decoy {decoy}")
    explicit = detector(key=20000, secret_key_b=5000)  # keys A and B: 20000 and 5000
    raises(ValueError, lambda: explicit.build_wmbasin_bank(probe, {**by_key, 5000: by_key[1000]}, bank_prompts,
                                                           out=out("c.pt")), "decoy = key B")
    explicit.build_wmbasin_bank(probe, {**by_key, 32345: by_key[1000]}, bank_prompts, out=out("e.pt"))  # not key B here
    path = teacher.build_wmbasin_bank(probe, by_key, bank_prompts, out=out("bank.pt"))
    saved = torch.load(path, map_location="cpu", weights_only=False)
    texts, prompts = answers(rng, 3), teacher.wmbasin_prompts(probe, questions(11, 3))
    for decoy, collides in ((20000 + DUAL_KEY_OFFSET, True), (5555, False)):  # the bank's decoy 1000 replaced
        edited = out(f"edited_{decoy}.pt")
        torch.save({**saved, "keys": [decoy if int(k) == 1000 else int(k) for k in saved["keys"]]}, edited)
        if collides:
            raises(ValueError, lambda edited=edited: teacher.detect_wmbasin(probe, texts, prompts, edited, None,
                                                                            n_directions=0), "a colliding decoy")
        else:
            assert teacher.detect_wmbasin(probe, texts, prompts, edited, None, n_directions=0)["n_keys"] == 3


def test_textgrain_decoys_use_its_key_b_offset():
    rng = np.random.default_rng(18)
    probe = shared_probe()
    teacher = detector(key=20000, watermark_type="textgrain", key_routing=True)  # keys A and B: 20000 and 24200
    assert teacher.wm_config.textgrain_key_b_offset == 4200
    bank_prompts = teacher.wmbasin_prompts(probe, questions(9, 3))
    by_key = {20000: answers(rng, 3), 1000: answers(rng, 3), 1001: answers(rng, 3)}

    def out(name):
        return os.path.join(tmpdir(), name)

    for decoy in (20000 + 4200, 20000 - 4200):  # {k, k + 4200} meets {key A, key B}
        raises(ValueError, lambda decoy=decoy: teacher.build_wmbasin_bank(
            probe, {**by_key, decoy: by_key[1000]}, bank_prompts, out=out("c.pt")), f"textGrain decoy {decoy}")
    path = teacher.build_wmbasin_bank(probe, {**by_key, 20000 + DUAL_KEY_OFFSET: by_key[1000]}, bank_prompts,
                                      out=out("bank.pt"))  # not textGrain's key B
    texts, prompts = answers(rng, 3), teacher.wmbasin_prompts(probe, questions(11, 3))
    assert teacher.detect_wmbasin(probe, texts, prompts, path, None, n_directions=0)["n_keys"] == 4
    saved, edited = torch.load(path, map_location="cpu", weights_only=False), out("edited.pt")
    torch.save({**saved, "keys": [24200 if int(k) == 1000 else int(k) for k in saved["keys"]]}, edited)
    raises(ValueError, lambda: teacher.detect_wmbasin(probe, texts, prompts, edited, None, n_directions=0),
           "a bank with a colliding textGrain decoy")
    one_key = detector(key=20000, watermark_type="textgrain")  # without key routing, key B is not used
    one_key.build_wmbasin_bank(probe, {**by_key, 24200: by_key[1000]}, bank_prompts, out=out("one.pt"))


def test_bank_without_answer_counts_is_unchecked():
    rng = np.random.default_rng(19)
    teacher = detector()
    features, _, _ = suspect_features(rng)
    bank_prompts = [frame(q) for q in questions(9, 3)]
    keys, xi, rows = list(range(1000, 1008)), rng.standard_normal((8, DIM)), rng.standard_normal((20, DIM))
    path = write_bank(os.path.join(tmpdir(), "bank.pt"), keys, xi, features.settings, bank_prompts)
    clean = as_clean(features, rows, bank_prompts)
    expected = rank_formula(features.gradient, xi.astype(np.float32), keys, TRUE_KEY, rows, 4)
    countless = os.path.join(tmpdir(), "countless.pt")  # equal answer counts per key: unknown
    torch.save({k: v for k, v in torch.load(path, weights_only=False).items() if k != "n_scored"}, countless)
    raises(ValueError, lambda: teacher.detect_wmbasin_features(features, countless, clean, 4),
           "a bank without n_scored", contains=("n_scored",))
    result = teacher.detect_wmbasin_features(features, countless, clean, 4, allow_unchecked=True)
    assert "n_scored" in result.get("unchecked", ()), result
    same_test(result, expected)


def test_clean_vectors_must_record_their_prompts():
    rng = np.random.default_rng(20)
    teacher = detector()
    features, _, _ = suspect_features(rng)
    bank_prompts = [frame(q) for q in questions(9, 3)]
    keys, xi, rows = list(range(1000, 1008)), rng.standard_normal((8, DIM)), rng.standard_normal((20, DIM))
    path = write_bank(os.path.join(tmpdir(), "bank.pt"), keys, xi, features.settings, bank_prompts)
    clean = as_clean(features, rows, bank_prompts)
    expected = rank_formula(features.gradient, xi.astype(np.float32), keys, TRUE_KEY, rows, 4)
    for missing in ([], None):  # a clean vector whose prompts are unknown: maybe the suspect's, or not the bank's
        pool = list(clean)
        pool[3] = dataclasses.replace(clean[3], prompt_hashes=missing)
        raises(ValueError, lambda pool=pool: teacher.detect_wmbasin_features(features, path, pool, 4),
               f"a clean vector with prompt_hashes={missing}", contains=("clean vectors [3]",))
        result = teacher.detect_wmbasin_features(features, path, pool, 4, allow_unchecked=True)
        assert "clean_prompt_hashes" in result.get("unchecked", ()), result
        same_test(result, expected)


def test_fingerprint_covers_the_adapter_configuration():
    adapter, root = probe_paths()[1], tmpdir()

    def copy_with(name, **changes):
        """The adapter's weights with its configuration changed, keys written in reverse order."""
        out = os.path.join(root, name)
        shutil.copytree(adapter, out)
        with open(os.path.join(out, "adapter_config.json")) as f:
            config = {**json.load(f), **changes}
        with open(os.path.join(out, "adapter_config.json"), "w") as f:
            json.dump(dict(reversed(config.items())), f, indent=1)
        return out

    with open(os.path.join(adapter, "adapter_config.json")) as f:
        modules = json.load(f)["target_modules"]
    assert sorted(modules) == ["q_proj", "v_proj"], modules  # saved from a set: in any order
    for name, changes in (("same", {}), ("reordered", {"target_modules": modules[::-1]})):
        assert wmbasin.fingerprint(copy_with(name, **changes)) == wmbasin.fingerprint(adapter), name
    for field, value in (("lora_alpha", 16), ("use_rslora", True), ("r", 8), ("target_modules", ["q_proj"])):
        other = copy_with(field, **{field: value})  # the same tensors, other effective weights
        assert wmbasin.fingerprint(other) != wmbasin.fingerprint(adapter), field
        assert make_probe(adapter=other).settings()["ref_fingerprint"] == wmbasin.fingerprint(other), field


def test_clean_vectors_must_answer_the_bank_prompts_only():
    rng = np.random.default_rng(14)
    teacher, probe = detector(), shared_probe()
    bank_prompts = teacher.wmbasin_prompts(probe, questions(9, 3))
    path = teacher.build_wmbasin_bank(probe, {k: answers(rng, 3) for k in range(1000, 1006)}, bank_prompts,
                                      out=os.path.join(tmpdir(), "bank.pt"))
    keys, xi, _ = wmbasin.load_bank(path)
    texts, prompts = answers(rng, 3), teacher.wmbasin_prompts(probe, questions(11, 3))
    rows, g = rng.standard_normal((20, DIM)), autograd_vector(texts, prompts)[0]

    def clean_on(clean_prompts):
        base = teacher.wmbasin_features(probe, answers(rng, len(clean_prompts)), clean_prompts)
        return [dataclasses.replace(base, gradient=row) for row in rows]

    for clean_prompts in (bank_prompts, bank_prompts[:2]):  # the bank prompts, or some of them
        same_test(teacher.detect_wmbasin(probe, texts, prompts, path, clean_on(clean_prompts), 4),
                  rank_formula(g, xi, keys, TRUE_KEY, rows, 4))
    for clean_prompts, what in ((prompts, "the suspect's own questions"), (bank_prompts + prompts[:1], "and one of"),
                                (teacher.wmbasin_prompts(probe, questions(13, 3)), "other questions")):
        clean = clean_on(clean_prompts)
        raises(ValueError, lambda clean=clean: teacher.detect_wmbasin(probe, texts, prompts, path, clean, 4),
               f"clean vectors on {what}")


def test_array_and_glob_pools_need_allow_unchecked():
    rng = np.random.default_rng(15)
    teacher = detector()
    features, texts, prompts = suspect_features(rng)
    bank_prompts = [frame(q) for q in questions(9, 3)]
    keys, xi, rows = list(range(1000, 1008)), rng.standard_normal((8, DIM)), rng.standard_normal((20, DIM))
    path = write_bank(os.path.join(tmpdir(), "bank.pt"), keys, xi, features.settings, bank_prompts)
    expected = rank_formula(features.gradient, xi.astype(np.float32), keys, TRUE_KEY, rows, 4)
    assert "unchecked" not in teacher.detect_wmbasin_features(features, path, as_clean(features, rows, bank_prompts), 4)
    for pool, what in ((rows, "an array"), (save_pool(tmpdir(), rows), "a glob of .npy files")):
        raises(ValueError, lambda pool=pool: teacher.detect_wmbasin_features(features, path, pool, 4), what)
        result = teacher.detect_wmbasin_features(features, path, pool, 4, allow_unchecked=True)
        assert "clean_pool" in result.get("unchecked", ()), (what, result)
        same_test(result, expected)
    raises(ValueError, lambda: teacher.detect_wmbasin(shared_probe(), texts, prompts, path, rows, 4), "detect_wmbasin")


def test_suspect_features_must_record_their_prompts():
    rng = np.random.default_rng(16)
    teacher = detector()
    features, _, _ = suspect_features(rng)
    bank_prompts = [frame(q) for q in questions(9, 3)]
    keys, xi, rows = list(range(1000, 1008)), rng.standard_normal((8, DIM)), rng.standard_normal((20, DIM))
    path = write_bank(os.path.join(tmpdir(), "bank.pt"), keys, xi, features.settings, bank_prompts)
    clean = as_clean(features, rows, bank_prompts)
    expected = rank_formula(features.gradient, xi.astype(np.float32), keys, TRUE_KEY, rows, 4)
    for missing in ([], None):  # answers whose prompts are unknown: the overlap with the bank prompts is unchecked
        anonymous = dataclasses.replace(features, prompt_hashes=missing)
        raises(ValueError, lambda f=anonymous: teacher.detect_wmbasin_features(f, path, clean, 4),
               f"suspect prompt_hashes={missing}", contains=("suspect_prompt_hashes",))
        result = teacher.detect_wmbasin_features(anonymous, path, clean, 4, allow_unchecked=True)
        assert "suspect_prompt_hashes" in result.get("unchecked", ()), result
        same_test(result, expected)
    no_answers = dataclasses.replace(features, n_texts=0, n_texts_read=0, gradient=np.zeros(DIM), prompt_hashes=[])
    assert "unchecked" not in teacher.detect_wmbasin_features(no_answers, path, clean, 4)  # no answers, no prompts


def test_bank_records_the_schemes_generation_settings():
    rng = np.random.default_rng(17)
    probe = shared_probe()
    features, _, _ = suspect_features(rng)
    cases = (({}, (("rho", 0.5), ("secret_key_b", 5000), ("repeated_windows", "skip"))),  # textseal2
             ({"watermark_type": "textseal", "prf": "textseal"},
              (("mixing_alpha", 0.7), ("repeated_windows", "per_key"), ("secret_key_b", 5000))),
             ({"watermark_type": "greenlist", "method": "binary"}, (("gamma", 0.25), ("delta", 1.0),
                                                                     ("key_routing", True))),
             ({"watermark_type": "textgrain", "key_routing": True},
              (("textgrain_beta", 0.3), ("mixing_alpha", 0.7), ("textgrain_key_b_offset", 4300))))
    for base, changes in cases:
        teacher = detector(**base)
        bank_prompts = teacher.wmbasin_prompts(probe, questions(9, 3))
        path = teacher.build_wmbasin_bank(probe, {k: answers(rng, 3) for k in (1000, 1001, TRUE_KEY)}, bank_prompts,
                                          out=os.path.join(tmpdir(), "bank.pt"))
        clean, _ = clean_features(rng, bank_prompts)
        assert "unchecked" not in teacher.detect_wmbasin_features(features, path, clean, 4), base
        for field, value in changes:  # a setting that changes the teacher's watermark: another bank
            other = detector(**base, **{field: value})
            raises(ValueError, lambda other=other: other.detect_wmbasin_features(features, path, clean, 4),
                   f"{base}: {field}={value}", contains=(field,))
        unrelated = detector(**base, depth=5, alpha=0.4)  # SynthID's and DiPmark's settings: not these schemes'
        assert "unchecked" not in unrelated.detect_wmbasin_features(features, path, clean, 4), base
    teacher = detector()
    bank_prompts = teacher.wmbasin_prompts(probe, questions(9, 3))
    path = teacher.build_wmbasin_bank(probe, {k: answers(rng, 3) for k in (1000, 1001, TRUE_KEY)}, bank_prompts,
                                      out=os.path.join(tmpdir(), "bank.pt"))
    clean, _ = clean_features(rng, bank_prompts)
    older = os.path.join(tmpdir(), "older.pt")  # a bank that records only the type, the n-gram, the method and the PRF
    saved = torch.load(path, map_location="cpu", weights_only=False)
    torch.save({**saved, "watermark": {k: saved["watermark"][k] for k in ("watermark_type", "ngram", "method", "prf")}},
               older)
    raises(ValueError, lambda: teacher.detect_wmbasin_features(features, older, clean, 4), "an older bank",
           contains=("watermark.rho",))
    result = teacher.detect_wmbasin_features(features, older, clean, 4, allow_unchecked=True)
    assert {"watermark.rho", "watermark.secret_key_b", "watermark.repeated_windows"} <= set(result["unchecked"]), result


def test_render_and_frame_fix_the_template_date():
    template = ("{%- if not date_string is defined %}{%- set date_string = strftime_now('%d %b %Y') %}{%- endif %}"
                "<system> {{ date_string }}{% for m in messages %} <{{ m['role'] }}> {{ m['content'] }}{% endfor %}"
                "{% if add_generation_prompt %} <assistant>{% endif %}")
    tok = hf_tokenizer(os.path.join(tmpdir(), "dated"), template)
    messages = [{"role": "user", "content": "5 6\n"}]
    assert time.strftime("%d %b %Y") in tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    rendered = wmbasin.render(tok, ["5 6"])
    assert rendered == ["<system> 26 Jul 2024 <user> 5 6\n <assistant>"], rendered
    assert wmbasin.frame(tok) == ("<system> 26 Jul 2024 <user> ", "\n <assistant>"), wmbasin.frame(tok)
    rendered = wmbasin.render(tok, ["5 6"], "be brief")
    assert rendered == ["<system> 26 Jul 2024 <system> be brief <user> 5 6\n <assistant>"], rendered
    assert wmbasin.frame(tok, "be brief") == ("<system> 26 Jul 2024 <system> be brief <user> ", "\n <assistant>")


def test_end_of_turn():
    texts = ["1 2 3 7 4 5", "1 9 2 3", "4 5 6", "8 1 2", "7 1 2", "1 8 9 2", ""]  # eos 7, special 8
    eos = CleanTokenizer(eos_token_id=7, special_ids=[8])
    assert list(wmbasin.end_of_turn(eos, texts, [9])) == ["1 2 3", "1", "4 5 6", "1 2", "", "1", ""]
    assert list(wmbasin.end_of_turn(eos, texts)) == ["1 2 3", "1 9 2 3", "4 5 6", "1 2", "", "1 9 2", ""]
    assert list(wmbasin.end_of_turn(eos, texts, (9, 6))) == ["1 2 3", "1", "4 5", "1 2", "", "1", ""]
    none = CleanTokenizer(eos_token_id=None, special_ids=[8])
    assert list(wmbasin.end_of_turn(none, texts, [9])) == ["1 2 3 7 4 5", "1", "4 5 6", "1 2", "7 1 2", "1", ""]
    assert list(wmbasin.end_of_turn(none, texts)) == ["1 2 3 7 4 5", "1 9 2 3", "4 5 6", "1 2", "7 1 2", "1 9 2", ""]


def _main():
    if peft is None:
        print("Skipping WM-Basin tests: peft is not installed (pip install textseal[wmbasin])")
        return 0
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    print("Running WM-Basin distillation detection tests...")
    for t in tests:
        try:
            t()
            print(f"  ✓ {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  ✗ {t.__name__}: {type(e).__name__}: {e}")
    print()
    if failed:
        print(f"✗ {failed}/{len(tests)} WM-Basin tests failed")
        return 1
    print(f"✓ All {len(tests)} WM-Basin tests passed!")
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(_main())
