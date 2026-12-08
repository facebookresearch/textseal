# Distillation Detection

Was a suspect model distilled from watermarked text? Models trained on watermarked text inherit the watermark
([radioactivity](https://arxiv.org/abs/2402.14904)). `DistillationDetector(tokenizer, wm_config, reference_model)`,
built with the teacher's tokenizer and watermark, has two tests, each one test over many texts:

| Test | Reads | Needs |
|---|---|---|
| `detect`, `detect_model` | the suspect's answers | the reference model (TextSeal2, TextSeal) |
| `detect_wmbasin` | the suspect's answers, through a probe | a probe, a bank of keys, clean vectors |

Each returns a dict with `p_value`, `detected`, `n_texts` and `n_tokens`, and has a key-free features step
(`reference_features`, `wmbasin_features`) and a test on those features.

## Black-box test

`DistillationDetector` reads the suspect's answers (black box) and runs one test over all of them, with the statistic
of `wm_config.watermark_type`. For TextSeal2 and TextSeal it is a centred token-level test, which also reads a reference
model that shares the teacher's tokenizer.

```python
from textseal.watermarking.detector import DistillationDetector

detector = DistillationDetector(tokenizer, wm_config, reference_model=reference_model)
result = detector.detect(suspect_answers, prompts=prompts)  # prompts are optional
print(result["p_value"], result["n_texts"], result["n_tokens"])
```

**Statistic** (centred). Each scored position's cell (window, token) weighs `+1` and the cells of the reference
model's top-16 alternatives `-q_j`. A repeated cell is one draw under the keys: its weights are summed into one `a_c`,
and the null variance counts the repeats (no deduplication). `Z = Σ a_c G_c / √(Σ a_c²)` with the keyed Gaussian
`G_c = (w_A Φ⁻¹(u_A) + w_B Φ⁻¹(u_B)) / |w|`: key weights `(1, 1)` for TextSeal2 (`G*`),
`(mixing_alpha, 1 - mixing_alpha)` for TextSeal. Without watermark `Z` is N(0, 1), exactly with the 53-bit PRF (the
13-bit PRF's mid-bin normals have its table's variance).

Other watermark types use their standard detector (`build_detector`) over all answers, deduplicated across answers by
`scoring_method`, and need no reference model.

**Options.** With `repeated_windows="skip"` only a window's first use in each answer is read: use it for teachers that
key a window once per answer (`skip`, speculative decoding). With `prompts`, the reference reads each answer after its
prompt and windows copied from the prompt are dropped.

**Limits.** The p-value is exact over a random key. Under one fixed key, innocent models that share phrasing are
correlated: calibrate the deployed key on innocent models before relying on a threshold.

## Auditing a suspect model

`detector.detect_model(suspect, suspect_tokenizer, prompts, generation=GenerationArgs(...))` generates the suspect's
answers (`textseal.watermarking.distillation_audit.GenerationArgs`: seeded sampling, `max_gen_len`, `temperature`,
`top_p`, `system_prompt` (empty: no system turn), `enable_thinking`) and runs one `detect()` over all of them; the
reference reads each prompt first. With `prompts` as `{domain: list}` the report also tests each domain alone
(diagnostics; the joint p-value is the result).

`load_prompt_set(domains)` downloads the built-in prompt sets from the Hugging Face hub at pinned revisions and checks
them against the sha256 of `textseal/watermarking/distillation_prompt_sets.json` (needs `pyarrow`):

| Domain | Source | Prompts |
|---|---|---|
| `math` | MATH-500, test split, with the `\boxed{}` instruction of the TextSeal2 paper | 474 |
| `code` | MBPP (full), test split, as `textseal.analysis.textseal2.prepare_data` | 496 |
| `freeform` | ELI5 questions 200,000 to 202,999 of `prepare_data` (outside the TextSeal2 paper's rows) | 3,000 |
| `aime` (optional) | AIME 1983-2024, with the `\boxed{}` instruction | 184 |

Prompts that overlap known distillation training pools are left out (the manifest's `exclusion` and `excluded` rows).

```bash
python -m textseal.watermarking.distillation_audit --suspect.model_name <suspect> --reference_model <reference> \
    --watermark.secret_key <key> --domains math,code,freeform --key_id <label> --dump_dir output/audit
```

writes `audit.json` (results, answers and settings; the key is never written). The teacher's watermark defaults to the
quick start's TextSeal2 config; set the other `--watermark.*` fields to match yours.

**Choose the domains and the serving setup on purpose.** Answers outside the data the suspect may have been distilled
on carry no watermark signal and dilute the joint test, and the suspect should be served as it is deployed
(`system_prompt`, chat template). On 99 Qwen2.5-3B students distilled on math from a TextSeal2 teacher that keyed a
window's first use with G+ and its second with G− (about 500 answers each, detected with `repeated_windows="skip"`,
which reads first uses only), the share detected at p ≤ 1e-3 was 1.00 when served with their training system prompt
and 0.82 without it.

## WM-Basin

WM-Basin ([paper](https://arxiv.org/abs/2610.37266)) is a black-box test: it reads only the suspect's answers. A small
probe model turns a set of answers into one gradient vector, and the test compares the suspect's vector with the
teacher's vectors under the true key (`wm_config.secret_key`) and under `K - 1` decoy keys (the bank): `p` is the rank
of the true key over `K`. It needs `pip install textseal[wmbasin]`.

- **Questions**: user messages, in two separate sets. The teacher (under every key) and the clean models answer the
  **bank questions**; the suspect answers the **test questions** (bank questions are refused).
- **Prompt**: a question in the teacher's format, the exact text the probe reads before the answer
  (`detector.wmbasin_prompts(probe, questions)`).
- **Answer**: the text a model wrote, cut at its end of turn (`wmbasin.end_of_turn`).
- **Bank**: a file with one vector per key, from the teacher's answers to the bank questions.
- **Clean pool**: the vectors of clean models' answers to the bank questions; the test removes the directions they
  share.

```python
from textseal.watermarking.detector import DistillationDetector
from textseal.watermarking.wmbasin import WMBasinProbe

detector = DistillationDetector(tokenizer, wm_config)  # the teacher's tokenizer and watermark
probe = WMBasinProbe(probe_model, probe_adapter, system_prompt=teacher_system_prompt)
bank_prompts = detector.wmbasin_prompts(probe, bank_questions)

# Once: the bank. teacher_answers[k]: the teacher's answers to bank_prompts under key k (same settings for all keys)
keys = [wm_config.secret_key, *decoy_keys]
detector.build_wmbasin_bank(probe, {k: teacher_answers[k] for k in keys}, bank_prompts, out="bank.pt")
# Once: clean models' vectors, from their answers to bank_prompts (more than n_directions + 1 = 101)
clean_pool = [detector.wmbasin_features(probe, answers, bank_prompts) for answers in clean_answers]

# Each suspect: its answers to the test questions
test_prompts = detector.wmbasin_prompts(probe, test_questions)
result = detector.detect_wmbasin(probe, suspect_answers, test_prompts, "bank.pt", clean_pool)
print(result["p_value"], result["rank"], result["n_keys"])
```

The suspect answers the test questions, and `wmbasin.end_of_turn(tokenizer, answers)` cuts each answer at its end of
turn. For a model you run yourself, the paper lets it continue each test prompt as it is.

**You bring** the probe (a small model with the teacher's tokenizer and a LoRA fine-tuned on unwatermarked teacher
answers, for example Qwen2.5-3B with a rank-128 LoRA trained on 477 answers), the teacher's answers under every key,
the decoy keys and the clean models' answers. Training the probe and generating these answers are not part of the
detector.

- `p` is never below `1 / K`: `p ≤ 0.001` needs 1,000 keys. It is exact over a random key; for your deployed key,
  measure the false-positive rate on innocent models (in the paper, the worst key reached 23-26% at `p ≤ 0.05`).
- For TextSeal, each key's generator is `replace(wm_config, secret_key=k, secret_key_b=-1)`; decoys that share key A or
  key B with the true key are refused.
- The bank and every feature record the settings (watermark, probe, tokenizer, format, projection, token window); they
  are checked before any work. A clean pool given as an array or `.npy` files is accepted only with
  `allow_unchecked=True`.
