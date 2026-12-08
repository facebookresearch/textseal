# Distillation Detection

Was a suspect model distilled from watermarked text? Models trained on watermarked text inherit the watermark
([radioactivity](https://arxiv.org/abs/2402.14904)). `DistillationDetector` reads the suspect's answers (black box)
and runs one test over all of them, with the statistic of `wm_config.watermark_type`. For TextSeal2 and TextSeal it is
a centred token-level test, which also reads a reference model that shares the teacher's tokenizer.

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
