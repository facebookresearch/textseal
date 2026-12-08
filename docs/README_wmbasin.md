# WM-Basin

Paper: [arXiv:2610.37266](https://arxiv.org/abs/2610.37266).

WM-Basin tests whether a suspect model, queried only for text, was distilled from a teacher watermarked with TextSeal, and under which key. `textseal/wmbasin/` implements the method end to end: watermarked teacher, distilled students, detector and black-box baseline. From the rest of `textseal` it uses only TextSeal's PRF (`textseal.watermarking.core`), so the two cannot drift apart.

## Method

1. **Probe.** `θ_ref` is a LoRA fine-tuned on unwatermarked teacher traces. A set of texts maps to the mean gradient of `log p(text | θ_ref)` over the LoRA weights, projected to 8,192 dimensions.
2. **Bank.** The teacher answers held-out prompts under the deployed key `k*` and under `K − 1` decoy keys. Each key gives a vector `ξ_k`.
3. **Query.** The suspect answers a disjoint block of held-out prompts in the teacher's chat template and system prompt, which gives `ḡ`.
4. **De-hub.** The mean and the top `D` principal directions of clean models' vectors are removed from `ḡ` and from every `ξ_k`.
5. **Score.** `ψ_k = ⟨ḡ, ξ_k⟩ / ‖ξ_k‖`, and `p = rank(k*) / K`. Without distillation from `k*`, `k*` is exchangeable with the decoys, so `p` is exact; its floor is `1/K`.

The baseline scores the same suspect texts with the TextSeal detector, at the same text and token budget.

## Setup

```bash
cd textseal                                  # run every command from here
pip install -r wmbasin/requirements.txt      # vLLM and traker[fast] need CUDA
pip install --no-deps -e ..                  # textseal itself, for TextSeal's PRF
python -m pytest wmbasin/tests -q            # CPU only
```

Four clean models of the `default` pool (InternLM2.5 1.8B and 7B, DeepSeek-MoE-16B, Moonlight-16B) need code from their Hugging Face repositories. No other model runs remote code unless `WMBASIN_TRUST_REMOTE_CODE=1` is set, for example for a suspect that needs it.

## Run

```bash
export DD_OUT_ROOT=/path/to/storage
python -m wmbasin.run_experiment --preset smoke --dry-run   # plan and disk estimate
python -m wmbasin.run_experiment --preset smoke             # 1 GPU, 135M models: checks the phases, detects nothing
python -m wmbasin.run_experiment --n-students 20            # full scale (default preset)
N_STUDENTS=20 bash wmbasin/slurm_submit.sh default          # the same, as a Slurm job DAG
```

The `default` preset is a full-scale configuration of the method: a DeepSeek-R1-Distill-Qwen-14B teacher, TextSeal with a 3-token context, Qwen2.5-3B LoRA students distilled on OpenR1-Math, `K = 100` keys, and 56 clean models at 3 temperatures, with `D = 100`. It is not the configuration of the paper's main tables, which the research code produced with other settings. In particular, a rank p-value is at least `1/K`, so the paper's 0.1% level needs at least 1,000 keys. This package implements the method; it does not reproduce every table of the paper. Results go to `$DD_OUT_ROOT/default/results/`: `results_ng3_*.json` has the rank of `k*` and the p-value of each suspect, and the TPR of WM-Basin and of the baseline at fixed false-positive rates. `baseline_key*.json` has the baseline's p-value of each suspect. Presets are in `wmbasin/configs/experiments.py`, and `--help` lists the options. For Slurm, set `CONDA_ENV`, `ACCOUNT` and `HF_HOME` in the environment.

## Test a new suspect

`θ_ref`, the bank and the clean pool are built once. To test another model against a finished `default` run:

```bash
R=$DD_OUT_ROOT/default
python -m wmbasin.detector.run --suspect <model> --prompt-template deepseek-ai/DeepSeek-R1-Distill-Qwen-14B \
  --prompts $R/traces/prompts_test.jsonl --skip-prompts 5000 --key <k*> \
  --bank $R/bank/bank_ng3_N512x512m512_d8192s42_textseal_a0p1_g0p5_noprecond.pt \
  --clean-pool "$R/grads/clean/clean_*_R1900O5000N1900x512m512_d8192s42np.npy" \
  --base-model Qwen/Qwen2.5-3B --ref-lora $R/theta_ref --work-dir <dir>
```

`--skip-prompts 5000` puts the suspect's prompts after the bank's. `--suspect` sends each prompt in the teacher's format: its chat template and system prompt, ending with the `<think>` prefill. This is the exact string the students were distilled on, and every result in the paper uses it. `--suspect-text <jsonl>` instead scores answers generated elsewhere for the same 1,900 prompts, one `{"prompt": ..., "response": ...}` per line, and refuses prompts that are not in the teacher's format. A suspect served behind an API answers under its deployer's chat template and system prompt; this case is untested, and a format mismatch can remove the signal. `--baselines` also runs the black-box baseline.

## Code

| Path | Content |
|---|---|
| `run_experiment.py`, `slurm_submit.sh` | The pipeline in 11 phases, in one process or as a Slurm DAG |
| `configs/experiments.py` | Presets and settings |
| `attack/` | Watermarked teacher traces and student distillation |
| `detector/` | `θ_ref`, bank, suspect gradients, de-hub, rank test, baseline, single-suspect test (`run.py`) |
| `_prf.py`, `_gradient.py` | TextSeal PRF, projected gradients |
| `standalone/` | vLLM generation, datasets, trace filters, fine-tuning |
| `tests/` | CPU tests |

## Citation

```bibtex
@article{chang2026watermark,
  title={Watermark Basins: Black-Box Detection of Distilled LLMs},
  author={Chang, Hongyan and Elsahar, Hady and Sander, Tom and Fernandez, Pierre and Mahloujifar, Saeed and Rebuffi, Sylvestre-Alvise and Sou\v{c}ek, Tom\'{a}\v{s} and Tran, Tuan and Lacatusu, Valeriu and Parimi, Surya and Moritz, Rashel and Stark, Vanessa and Mourachko, Alexandre},
  journal={arXiv preprint arXiv:2610.37266},
  year={2026}
}
```
