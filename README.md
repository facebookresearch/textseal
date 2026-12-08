# Text Seal

Meta Text Seal is a toolkit for LLM generation-time watermarking, post-hoc text watermarking through LLM rephrasing, contamination detection through watermark radioactivity, and detection of models distilled from a watermarked teacher.

[[`post-hoc paper`](https://arxiv.org/abs/2512.16904)]
[[`textseal paper`](https://arxiv.org/abs/2605.12456)]
[[`textseal2 paper`](https://arxiv.org/abs/2610.40613)]
[[`wm-basin paper`](https://arxiv.org/abs/2610.37266)]
[[`contamination paper`](https://ai.meta.com/research/publications/detecting-benchmark-detection-through-watermarking/)]
[[`radioactivity paper`](https://arxiv.org/abs/2402.14904)]
[[`meta seal`](https://facebookresearch.github.io/meta-seal)]
[[`colab`](https://colab.research.google.com/github/facebookresearch/textseal/blob/main/notebooks/textseal_colab.ipynb)]

## Features

- 🆕 **Distillation Detection**: Test whether a suspect model was distilled from your watermarked outputs, from its answers, with a token-level test or with WM-Basin ([paper](https://arxiv.org/abs/2610.37266)). See [docs/README_distillation.md](docs/README_distillation.md).
- 🆕 **TextSeal2**: Distortion-free two-key copula watermark that stays exact and detectable under speculative decoding, with the scripts reproducing its paper. See [docs/README_textseal2.md](docs/README_textseal2.md) and the [paper](https://arxiv.org/abs/2610.40613).
- 🆕 **WM-Basin**: Detection of models distilled from a watermarked teacher, from the gradients of the suspect's text in a clean probe model, with its end-to-end pipeline. See [docs/README_wmbasin.md](docs/README_wmbasin.md) and the [paper](https://arxiv.org/abs/2610.37266).
- **TextSeal**: Dual-key generation-time watermarking with speculative decoding and localized detection. See [docs/README_textseal.md](docs/README_textseal.md).
- 🔏 **Post-hoc Watermarking**: Rephrase text with an LLM while inserting a watermark using generation-time scheme (Green-list/Red-list, Gumbel-max, DipMark, SynthID, MorphMark, WaterMax, etc.).
- 🔑 **Public Detection**: One key for public detection, both keys for full detection that flags tampering. See [docs/README_attack.md](docs/README_attack.md).
- 🧪 **Contamination Detection**: Detect watermarked dataset membership inference through radioactivity.
- 🚀 **Training Infrastructure**: Distributed pretraining and SFT with contamination injection support for research purposes.



## TextSeal2 Quick Start

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from textseal.watermarking.config import WatermarkConfig
from textseal.watermarking.detector import build_detector
from textseal.watermarking.generator import build_generator

model_name = "meta-llama/Llama-3.2-3B-Instruct"
model = AutoModelForCausalLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Generate watermarked text (rho trades diversity for detection)
wm_config = WatermarkConfig(watermark_type="textseal2", secret_key=852774, ngram=3, rho=0.9, prf="hires")
generator = build_generator(model, tokenizer, wm_config)
texts = generator.generate([prompt], max_gen_len=200, temperature=1.0, top_p=0.95)

# Detect watermark (centred test with the model; without it, the Gamma test on each (window, token) once)
detector = build_detector(tokenizer, wm_config, model)
print(f"p-value: {detector.detect(texts[0])['p_value']:.2e}")
```

Earlier versions of this repository used `secret_key=42` by default: pass `secret_key=42` to detect text watermarked with that default.

See the [TextSeal2 README](docs/README_textseal2.md) for speculative decoding and the paper's experiments, and the [TextSeal README](docs/README_textseal.md) for TextSeal (localized detection, `python demo.py`).


## Distillation Detection Quick Start

Was a suspect model distilled from your watermarked outputs? Models trained on watermarked text inherit the watermark
([radioactivity](https://arxiv.org/abs/2402.14904)), so one test over all of the suspect's answers can detect it.

```python
from textseal.watermarking.detector import DistillationDetector

suspect_answers = [...]  # the suspect's answers to your prompts

# The teacher's watermark config, and a reference model with the teacher's tokenizer (here the teacher)
detector = DistillationDetector(tokenizer, wm_config, reference_model=model)
print(f"p-value: {detector.detect(suspect_answers)['p_value']:.2e}")
```

To audit a suspect model, ask it a set of prompts and test all of its answers at once:

```python
prompts = [...]  # replace with the set of prompts you want to test
report = detector.detect_model(suspect, suspect_tokenizer, prompts)
print(f"p-value: {report['p_value']:.2e}")
```

Built-in prompt sets: `load_prompt_set(domains=["math", "code", "freeform"])` in `textseal.watermarking.distillation_audit`.
Command line: `python -m textseal.watermarking.distillation_audit`. See [README_distillation.md](docs/README_distillation.md)
for other watermark types, the options and the audit.

**WM-Basin** ([paper](https://arxiv.org/abs/2610.37266)) is a second black-box test on the suspect's answers: a small
probe model turns them into a gradient vector, and the test ranks the true key among a bank of keys. See
[README_distillation.md](docs/README_distillation.md) for how to run it.


## Quick Start for Post-hoc Watermarking

### Installation

**Option 1: pip install (fastest)**
```bash
pip install textseal
```

**Option 2: Install from source**
```bash
git clone https://github.com/facebookresearch/textseal.git
cd textseal
pip install -e .
```

If your Hugging Face assets live in a non-default cache, set:

```bash
export HF_HOME=/path/to/cache
```

or pass `model_config=ModelConfig(cache_dir="/path/to/cache")` in Python / `--model.cache_dir /path/to/cache` in the CLI.

### Python API

Watermark text using the Python API:

```python
from textseal import PostHocWatermarker, WatermarkConfig, ModelConfig, ProcessingConfig

# Basic usage with defaults
watermarker = PostHocWatermarker()
result = watermarker.process_text("Your text here")
print(result["wm_text"])  # Watermarked text
print(result["wm_eval"]["p_value"])  # Detection p-value

# Custom configuration
watermarker = PostHocWatermarker(
    watermark_config=WatermarkConfig(watermark_type="gumbelmax"),
    model_config=ModelConfig(model_name="meta-llama/Llama-3.2-3B-Instruct"),
    processing_config=ProcessingConfig(temperature=0.8, top_p=0.95),
)
result = watermarker.process_text("Text to watermark")
```

> 💡 **Tip: Increasing watermark strength**.
> For Gumbel-max watermarking, increase `temperature` for stronger watermarks (e.g., `temperature=1.2` in ProcessingConfig).
> For Greenlist watermarking, increase `delta` (e.g., `delta=3.0` in WatermarkConfig).
> See [Watermark Configuration Guide](docs/README_posthoc.md#watermark-strength) for details.

See [docs/README_posthoc.md](docs/README_posthoc.md) for detailed documentation on the configurations and usage.

**Common Use Cases:**

- **Watermarking + Detection**: Use `process_text()` to watermark text and get detection metrics (p-value, score) in one call.
- **Watermarking Only**: Use `rephrase_with_watermark()` to get just the watermarked text without evaluation.
- **Detection Only**: Set `enable_detection_only=True` and use `evaluate_watermark()` to check existing text for watermarks without loading the LLM.

See [docs/README_posthoc_api.md](docs/README_posthoc_api.md) for complete API usage examples

### Command Line Interface

After installing textseal, you get the `textseal-watermark` CLI command:

```bash
# Get help
textseal-watermark --help

# Watermark a file
textseal-watermark --input_path document.txt --dump_dir output/

# Detection-only mode
textseal-watermark --input_path text_to_check.txt --evaluation.enable_detection_only true
```



## Using the Repository

### Installation

**Option 3: Development setup**
```bash
# Clone the repository
git clone https://github.com/facebookresearch/textseal.git
cd textseal

# Create environment and install dependencies
conda create -n text_seal python=3.11.13
conda activate text_seal
pip install -r requirements.txt
```

> 💡 For contamination detection experiments (training with contamination injection), you need additional setup. First follow the [Meta Lingua installation instructions](https://github.com/facebookresearch/lingua#installation), then install the requirements above. See [Environment Setup](docs/README_contamination.md#environment-setup) for details.


### Post-hoc Watermarking

Watermark existing text by rephrasing it with a paraphrasing LLM:

```bash
python -m textseal.watermarking.main \
  --input_path assets/sample_document.txt \
  --dump_dir output/ \
  --watermark.watermark_type textseal2 --watermark.ngram 3 --watermark.prf hires \
  --model.model_name meta-llama/Llama-3.2-3B-Instruct \
  --processing.temperature 1.0 \
  --processing.top_p 0.95
```

See the full [Post-hoc Watermarking README](docs/README_posthoc.md) for details on watermark methods, strength tuning, and evaluation.

### Generation-time Watermarking

Generate watermarked text directly from prompts:

```bash
python -m textseal.watermarking.main \
  --input_path prompts.jsonl --text_key question \
  --processing.generation_mode true \
  --processing.max_gen_len 512 \
  --model.model_name Qwen/Qwen3.5-2B \
  --watermark.watermark_type textseal2 --watermark.ngram 3 --watermark.prf hires
```

Supports reasoning mode for thinking models (e.g., Qwen3.5):
```bash
python -m textseal.watermarking.main \
  --input_path prompts.jsonl --text_key question \
  --processing.generation_mode true \
  --processing.reasoning.enabled true \
  --processing.reasoning.max_tokens 200 \
  --processing.max_gen_len 1024 \
  --model.model_name Qwen/Qwen3.5-2B \
  --watermark.watermark_type textseal2 --watermark.ngram 3 --watermark.prf hires
```

See the full [Generation-time Watermarking README](docs/README_generation.md) for reasoning options, configuration, and output format.

Results are saved in `output/` directory as a JSONL file containing original, watermarked text and statistics.

### Contamination Detection

Inject watermarked benchmarks during training and detect memorization through watermark radioactivity.

Download DCLM training data and benchmark datasets (ARC-Easy, ARC-Challenge, MMLU). See [Data Preparation](docs/README_contamination.md#data-preparation) in the contamination docs.

The contamination detection workflow consists of three steps, each with its own experiment configuration file:

```bash
# Step 1: Watermark benchmarks with different secret keys
python -m textseal.watermarking.main --config configs/watermark_benchmarks_mmlu.yaml

# Step 2: Train model with contaminated watermarked data
python -m textseal.utils.stool script=textseal.wmtraining.train \
  config=configs/train_with_contamination.yaml \
  nodes=4 ngpu=8 partition=learn qos=high time=4320

# Step 3: Detect contamination via watermark evaluation
python -m textseal.wmtraining.eval_wm --config configs/eval_contamination_mmlu.yaml
```

**Configuration files:**
- [configs/watermark_benchmarks_mmlu.yaml](configs/watermark_benchmarks_mmlu.yaml) - Watermark benchmark datasets
- [configs/train_with_contamination.yaml](configs/train_with_contamination.yaml) - Train with contamination injection
- [configs/eval_contamination_mmlu.yaml](configs/eval_contamination_mmlu.yaml) - Evaluate contamination detection

See [docs/README_contamination.md](docs/README_contamination.md) for detailed documentation.


## Documentation

- **[API Usage Guide](docs/README_posthoc_api.md)** - Common use cases (detection-only, watermarking-only, etc.)
- **[Post-hoc Watermarking](docs/README_posthoc.md)** - Rephrase text while adding a watermark
- **[Attack Simulation](docs/README_attack.md)** - Test watermark robustness against rephrasing attacks, and informed removal/forgery attacks with a public detector
- **[Contamination Detection](docs/README_contamination.md)** - Detect benchmark memorization via watermarks


## Repository Structure

```
textseal/
├── textseal/
│   ├── watermarking/     # Watermarking: post-hoc, generation-time, detection
│   ├── attacks/          # Removal/forgery attacks
│   ├── wmtraining/       # Training and evaluation
│   ├── analysis/         # Analysis tools
│   ├── wmbasin/          # WM-Basin: detection of distilled models (own requirements and CLIs)
│   └── common/           # Shared utilities (LLM, watermark, config)
├── docs/                 # Detailed documentation
├── configs/              # Example configurations for watermarking and training
├── assets/               # Sample texts
├── setup/                # Setup scripts and data processing
```

## Use Cases

### 1. Content Authentication
Watermark text to enable verification and provenance tracking.

### 2. Dataset Contamination Detection
Detect if evaluation benchmarks were included in training data by injecting watermarked versions and checking for "radioactivity."

### 3. Research on Watermarking
Experiment with different watermarking algorithms and detection methods on your own models and datasets.


## License

This project is licensed under the [Apache License 2.0](LICENSE).

See the [NOTICE](NOTICE) file for required attributions.

The contamination detection app builds on [Meta Lingua](https://github.com/facebookresearch/lingua) for training, which has a BSD 3-Clause License.
The models used for post-hoc watermarking are loaded from [Hugging Face](https://huggingface.co/) and are subject to their respective licenses.


## Papers

This codebase implements methods from:
- **[TextSeal2: Distortion-Free LLM Watermarking with Copula Mixing and Memoryless Races](https://arxiv.org/abs/2610.40613)**:
Distortion-free watermarking that stays exact under speculative decoding.
- **[Watermark Basins: Black-Box Detection of Distilled LLMs](https://arxiv.org/abs/2610.37266)**:
Detection of distillation from a watermarked teacher, through gradients of the suspect's text.
- **[TextSeal: A Localized LLM Watermark for Provenance & Distillation Protection](https://arxiv.org/abs/2605.12456)**:
- **[How Good is Post-Hoc Watermarking With Language Model Rephrasing?](https://arxiv.org/abs/2512.16904)**:
Post-hoc watermarking through rephrasing with a watermarked LLM.
- **[Detecting Benchmark Contamination Through Watermarking](https://ai.meta.com/research/publications/detecting-benchmark-detection-through-watermarking/)**:
Detecting training data contamination with watermarked benchmarks.
- **[Watermarking Makes Language Models Radioactive](https://arxiv.org/abs/2402.14904)**:
Detecting that a model was trained on watermarked text.


## Citation

If you use Text Seal in your research, please cite:

```bibtex
@article{sander2025detecting,
  title={Detecting benchmark contamination through watermarking},
  author={Sander, Tom and Fernandez, Pierre and Mahloujifar, Saeed and Durmus, Alain and Guo, Chuan},
  journal={arXiv preprint arXiv:2502.17259},
  year={2025}
}

@article{fernandez2025how,
  title={How Good is Post-Hoc Watermarking With Language Model Rephrasing?},
  author = {Fernandez, Pierre and Sander, Tom and Elsahar, Hady and Chang, Hongyan and Sou\v{c}ek, Tom\'{a}\v{s} and Lacatusu, Valeriu and Tran, Tuan and Rebuffi, Sylvestre-Alvise and Mourachko, Alexandre},
  year={2025}
}

@article{sander2026textseal,
  title={TextSeal: A Localized LLM Watermark for Provenance \& Distillation Protection},
  author={Sander, Tom and Chang, Hongyan and Sou\v{c}ek, Tom\'{a}\v{s} and Tran, Tuan and Lacatusu, Valeriu and Rebuffi, Sylvestre-Alvise and Mourachko, Alexandre and Parimi, Surya and Ropers, Christophe and Moritz, Rashel and Stark, Vanessa and Elsahar, Hady and Fernandez, Pierre},
  journal={arXiv preprint arXiv:2605.12456},
  year={2026}
}

@inproceedings{sander2024watermarking,
  title={Watermarking Makes Language Models Radioactive},
  author={Sander, Tom and Fernandez, Pierre and Durmus, Alain and Douze, Matthijs and Furon, Teddy},
  booktitle={Advances in Neural Information Processing Systems},
  year={2024}
}

@article{sander2026textseal2,
  title={TextSeal2: Distortion-Free LLM Watermarking with Copula Mixing and Memoryless Races},
  author={Sander, Tom and Fernandez, Pierre and Gat, Itai and Bao, Haiming and Shi, Jiaxin and Park, Jason and Lacatusu, Valeriu and Rebuffi, Sylvestre-Alvise and Chang, Hongyan and Elsahar, Hady and Sou\v{c}ek, Tom\'{a}\v{s} and Tran, Tuan and Parimi, Surya and Mourachko, Alexandre},
  journal={arXiv preprint arXiv:2610.40613},
  year={2026}
}

@article{chang2026watermark,
  title={Watermark Basins: Black-Box Detection of Distilled LLMs},
  author={Chang, Hongyan and Elsahar, Hady and Sander, Tom and Fernandez, Pierre and Mahloujifar, Saeed and Rebuffi, Sylvestre-Alvise and Sou\v{c}ek, Tom\'{a}\v{s} and Tran, Tuan and Lacatusu, Valeriu and Parimi, Surya and Moritz, Rashel and Stark, Vanessa and Mourachko, Alexandre},
  journal={arXiv preprint arXiv:2610.37266},
  year={2026}
}

```
