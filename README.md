<div align="center">

  <img src="assets/qor-gpt-logo.png" alt="QorGPT logo" width="180" />

  <h1>QorGPT</h1>
  <p><strong>An open-source framework for training your own language models.</strong></p>

  <p>
    <a href="https://github.com/nvmook/QorGPT"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="Repository"></a>
    <a href="https://github.com/nvmook/QorGPT/tree/main/docs"><img src="https://img.shields.io/badge/Docs-Documentation-2563EB?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Documentation"></a>
    <a href="https://github.com/nvmook/QorGPT/releases"><img src="https://img.shields.io/badge/Releases-Models-16A34A?style=for-the-badge&logo=github" alt="Releases"></a>
    <a href="https://github.com/nvmook/QorGPT/issues"><img src="https://img.shields.io/badge/Issues-Feedback-8957E5?style=for-the-badge&logo=github" alt="Issues"></a>
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/PyTorch-Training%20backend-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
    <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="MIT License">
  </p>

  <p><em>One codebase. Different model configurations. Your training pipeline.</em></p>

</div>

---

## ✨ About

**QorGPT** is an open-source project for building and training language models. It brings the core training workflow together in one repository: model implementation, tokenizer training, dataset preparation, pretraining, supervised fine-tuning, evaluation, checkpointing and model export.

QorGPT is not a wrapper around a hosted AI API. The goal is to train models with their own weights and experiment with different model configurations and training runs.

**Important:** QorGPT is the project/tooling — individual model names and versions are separate experiments produced with it. A model configuration in this repository is an example run, not the identity or limit of the whole project.

## 🚀 What’s inside

- **Model implementation** — Transformer model components in PyTorch.
- **Config-driven experiments** — model and training settings are stored separately from the training scripts.
- **Tokenizer training** — build a tokenizer for a training run.
- **Dataset pipeline** — prepare, filter and shard training data.
- **Pretraining** — train model weights on a text corpus.
- **SFT** — continue training on instruction/conversation datasets.
- **Checkpoints** — save and resume training.
- **Evaluation & benchmarks** — inspect training results and generation performance.
- **Export** — export model weights to `.pt` and GGUF formats.
- **Kaggle workflow** — run GPU training through Kaggle notebooks and GitHub automation.

## 🧩 Model experiments

QorGPT is designed as a place to develop **multiple models and versions**, rather than being permanently tied to one checkpoint.

Each experiment can have its own:
- model name and version;
- architecture configuration;
- tokenizer and vocabulary;
- pretraining dataset and token budget;
- SFT datasets and hyperparameters;
- checkpoints, evaluation results and exported files.

The repository currently includes a Luna configuration as one example experiment. It should not be confused with the QorGPT project itself.

## 🧠 Example architecture configuration

The checked-in `configs/luna_0.1.0.yaml` is one model configuration. Its current values include:

| Setting | Example value |
|---|---:|
| Embedding dimension | 768 |
| Transformer layers | 14 |
| Attention heads | 12 |
| KV heads | 4 |
| FFN dimension | 2048 |
| Vocabulary size | 16,384 |
| Maximum sequence length | 1,024 |
| Weight tying | Enabled |

These values describe that configuration only. Other experiments can use different settings where supported by the model implementation.

See [configs](configs/) and [Architecture docs](docs/architecture.md).

## ⚡ Quick start

```bash
git clone https://github.com/nvmook/QorGPT.git
cd QorGPT

python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows
# .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

Run the tests:

```bash
pytest
```

## 🧪 Smoke test

Use the smoke mode to check the pipeline with a reduced workload before starting a full training run:

```bash
QORGPT_SMOKE=1 python scripts/train_tokenizer.py
QORGPT_SMOKE=1 python scripts/prepare_data.py
QORGPT_SMOKE=1 python scripts/pretrain.py
QORGPT_SMOKE=1 python scripts/sft.py
```

## ☁️ Training on Kaggle

The repository includes a Kaggle notebook and automation for GPU training.

1. Open [`kaggle/luna_training.ipynb`](kaggle/luna_training.ipynb) in Kaggle.
2. Enable GPU and Internet access.
3. Configure the required Kaggle Secrets (`GITHUB_TOKEN` and `GITHUB_REPO`) as described in the notebook/docs.
4. Run a smoke test first.
5. Start the full training run only after the smoke test succeeds.

The current notebook is wired to the included Luna experiment. For other model experiments, use the appropriate model and training configuration supported by the code.

More details: [Training guide](docs/training.md).

## 💬 Inference & export

The repository contains scripts for chatting with a trained checkpoint and exporting weights:

```bash
python scripts/chat.py --model path/to/model.pt --tokenizer path/to/tokenizer.model
```

Export helpers:

```bash
python scripts/export_pt.py
python scripts/export_gguf.py
```

Check each script's options and [Inference documentation](docs/inference.md) before running. GGUF inference can be performed with compatible llama.cpp builds.

## 📁 Repository structure

```text
QorGPT/
├── .github/       # GitHub Actions workflows
├── assets/        # Project logo and images
├── configs/       # Model and training configurations
├── docs/          # Architecture, data, training and inference docs
├── kaggle/        # Kaggle notebooks and setup
├── qorgpt/        # Model, tokenizer, data and training code
├── scripts/       # Training, evaluation, chat and export scripts
└── tests/         # Automated tests
```

## 🗺️ Roadmap

- [x] Core model and training code
- [x] Tokenizer and dataset preparation pipeline
- [x] Pretraining and SFT stages
- [x] Checkpointing and export tooling
- [ ] Train and validate individual model experiments
- [ ] Publish model-specific releases and evaluation reports
- [ ] Expand supported configurations and training workflows

## ⚠️ Notes

QorGPT is an experimental project. A working training pipeline does not automatically mean that a model has completed training or reached a particular quality level. Model availability, benchmarks and capabilities should be documented separately for each release.

Dataset terms and model-weight redistribution rights may differ from the code license. Review [dataset and licensing notes](docs/datasets.md) before redistributing trained weights.

## 📄 License

The source code is licensed under the [MIT License](LICENSE). Dataset and model-weight licenses must be checked separately.

---

<div align="center">

  **QorGPT**

  *Build. Train. Experiment.*

  <a href="https://github.com/nvmook/QorGPT">Repository</a> ·
  <a href="https://github.com/nvmook/QorGPT/tree/main/docs">Documentation</a> ·
  <a href="https://github.com/nvmook/QorGPT/issues">Feedback</a>

</div>
