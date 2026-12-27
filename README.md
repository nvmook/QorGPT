<div align="center">
  <img src="assets/qorgpt.webp" width="128" height="128" alt="QorGPT">
  <h1>QorGPT</h1>
  <p>Train a language model from scratch in PyTorch, from the first tokenizer to a chat checkpoint.</p>
  <p>
    <a href="https://github.com/nvmook/QorGPT/releases">Model releases</a> ·
    <a href="docs/architecture.md">Architecture</a> ·
    <a href="docs/datasets.md">Datasets</a> ·
    <a href="docs/training.md">Training guide</a> ·
    <a href="LICENSE">MITNC-1.0</a>
  </p>
</div>

## Choose a starting point

| Goal | Start here |
| --- | --- |
| Try a trained model | [Chat locally](#chat-locally) with matching weights and tokenizer files. |
| Check the training code | [Run a smoke test](#run-a-smoke-test) with a two-layer model in a separate directory. |
| Train on a Kaggle GPU | [Use GitHub Actions](#train-on-kaggle) to start and monitor a run. |

## Install

Use Python 3.10 or newer. The commands below use Bash on Linux or macOS.

```bash
git clone https://github.com/nvmook/QorGPT.git
cd QorGPT
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
python -m pytest
```

On Windows, replace the activation line with `.\.venv\Scripts\Activate.ps1` in PowerShell.

## Chat locally

Get a PyTorch checkpoint and its matching `tokenizer.model` from the same [release](https://github.com/nvmook/QorGPT/releases). Check the files against the release manifest. Replace the example paths with your downloads.

```bash
python scripts/chat.py --model ./model.pt --tokenizer ./tokenizer.model
```

Type a message at the `>` prompt. Press **Ctrl+C** to exit. The [chat script](scripts/chat.py) uses CUDA when available and falls back to CPU. See the [inference guide](docs/inference.md) for generation from Python.

## Run a smoke test

This short run trains a SentencePiece tokenizer, prepares the data, pretrains a small model and fine-tunes it on conversations. The first run may download datasets. Use a separate directory so the full run cannot accidentally reuse the small tokenizer.

```bash
(
  set -e
  export QORGPT_SMOKE=1
  export QORGPT_WORK="$PWD/work/smoke"
  python scripts/train_tokenizer.py
  python scripts/prepare_data.py
  python scripts/pretrain.py
  python scripts/sft.py
)
```

The parentheses keep both settings local to this run. Check `work/smoke/checkpoints/` for the resulting checkpoints. Use this run to check that all four stages finish. Judge response quality on a fully trained model.

## Inside Luna

QorGPT is the training framework. **Luna 0.1.0** is the included model configuration. It uses grouped-query attention, rotary position embeddings, RMSNorm and SwiGLU. The input embeddings and output head share weights.

| Setting | [Smoke test](configs/smoke.yaml) | [Luna 0.1.0](configs/luna_0.1.0.yaml) |
| --- | ---: | ---: |
| Transformer layers | 2 | 14 |
| Hidden dimension | 128 | 768 |
| Query / KV heads | 4 / 2 | 12 / 4 |
| Vocabulary | 2,048 | 16,384 |
| Context length | 256 | 1,024 |
| Pretraining token budget | 400,000 | 2,000,000,000 |

The full [architecture](docs/architecture.md) has **100,685,568 parameters**. The **2 billion tokens** are a training target. See the [pretraining configuration](configs/pretraining.yaml) for the sampling weights and optimizer settings.

<details>
<summary>How the 2 billion tokens are allocated</summary>

| Source group | Target share | Tokens |
| --- | ---: | ---: |
| Russian web and Wikipedia | 27.5% | 550M |
| English web | 25% | 500M |
| Python code | 12.5% | 250M |
| Web mathematics | 12.5% | 250M |
| Educational material | 10% | 200M |
| Dialogue and instructions | 7.5% | 150M |
| Math word problems | 5% | 100M |

Shares count tokens, so longer documents contribute more than shorter ones. Actual coverage depends on the available data after filtering.

</details>

## Train on Kaggle

1. In a repository you control, add a GitHub Actions secret named `KAGGLE_JSON` containing your Kaggle API credentials in JSON format with `username` and `key` fields.
2. Open **Actions → Train QorGPT → Run workflow**. Choose `Luna`, set the version, and leave `command` on `start` and `mode` on `smoke`.
3. Inspect the Actions logs and the Kaggle run. The workflow can start follow-up runs to monitor progress or continue training.
4. For a full run, select `full` and check the version and release type first. **A successful full run publishes a GitHub release.** The default is a prerelease.

The [workflow](.github/workflows/train.yml) sets the model name and version. The [configuration loader](qorgpt/utils.py) reads the Luna architecture for every name. To change the architecture, edit the model configuration.

## Checkpoints and export

Training saves the latest state in `last.pt` and keeps the best validation checkpoint in `best.pt`. Resume with the same tokenizer and configuration. See the [training guide](docs/training.md) for recovery across Kaggle sessions.

- [PyTorch and Safetensors export](scripts/export_pt.py) packages trained weights.
- [GGUF export](scripts/export_gguf.py) prepares a model for compatible llama.cpp builds.

## License

QorGPT uses the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE), which restricts who may use the project. Review the [dataset terms](docs/datasets.md) before redistributing data or trained weights.
