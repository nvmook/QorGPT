<h1 align="center">
  <img src="https://raw.githubusercontent.com/nvmook/QorGPT/524b10e023bcf8455ffa8479d86774eb234f746b/assets/qorgpt-banner.webp" width="100%" alt="QorGPT — Train language models from scratch">
</h1>

<p align="center">
  <a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-99C9EF?style=flat&amp;logo=python&amp;logoColor=white&amp;labelColor=25283B"></a>
  <a href="requirements.txt"><img alt="PyTorch 2.3+" src="https://img.shields.io/badge/PyTorch-2.3%2B-FAAD92?style=flat&amp;logo=pytorch&amp;logoColor=white&amp;labelColor=25283B"></a>
  <a href=".github/workflows/train.yml"><img alt="Kaggle GPU" src="https://img.shields.io/badge/Kaggle-GPU-BBACF9?style=flat&amp;logo=kaggle&amp;logoColor=white&amp;labelColor=25283B"></a>
</p>

<p align="center">
  <strong><a href="#quickstart">Quickstart</a> · <a href="#luna">Luna</a> · <a href="#kaggle">Kaggle</a> · <a href="https://github.com/nvmook/QorGPT/releases">Releases</a> · <a href="docs/">Docs</a></strong>
</p>

**QorGPT** is a PyTorch toolkit for training small language models. Build a tokenizer from your corpus, pretrain a Transformer, fine-tune it on conversations and chat with the result locally.

The included **Luna** experiment mixes Russian and English text with Python and math. Start with a two-layer test run or use the full **100.7M-parameter** configuration on Kaggle.

## Quickstart

Use Python 3.10+ and Bash. Already have a checkpoint? Install the dependencies, then jump to [local chat](#local-chat).

```bash
git clone https://github.com/nvmook/QorGPT.git
cd QorGPT
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
```

### Train a tiny model

This [smoke test](configs/smoke.yaml) runs the full training sequence on a smaller budget. It downloads data on first use and keeps the tokenizer, checkpoints and exports under `work/smoke/`.

```bash
(
  set -e
  export QORGPT_SMOKE=1
  export QORGPT_WORK="$PWD/work/smoke"

  python scripts/train_tokenizer.py
  python scripts/prepare_data.py
  python scripts/pretrain.py
  python scripts/sft.py
  python scripts/export_pt.py
)
```

The parentheses keep the smoke settings inside this run. Use the result to check that training and export work. Expect rough answers from a model this small.

### Local chat

With the default model name and version, run this from the repository root.

```bash
python scripts/chat.py \
  --model work/smoke/dist/luna-0.1.0.pt \
  --tokenizer work/smoke/dist/tokenizer.model
```

Type a message at the `>` prompt. Press **Ctrl+C** to exit. The [chat client](scripts/chat.py) uses CUDA when available and falls back to CPU.

<details>
<summary><strong>Use a release checkpoint instead</strong></summary>

Download a matching `.pt` file and `tokenizer.model` from the same [release](https://github.com/nvmook/QorGPT/releases). Check the files against its manifest, then substitute their paths below.

```bash
python scripts/chat.py --model ./model.pt --tokenizer ./tokenizer.model
```

For generation in Python, see the [inference guide](docs/inference.md).

</details>

## Luna

[Luna 0.1.0](configs/luna_0.1.0.yaml) uses grouped-query attention, rotary position embeddings, RMSNorm and SwiGLU. The input embeddings and output head share weights. See the [parameter breakdown](docs/architecture.md).

| Setting | Smoke | Luna 0.1.0 |
| :--- | ---: | ---: |
| Transformer layers | 2 | 14 |
| Hidden dimension | 128 | 768 |
| Query / KV heads | 4 / 2 | 12 / 4 |
| Vocabulary | 2,048 | 16,384 |
| Context length | 256 | 1,024 |
| Pretraining budget | 400K tokens | 2B tokens |

### Where the 2B tokens come from

The [pretraining recipe](configs/pretraining.yaml) sets a target share for each source **by token count**. Russian web text and Wikipedia together account for 550M tokens, just over a quarter of the budget.

![Target mix in millions of tokens — Russian web and Wikipedia 550, English web 500, Python 250, web math 250, education 200, dialogue 150 and math problems 100.](assets/luna-mix.svg)

<details>
<summary><strong>Add your own fine-tuning examples</strong></summary>

Before training, create `data/mini/examples.jsonl` with one conversation per line. For example, this pair teaches a short explanation in Russian.

```json
{"messages":[{"role":"user","content":"Что делает len('Луна')?"},{"role":"assistant","content":"Функция len считает символы. В слове «Луна» четыре буквы, поэтому результат равен 4."}]}
```

The [SFT configuration](configs/sft.yaml) uses each accepted local example once per epoch by default. It also includes reviewed Russian conversations from OpenAssistant. See the [training guide](docs/training.md) for reusing a pretrained checkpoint and testing multi-turn replies.

</details>

## Kaggle / Google Colab

The [Train QorGPT workflow](.github/workflows/train.yml) can launch Kaggle GPU/TPU jobs or Google Colab GPU T4 / TPU v5e-1 jobs (`accelerator=gpu` or `tpu`; `tpu_model` is ignored for T4). The TPU selector is constrained by provider: **Kaggle uses v5e-8**, **Colab uses v5e-1**. The previous-run provider is selected separately so a checkpoint can move between platforms.

1. Add `KAGGLE_JSON` in **Settings → Secrets and variables → Actions** for Kaggle runs and Kaggle ↔ Colab transfers.
2. For Colab, add `COLAB_ADC_JSON` (Google Application Default Credentials) and `RESUME_ENCRYPTION_KEY` (one permanent random key, at least 16 characters). Generate the encryption key once with `python -c "import secrets; print(secrets.token_urlsafe(32))"`; save it only as a GitHub Secret and do not rotate it while old Colab artifacts are still needed.
3. Open **Actions → Train QorGPT → Run workflow**. Choose the current `platform`, `accelerator`, `tpu_model`, `previous_platform`, previous Kaggle `previous` accelerator, and the next `session` number.

**Example: continue after Kaggle GPU session 2 on Colab TPU session 3**

| Workflow input | Value |
| --- | --- |
| `platform` | `colab` |
| `accelerator` | `tpu` |
| `tpu_model` | `v5e-1` |
| `previous_platform` | `kaggle` |
| `previous` | `gpu` |
| `session` | `3` |
| `previous_run_id` | leave empty |
| `command` | `start` |
| `mode` | same as the previous run (`full` for full training) |

Keep the same model, version and `mode` as the source run: the Kaggle kernel name is derived from those values. For a previous Colab run, choose `previous_platform=colab` and paste that run's GitHub Actions Run ID into `previous_run_id`. Colab checkpoints are AES-GCM encrypted before they are stored as GitHub Actions artifacts. Colab-to-Kaggle handoffs use a private-by-default Kaggle Dataset; Kaggle-to-Colab handoffs fetch the prior Kaggle kernel Output through `KAGGLE_JSON`.

**Google Colab authentication**

Create Application Default Credentials with the Colab scope and store the contents of `~/.config/gcloud/application_default_credentials.json` in `COLAB_ADC_JSON`:

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
```

Colab TPU allocation still depends on the account's available access/quota. A workflow selection requests v5e-1 but cannot guarantee that Google will allocate it. The Colab TorchTPU backend is covered by local unit tests only; validate the first run with a small `mode=smoke` job before starting a full training chain. The checkpoint archive is returned when the remote session exits normally; an unexpected runtime loss before download can discard that session's newest local checkpoint.

**Hugging Face authentication**

Add a read-only `HF_TOKEN` under **Settings → Secrets and variables → Actions** if a dataset source requires it. Leave the workflow's `token` input empty; it identifies the run and is visible in the notebook.

> [!IMPORTANT]
> A successful full training run publishes a GitHub release. The default release type is a prerelease.

Changing the model name or version only changes the output label. To change the architecture, edit the [Luna configuration](configs/luna_0.1.0.yaml) used by the [configuration loader](qorgpt/utils.py).

## Experiment guide

| Task | Where to look |
| --- | --- |
| Change the data mix | [Dataset notes](docs/datasets.md) · [Pretraining](configs/pretraining.yaml) · [SFT](configs/sft.yaml) |
| Resume training | [Checkpoint guide](docs/training.md) · [Training loop](qorgpt/training.py) |
| Inspect generations and scores | [Evaluation](scripts/evaluate.py) · [Benchmarks](scripts/benchmark.py) |
| Export weights | [PyTorch & Safetensors](scripts/export_pt.py) · [GGUF](scripts/export_gguf.py) |

<details>
<summary><strong>Which checkpoint should I use?</strong></summary>

- `last.pt` stores the latest training state for resuming a run.
- `best.pt` keeps the checkpoint with the lowest validation loss.
- `checkpoints/sft/final.pt` contains the best fine-tuned weights for export.

Keep the tokenizer and configuration consistent when resuming.

</details>

## Contributing

Run `python -m pytest` before submitting a change. For a training problem, [open an issue](https://github.com/nvmook/QorGPT/issues) with your configuration, hardware, failing stage and relevant logs. Remove credentials from logs before posting.

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) restricts who may use this project. Check the [dataset terms](docs/datasets.md) before redistributing data or weights.
