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

## Kaggle

The [Train QorGPT workflow](.github/workflows/train.yml) supports Kaggle T4 ×2 (default) and experimental TPU v5e-8 training. GitHub Actions monitors the job and can resume it across sessions.

1. In your fork, add a GitHub Actions secret named `KAGGLE_JSON`. Use the contents of your Kaggle API credentials file with the `username` and `key` fields.
2. Open **Actions → Train QorGPT → Run workflow**. Choose `Luna`, set a version and keep `command=start` and `mode=smoke`.
3. Check the logs and download the resulting artifact. When you are ready for a full run, choose `mode=full` and review the release type.

**Moving a run from GPU to TPU**

Wait for the previous Kaggle Output to finish saving and for the old workflow to stop. Keep the same model, version and mode. Select `command=start`, `accelerator=tpu`, `previous=gpu` and set `session` to the **next** session number. Leave `token` empty. For example, session 3 reads GPU output `-b` and writes `-tpu-a`. Later sessions follow the selected accelerator automatically. See [checkpoint recovery](docs/training.md#переход-с-gpu-на-tpu).

**Hugging Face authentication**

Add a read-only `HF_TOKEN` under **Settings → Secrets and variables → Actions**. The next `start` or `benchmark` run automatically requests that token for its private Kaggle kernel. This also applies to GPU and TPU continuations. Leave the workflow's `token` input empty. It identifies the run and is visible in the notebook.

The kernel generates an in-memory key pair. Actions reads the public key from that specific kernel version's live log and uses PyNaCl to encrypt the token. A temporary private Kaggle dataset named `qorgpt-handoff-…` carries only the encrypted file. Actions requests deletion after receipt or timeout. If the workflow is cancelled or cleanup fails, the encrypted dataset may remain in your account.

This requires live Kaggle logs and permission to create, attach and delete private datasets. If the transfer is unavailable, the kernel checks **Kaggle Secrets** for `HF_TOKEN` and falls back to public downloads if necessary. Look for `HF Hub: авторизация подтверждена.` in the Kaggle log. The Actions receipt alone only confirms delivery.

> [!IMPORTANT]
> A successful full training run publishes a GitHub release. The default is a prerelease.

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
