<div align="center">

<img src="assets/logo.svg" width="112" height="112" alt="QorGPT Logo" />

# QorGPT

**Independent Open-Source Language Model Research — Built From Scratch**

Original Russian-focused language models trained from zero pretrained weights:<br/>
custom Transformer architecture, lossless BPE tokenizer, Pretrain + anti-overfit SFT, and local `.pt` / `.gguf` inference.

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-16A34A?style=flat-square" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/First_Model-1_Luna_1M-8B5CF6?style=flat-square" alt="1 Luna 1M Parameters" />
  <img src="https://img.shields.io/badge/Target-350M_Roadmap-6366F1?style=flat-square" alt="350M Roadmap" />
  <img src="https://img.shields.io/badge/Formats-.PT_%7C_.GGUF-EE4C2C?style=flat-square" alt="PT and GGUF" />
</p>

</div>

---

## About

**QorGPT** is an independent open-source project building original Russian language models from scratch — no pretrained teacher weights, no hidden fine-tunes of third-party checkpoints.

The first milestone is **1 Luna** — a tiny experimental model with **exactly 1,001,152 parameters**, designed to hold a minimal coherent Russian conversation while staying resistant to overfitting and template-memorized answers.

| Model | Codename | Parameters | Layers × Dim | Attention | Vocabulary | Context | Status |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| `1-luna` | **1 Luna** | **1,001,152** | 5 × 128 | GQA 4 / 2, QK-Norm, RoPE | 2,048 QorBPE | 384 | **Implemented, training via Kaggle GPU** |
| `2-eclipse` | 2 Eclipse | ~15M | 8 × 384 | GQA 8 / 4 | 8,192 QorBPE | 512 | Planned preset |
| `qorgpt-350m` | QorGPT-350M | 349.5M | 25 × 1,024 | GQA 16 / 4 | 16,384 QorBPE | 1,024 | Long-term target |

### Why 1 Luna can speak at 1M parameters

- **Deep-and-narrow budget**: 74% of parameters are in layers (5 × 128 dim, SwiGLU 256), not an oversized embedding table; weights are tied between `tok` and `head`.
- **Compact lossless tokenizer**: 2,048-token QorBPE trained on Russian prose, Wikipedia intros, and dialogues keeps the softmax easy for a micro-model while preserving punctuation, newlines, and code.
- **Large clean Pretrain stream**: 200M unique readable Russian tokens (FineWeb-2 RU + Wikipedia RU lead paragraphs + live dialogue flow) with Bloom deduplication — ~200 tokens per parameter, so simple memorization cannot explain validation loss.
- **Anti-template SFT**: up to 55k short conversations with deduplication by both question prefix and answer prefix, long "wall of text" answers filtered out for the 1M budget, masked prompt loss (only answers contribute), 8% dropout, 0.05 label smoothing, 20% Pretrain Replay, live sample logging, and early stopping on held-out `val_loss`.
- **Min-p decoding**: `temp=0.65`, `min_p=0.08`, `top_k=40`, `top_p=0.90`, frequency/presence penalties and blocked `<unused_*>` / service tokens — reduces tail syllable salad without collapsing into greedy repetition.

---

## Architecture

| Specification | 1 Luna |
| --- | --- |
| Architecture | Decoder-only Transformer |
| Parameters | **1,001,152** |
| Layers | 5 |
| Hidden dimension | 128 |
| Attention | 4 query heads / 2 KV heads (GQA), QK-Norm, RoPE |
| FFN | SwiGLU, hidden 256 |
| Context length | 384 tokens |
| Vocabulary | 2,048 (custom QorBPE v2) |
| Weight tying | Yes (`tok.weight == head.weight`) |
| Norm | RMSNorm |

All models live in `qorgpt/model.py` (`MODEL_PRESETS`). Export targets GGUF (`qwen3` architecture keys) for `llama.cpp`, Ollama, LM Studio, and PocketPal AI.

---

## Training Pipeline (Kaggle GPU + GitHub Actions)

The full pipeline runs in one Kaggle GPU kernel (2× Tesla T4), orchestrated by GitHub Actions:

1. **Data build** (`qorgpt/data.py`) — streams Russian datasets with `HF_TOKEN`, trains QorBPE (2,048), writes `tokens.bin` (`uint16`) and `sft.jsonl`.
2. **Pretrain** (`qorgpt/train.py --stage pretrain`) — autoregressive LM on 200M tokens (16k steps ≈ 786M seen tokens), AdamW with weight decay 0.08, warmup + cosine LR, best `val_loss` checkpoint.
3. **SFT** (`qorgpt/train.py --stage sft`) — assistant-only loss, dropout 0.08, label smoothing 0.05, 20% Pretrain Replay, early stopping, live samples.
4. **Eval** (`qorgpt/eval_chat.py`) — non-empty rate, unique openings, Distinct-2/3, Cyrillic purity.
5. **Export** (`qorgpt/export_gguf.py`) — `model.pt`, `bpe.json`, `qorgpt-1-luna-q8_0.gguf`, `qorgpt-1-luna-f16.gguf`, `Modelfile`.

### Run workflow

Add repository secrets in **Settings → Secrets and variables → Actions**:

- `KAGGLE_JSON` — contents of `kaggle.json` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`, or `KAGGLE_API_TOKEN`),
- `HF_TOKEN` — Hugging Face token (faster authenticated dataset streaming, optional HF Hub dataset/model cache and uploads).

Then trigger:

```powershell
gh workflow run train_1luna.yml --repo nvmook/QorGPT `
  -f preset=1-luna `
  -f target_tokens=200000000 `
  -f sft_conversations=55000 `
  -f pretrain_steps=16000 `
  -f sft_steps=5000 `
  -f batch=32 `
  -f grad_accum=2
```

Watch progress:

```powershell
gh run list --repo nvmook/QorGPT --limit 5
gh run watch <RUN_ID> --repo nvmook/QorGPT
```

Optional inputs: `hf_dataset_repo` (cache corpus on HF Hub), `hf_model_repo` (upload release to HF Hub), `release_tag` (default `v0.1.<run_number>-1-luna`). The workflow publishes a GitHub Release with `model.pt`, `bpe.json`, GGUF files, `Modelfile`, `eval_chat.json`, and release notes.

---

## Local Usage

### Local dataset + CPU smoke run

```powershell
pip install -r requirements.txt
python build_data.py --preset 1-luna --out-dir data/1luna --target-tokens 200000000
python train.py --stage pretrain --preset 1-luna --tokens-bin data/1luna/tokens.bin --out checkpoints/pretrain --steps 16000
python train.py --stage sft --preset 1-luna --ckpt checkpoints/pretrain --out checkpoints/sft --sft-jsonl data/1luna/sft.jsonl --replay-bin data/1luna/tokens.bin --steps 5000
```

### Chat from PyTorch release

After downloading a release folder (containing `model.pt` and `bpe.json`):

```powershell
python chat.py --ckpt path/to/release
```

One-shot prompt:

```powershell
python chat.py --ckpt path/to/release --prompt "Привет! Как дела?"
```

Or via module:

```powershell
python -m qorgpt.infer --ckpt path/to/release --prompt "Кто ты?"
```

### GGUF in Ollama

```powershell
ollama create qorgpt-1luna -f Modelfile
ollama run qorgpt-1luna
```

---

## Repository Layout

| Path | Purpose |
| --- | --- |
| `qorgpt/model.py` | HighLLM-style decoder: RMSNorm, QK-Norm, RoPE, GQA, SwiGLU, KV-Cache, presets |
| `qorgpt/tokenizer.py` | Lossless QorBPE v2 (2,048 vocab for 1 Luna) |
| `qorgpt/data.py` | Readability filter, Bloom dedup, streaming HF datasets, anti-template SFT builder |
| `qorgpt/train.py` | Pretrain + anti-overfit SFT with DDP (`torchrun`) |
| `qorgpt/infer.py` | KV-Cache generation, min-p sampling, interactive chat |
| `qorgpt/eval_chat.py` | Conversation quality and anti-template metrics |
| `qorgpt/export_gguf.py` | `.pt` → GGUF (Q8_0 / F16) + Ollama Modelfile |
| `build_data.py` / `train.py` / `chat.py` | CLI entry points |
| `kaggle_pipeline.py` / `kaggle_runner.py` | Kaggle GPU pipeline and GitHub Actions orchestrator |
| `.github/workflows/train_1luna.yml` | One-click Kaggle GPU train + GitHub Release |
| `assets/logo.svg`, `README.md`, `LICENSE` | Branding and documentation |

---

## Roadmap

| Stage | Milestone | Status |
| :---: | --- | :---: |
| `01` | 1 Luna architecture (1,001,152 params) | ✅ Done |
| `02` | QorBPE 2,048 tokenizer + anti-template data pipeline | ✅ Done |
| `03` | Kaggle GPU pipeline + GitHub Actions workflow + GGUF export | ✅ Done |
| `04` | First 1 Luna training run & release | 🚀 Triggered |
| `05` | 2 Eclipse (~15M) and QorGPT-350M (349.5M) pretraining | Planned |

---

## License

**QorGPT** is released under the **MIT License**. See [LICENSE](LICENSE) for full text.

<div align="center">

**QorGPT** — *Built from scratch. Trained with purpose. Open by design.*

<sub>Independent Open-Source AI Research Project © 2026 nvmook</sub>

</div>
