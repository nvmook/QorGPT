"""Полный пайплайн QorGPT 1 Luna для Kaggle GPU: сборка данных -> Pretrain -> Anti-Overfit SFT -> Eval -> GGUF.

Запускается из kaggle_runner.py (GitHub Actions) или вручную в Kaggle-ноутбуке/кернеле.
Все промежуточные данные и чекпойнты пишутся в /tmp/qorgpt_work, а в /kaggle/working (--out-dir)
попадают только компактные релизные файлы: model.pt, bpe.json, *.gguf, Modelfile, отчёты.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent


def run_cmd(cmd: list[str], env: dict | None = None) -> None:
    print("$", " ".join(str(x) for x in cmd), flush=True)
    res = subprocess.run([str(x) for x in cmd], cwd=str(ROOT), env=env)
    if res.returncode != 0:
        raise SystemExit(f"Команда завершилась с кодом {res.returncode}: {cmd}")


def ensure_deps() -> None:
    missing: list[str] = []
    for mod, pkg in (
        ("datasets", "datasets>=2.19.0"),
        ("huggingface_hub", "huggingface_hub>=0.23.0"),
        ("gguf", "gguf>=0.10.0,<0.18.0"),
    ):
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(pkg)
    if missing:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing])


def build_launch_cmd(script_args: list[str], n_gpus: int) -> list[str]:
    if n_gpus >= 2:
        torchrun_bin = shutil.which("torchrun")
        if not torchrun_bin:
            torchrun_bin = str(Path(sys.executable).with_name("torchrun"))
        return [torchrun_bin, "--standalone", f"--nproc_per_node={n_gpus}", "train.py", *script_args]
    return [sys.executable, "-u", "train.py", *script_args]


def try_pull_hf_dataset(repo_id: str, data_dir: Path, token: str) -> bool:
    if not repo_id or not token:
        return False
    try:
        from huggingface_hub import snapshot_download

        print(f"[hf] пробую скачать готовый датасет {repo_id} ...", flush=True)
        snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(data_dir), token=token)
        ok = all((data_dir / name).is_file() for name in ("tokens.bin", "bpe.json", "sft.jsonl"))
        print(f"[hf] датасет {repo_id}: {'готов' if ok else 'неполный'}", flush=True)
        return ok
    except Exception as exc:
        print(f"[hf] не удалось скачать датасет {repo_id}: {type(exc).__name__}: {exc}", flush=True)
        return False


def try_push_hf_dataset(repo_id: str, data_dir: Path, token: str) -> None:
    if not repo_id or not token:
        return
    try:
        from huggingface_hub import HfApi

        print(f"[hf] загружаю датасет в {repo_id} ...", flush=True)
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(data_dir),
            repo_id=repo_id,
            repo_type="dataset",
            allow_patterns=["tokens.bin", "bpe.json", "sft.jsonl", "tokens_meta.json"],
            commit_message="QorGPT 1 Luna dataset",
        )
        print(f"[hf] датасет загружен: https://huggingface.co/datasets/{repo_id}", flush=True)
    except Exception as exc:
        print(f"[hf] не удалось загрузить датасет {repo_id}: {type(exc).__name__}: {exc}", flush=True)


def try_push_hf_model(repo_id: str, out_dir: Path, token: str) -> None:
    if not repo_id or not token:
        return
    try:
        from huggingface_hub import HfApi

        print(f"[hf] загружаю модель в {repo_id} ...", flush=True)
        api = HfApi(token=token)
        api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=[
                "model.pt", "bpe.json", "*.gguf", "Modelfile", "eval_chat.json",
                "train_meta.json", "release_notes.md", "pretrain_meta.json", "sft_meta.json",
            ],
            commit_message="QorGPT 1 Luna release",
        )
        print(f"[hf] модель загружена: https://huggingface.co/{repo_id}", flush=True)
    except Exception as exc:
        print(f"[hf] не удалось загрузить модель {repo_id}: {type(exc).__name__}: {exc}", flush=True)


def write_release_notes(out_dir: Path, meta: dict, eval_report: dict, samples: list[dict]) -> None:
    lines = [
        f"# QorGPT `{meta['preset']}` — {meta['codename']}",
        "",
        f"Первая микро-модель проекта QorGPT: **{meta['params']:,} параметров**, обучение с нуля на Kaggle GPU.",
        "",
        "## Параметры",
        "",
        "| Параметр | Значение |",
        "|---|---|",
        f"| Параметров | {meta['params']:,} |",
        f"| Архитектура | {meta['config']['n_layer']} слоёв × {meta['config']['dim']} dim, {meta['config']['n_head']} heads / {meta['config']['n_kv_head']} KV, SwiGLU {meta['config']['hidden_dim']} |",
        f"| Контекст | {meta['config']['seq_len']} токенов |",
        f"| Словарь | {meta['vocab'] if 'vocab' in meta else meta['config']['vocab']} (QorBPE v2) |",
        f"| Корпус Pretrain | {meta['total_tokens']:,} токенов ({meta['docs_encoded']:,} документов) |",
        f"| SFT | {meta['sft_conversations']:,} уникальных диалогов |",
        f"| Pretrain шагов | {meta['pretrain_steps']} |",
        f"| SFT шагов | {meta['sft_steps_run']} / {meta['sft_steps_planned']} (early stopping) |",
        f"| GPU | {meta.get('gpu_desc', 'Kaggle GPU')} |",
        "",
        "## Метрики",
        "",
        f"- Pretrain best val loss: `{meta.get('pretrain_best_val')}`",
        f"- SFT best val loss: `{meta.get('sft_best_val')}`",
        f"- eval non_empty: `{eval_report.get('non_empty_rate')}` · unique starts: `{eval_report.get('unique_openings_ratio')}`",
        f"- distinct-2: `{eval_report.get('distinct_2')}` · distinct-3: `{eval_report.get('distinct_3')}` · cyrillic purity: `{eval_report.get('cyrillic_purity')}`",
        "",
        "## Живые ответы",
        "",
    ]
    for s in samples:
        lines.append(f"- **Ты:** {s['question']}")
        lines.append(f"  **Luna:** {s['answer']}")
    lines += [
        "",
        "## Файлы",
        "",
        "- `model.pt` + `bpe.json` — PyTorch веса и словарь для `chat.py` / `qorgpt.infer`.",
        "- `qorgpt-1-luna-q8_0.gguf` — квантованная GGUF для llama.cpp / Ollama / LM Studio / PocketPal AI.",
        "- `Modelfile` — импорт в Ollama: `ollama create qorgpt-luna -f Modelfile`.",
        "",
        "## Быстрый старт",
        "",
        "```powershell",
        "python chat.py --ckpt path/to/release",
        "```",
        "",
        "```bash",
        "ollama create qorgpt-luna -f Modelfile && ollama run qorgpt-luna",
        "```",
        "",
    ]
    (out_dir / "release_notes.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="QorGPT 1 Luna Kaggle GPU pipeline")
    ap.add_argument("--preset", default="1-luna")
    ap.add_argument("--work-dir", default="/tmp/qorgpt_work")
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--target-tokens", type=int, default=200_000_000)
    ap.add_argument("--vocab", type=int, default=0)
    ap.add_argument("--sft-conversations", type=int, default=55_000)
    ap.add_argument("--pretrain-steps", type=int, default=16_000)
    ap.add_argument("--sft-steps", type=int, default=5_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-pre", type=float, default=0.0)
    ap.add_argument("--lr-sft", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--sft-dropout", type=float, default=0.08)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--replay-share", type=float, default=0.20)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--sft-eval-every", type=int, default=100)
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf-dataset-repo", default="")
    ap.add_argument("--hf-model-repo", default="")
    ap.add_argument("--skip-data", action="store_true", help="Использовать уже готовые data в work-dir")
    args = ap.parse_args()

    t0 = time.time()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ensure_deps()

    import torch

    sys.path.insert(0, str(ROOT))
    from qorgpt.data import build_pretrain_dataset
    from qorgpt.eval_chat import evaluate_conversational_model
    from qorgpt.export_gguf import export_to_gguf, write_modelfile
    from qorgpt.infer import load_checkpoint, reply_once
    from qorgpt.model import MODEL_PRESETS, QorGPT

    hf_token = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpus > 0:
        gpu_desc = f"{n_gpus}x {torch.cuda.get_device_name(0)}"
    else:
        gpu_desc = "CPU"
    print(f"=== QorGPT pipeline | preset={args.preset} | device={gpu_desc} ===", flush=True)

    work_dir = Path(args.work_dir)
    data_dir = work_dir / "data"
    pre_dir = work_dir / "pretrain"
    sft_dir = work_dir / "sft"
    out_dir = Path(args.out_dir)
    for d in (data_dir, pre_dir, sft_dir, out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Данные: готовый кэш с HF Hub -> иначе потоковая сборка
    vocab = args.vocab or int(MODEL_PRESETS[args.preset]["vocab"])
    have_data = args.skip_data or all((data_dir / n).is_file() for n in ("tokens.bin", "bpe.json", "sft.jsonl"))
    if not have_data:
        have_data = try_pull_hf_dataset(args.hf_dataset_repo, data_dir, hf_token)
    if not have_data:
        print("[data] собираю корпус с нуля (FineWeb-2 RU + Wikipedia RU + диалоги + SFT) ...", flush=True)
        meta = build_pretrain_dataset(
            out_dir=data_dir,
            target_tokens=args.target_tokens,
            vocab_size=vocab,
            sft_conversations=args.sft_conversations,
            seed=args.seed,
        )
        print(f"[data] готово: {meta}", flush=True)
        try_push_hf_dataset(args.hf_dataset_repo, data_dir, hf_token)
    else:
        print("[data] использую готовый корпус в", data_dir, flush=True)

    data_meta_path = data_dir / "tokens_meta.json"
    data_meta = json.loads(data_meta_path.read_text(encoding="utf-8")) if data_meta_path.is_file() else {}
    total_tokens = int(data_meta.get("total_tokens") or ((data_dir / "tokens.bin").stat().st_size // 2))
    sft_conversations = int(data_meta.get("sft_conversations") or sum(1 for _ in open(data_dir / "sft.jsonl", encoding="utf-8")))
    docs_encoded = int(data_meta.get("docs_encoded") or 0)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")

    # 2. Pretrain (1M params, anti-overfit, big readable unique corpus)
    pre_args = [
        "--stage", "pretrain",
        "--preset", args.preset,
        "--tokens-bin", str(data_dir / "tokens.bin"),
        "--out", str(pre_dir),
        "--steps", str(args.pretrain_steps),
        "--batch", str(args.batch),
        "--grad-accum", str(args.grad_accum),
        "--weight-decay", "0.08",
        "--dropout", str(args.dropout),
        "--eval-every", str(args.eval_every),
        "--seed", str(args.seed),
    ]
    if args.lr_pre > 0:
        pre_args += ["--lr", str(args.lr_pre)]
    run_cmd(build_launch_cmd(pre_args, n_gpus), env=env)

    # 3. Anti-Overfit SFT: маскирование промпта, dropout, label smoothing, 20% replay, early stop
    sft_args = [
        "--stage", "sft",
        "--ckpt", str(pre_dir),
        "--out", str(sft_dir),
        "--sft-jsonl", str(data_dir / "sft.jsonl"),
        "--replay-bin", str(data_dir / "tokens.bin"),
        "--steps", str(args.sft_steps),
        "--batch", str(args.batch),
        "--grad-accum", str(args.grad_accum),
        "--weight-decay", "0.08",
        "--sft-dropout", str(args.sft_dropout),
        "--label-smoothing", str(args.label_smoothing),
        "--replay-share", str(args.replay_share),
        "--patience", str(args.patience),
        "--eval-every", str(args.sft_eval_every),
        "--sample-every", str(args.sample_every),
        "--seed", str(args.seed),
    ]
    if args.lr_sft > 0:
        sft_args += ["--lr", str(args.lr_sft)]
    run_cmd(build_launch_cmd(sft_args, n_gpus), env=env)

    # 4. Оценка разговорного качества
    eval_path = out_dir / "eval_chat.json"
    eval_report = evaluate_conversational_model(sft_dir, out_json=eval_path)
    print("[eval]", {k: v for k, v in eval_report.items() if k != "dialogues"}, flush=True)

    tok, model, ck = load_checkpoint(sft_dir)
    sample_prompts = [
        "Привет! Как дела?",
        "Кто ты?",
        "Что ты умеешь?",
        "Расскажи короткую добрую историю про кота.",
        "Как расслабиться после долгого дня?",
    ]
    samples = [{"question": q, "answer": reply_once(tok, model, q, max_new=96, temp=0.65, min_p=0.08)} for q in sample_prompts]

    # 5. Релиз: лучший SFT-чекпойнт, bpe.json, GGUF Q8_0 + F16, Modelfile
    best_pt = sft_dir / "best_model.pt" if (sft_dir / "best_model.pt").is_file() else sft_dir / "model.pt"
    shutil.copy2(best_pt, out_dir / "model.pt")
    shutil.copy2(sft_dir / "bpe.json", out_dir / "bpe.json")
    q8_name = f"qorgpt-{args.preset}-q8_0.gguf"
    f16_name = f"qorgpt-{args.preset}-f16.gguf"
    model_name = f"QorGPT-{args.preset}"
    q8_path = export_to_gguf(sft_dir, out_dir / q8_name, outtype="q8_0", model_name=model_name)
    f16_path = export_to_gguf(sft_dir, out_dir / f16_name, outtype="f16", model_name=model_name)
    write_modelfile(q8_name, out_dir / "Modelfile")

    pre_meta = json.loads((pre_dir / "pretrain_meta.json").read_text(encoding="utf-8")) if (pre_dir / "pretrain_meta.json").is_file() else {}
    sft_meta = json.loads((sft_dir / "sft_meta.json").read_text(encoding="utf-8")) if (sft_dir / "sft_meta.json").is_file() else {}
    for name, src in (("pretrain_meta.json", pre_dir / "pretrain_meta.json"), ("sft_meta.json", sft_dir / "sft_meta.json")):
        if src.is_file():
            shutil.copy2(src, out_dir / name)

    config = model.get_config()
    train_meta = {
        "preset": args.preset,
        "codename": model.codename,
        "params": model.count_params(),
        "config": config,
        "vocab": len(tok.vocab),
        "gpu": gpu_desc,
        "total_tokens": total_tokens,
        "docs_encoded": docs_encoded,
        "sft_conversations": sft_conversations,
        "pretrain_steps": args.pretrain_steps,
        "sft_steps_planned": args.sft_steps,
        "sft_steps_run": sft_meta.get("sft_steps_run", args.sft_steps),
        "pretrain_best_val": pre_meta.get("best_val"),
        "sft_best_val": sft_meta.get("best_sft_val_loss"),
        "eval": {k: v for k, v in eval_report.items() if k != "dialogues"},
        "samples": samples,
        "elapsed_min": round((time.time() - t0) / 60, 1),
        "files": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(train_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    write_release_notes(out_dir, train_meta, eval_report, samples)

    try_push_hf_model(args.hf_model_repo, out_dir, hf_token)

    manifest = {
        "preset": args.preset,
        "elapsed_min": train_meta["elapsed_min"],
        "files": sorted(p.name for p in out_dir.iterdir() if p.is_file()),
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Готово за {train_meta['elapsed_min']} мин. Файлы в {out_dir}: ===", flush=True)
    for p in sorted(out_dir.iterdir()):
        if p.is_file():
            print(f"  - {p.name} ({p.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
