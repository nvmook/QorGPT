"""Оркестратор запуска QorGPT 1 Luna на Kaggle GPU из GitHub Actions.

Пуш `kaggle_bootstrap.py` в Kaggle Kernel (2× Tesla T4, enable_internet=True), который клонирует
репозиторий и запускает kaggle_pipeline.py (данные -> pretrain -> SFT -> eval -> GGUF), затем
скачивает компактные релизные файлы в output/release для публикации GitHub Release.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import uuid


def prepare_kaggle_env() -> None:
    raw_json = (os.environ.get("KAGGLE_JSON") or "").strip()
    if raw_json:
        try:
            parsed = json.loads(raw_json)
            if parsed.get("username") and not os.environ.get("KAGGLE_USERNAME"):
                os.environ["KAGGLE_USERNAME"] = str(parsed["username"]).strip()
            if parsed.get("key") and not os.environ.get("KAGGLE_KEY"):
                os.environ["KAGGLE_KEY"] = str(parsed["key"]).strip()
            if parsed.get("token") and not os.environ.get("KAGGLE_API_TOKEN"):
                os.environ["KAGGLE_API_TOKEN"] = str(parsed["token"]).strip()
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Секрет KAGGLE_JSON содержит некорректный JSON: {exc}") from exc

    for var in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY"):
        if os.environ.get(var):
            os.environ[var] = os.environ[var].strip()

    has_token = bool(os.environ.get("KAGGLE_API_TOKEN"))
    has_legacy = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    kaggle_cfg = Path.home() / ".kaggle" / "kaggle.json"
    kaggle_tok = Path.home() / ".kaggle" / "access_token"
    if not (has_token or has_legacy or kaggle_cfg.is_file() or kaggle_tok.is_file()):
        raise SystemExit(
            "\n[ошибка] Не найдены учётные данные Kaggle. Добавь в Settings -> Secrets and variables -> Actions:\n"
            "  - KAGGLE_JSON (содержимое kaggle.json) или KAGGLE_USERNAME + KAGGLE_KEY,\n"
            "  - либо KAGGLE_API_TOKEN (новый токен из kaggle.com/settings -> API).\n"
        )


def build_remote_bootstrap(args, run_id: str) -> str:
    cmd_args = [
        "kaggle_pipeline.py",
        "--preset", args.preset,
        "--work-dir", args.work_dir,
        "--out-dir", "/kaggle/working",
        "--target-tokens", str(args.target_tokens),
        "--sft-conversations", str(args.sft_conversations),
        "--pretrain-steps", str(args.pretrain_steps),
        "--sft-steps", str(args.sft_steps),
        "--batch", str(args.batch),
        "--grad-accum", str(args.grad_accum),
        "--eval-every", str(args.eval_every),
        "--sft-eval-every", str(args.sft_eval_every),
        "--sample-every", str(args.sample_every),
        "--seed", str(args.seed),
    ]
    if args.hf_dataset_repo:
        cmd_args += ["--hf-dataset-repo", args.hf_dataset_repo]
    if args.hf_model_repo:
        cmd_args += ["--hf-model-repo", args.hf_model_repo]

    return f'''import os
import shutil
import subprocess
import sys
from pathlib import Path

RUN_ID = {run_id!r}
REPO = {args.repo!r}
REF = {args.ref!r}
CMD_ARGS = {cmd_args!r}
HF_TOKEN = {os.environ.get("HF_TOKEN", "")!r}


def main():
    print("=" * 68, flush=True)
    print(f"QorGPT 1 Luna Kaggle GPU Pipeline | run_id={{RUN_ID}}", flush=True)
    print("=" * 68, flush=True)

    repo_dir = Path("/tmp/qorgpt_repo")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    subprocess.run(
        ["git", "clone", "--depth", "20", f"https://github.com/{{REPO}}.git", str(repo_dir)],
        check=True,
    )
    if REF:
        subprocess.run(["git", "checkout", REF], cwd=str(repo_dir), check=False)

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if HF_TOKEN:
        env["HF_TOKEN"] = HF_TOKEN
        env["HUGGING_FACE_HUB_TOKEN"] = HF_TOKEN

    res = subprocess.run([sys.executable, "-u"] + CMD_ARGS, cwd=str(repo_dir), env=env)
    if res.returncode != 0:
        raise SystemExit(f"{{CMD_ARGS[0]}} failed with exit code {{res.returncode}}")

    work_out = Path("/kaggle/working")
    files = sorted(p.name for p in work_out.iterdir() if p.is_file())
    print("Готовые файлы в /kaggle/working:", files, flush=True)


if __name__ == "__main__":
    main()
'''


def normalize_status(status_obj) -> str:
    raw = str(status_obj or "").upper()
    if "." in raw:
        raw = raw.split(".")[-1]
    return raw


def format_kaggle_log(raw_text: str) -> str:
    stripped = raw_text.strip()
    if stripped.startswith("["):
        try:
            items = json.loads(stripped)
            if isinstance(items, list):
                return "".join(str(it.get("data", "")) for it in items if isinstance(it, dict))
        except Exception:
            pass
    return raw_text


def main() -> None:
    ap = argparse.ArgumentParser(description="Запуск QorGPT 1 Luna на Kaggle GPU через GitHub Actions.")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "nvmook/QorGPT"))
    ap.add_argument("--ref", default=os.environ.get("GITHUB_SHA", ""))
    ap.add_argument("--preset", default="1-luna")
    ap.add_argument("--work-dir", default="/tmp/qorgpt_work")
    ap.add_argument("--target-tokens", type=int, default=200_000_000)
    ap.add_argument("--sft-conversations", type=int, default=55_000)
    ap.add_argument("--pretrain-steps", type=int, default=16_000)
    ap.add_argument("--sft-steps", type=int, default=5_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--sft-eval-every", type=int, default=100)
    ap.add_argument("--sample-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf-dataset-repo", default="")
    ap.add_argument("--hf-model-repo", default="")
    ap.add_argument("--kernel-slug", default="qorgpt-train")
    ap.add_argument("--poll-seconds", type=int, default=30)
    ap.add_argument("--output-dir", default="output")
    args = ap.parse_args()

    prepare_kaggle_env()

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    username = api.get_config_value(api.CONFIG_NAME_USER) or os.environ.get("KAGGLE_USERNAME")
    if not username:
        raise SystemExit("Не удалось определить имя пользователя Kaggle (KAGGLE_USERNAME).")

    kernel_id = f"{username}/{args.kernel_slug}"
    run_id = uuid.uuid4().hex[:12]
    stage_dir = Path(tempfile.mkdtemp(prefix="qorgpt_kaggle_"))
    try:
        code = build_remote_bootstrap(args, run_id)
        (stage_dir / "kaggle_bootstrap.py").write_text(code, encoding="utf-8")

        metadata = {
            "id": kernel_id,
            "title": args.kernel_slug,
            "code_file": "kaggle_bootstrap.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
            "machine_shape": "NvidiaTeslaT4",
        }
        (stage_dir / "kernel-metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        print(
            f"Отправляю GPU-задачу на Kaggle: {kernel_id} "
            f"(preset={args.preset}, pretrain={args.pretrain_steps}, sft={args.sft_steps}, tokens={args.target_tokens})...",
            flush=True,
        )
        push_resp = api.kernels_push(str(stage_dir))
        err = getattr(push_resp, "error", None)
        if err:
            raise SystemExit(f"Kaggle отклонил ядро: {err}")

        ver = getattr(push_resp, "version_number", None)
        url = getattr(push_resp, "url", None) or f"https://www.kaggle.com/code/{kernel_id}"
        versioned_ref = f"{kernel_id}/{ver}" if ver else kernel_id
        print("\n" + "=" * 68, flush=True)
        print(f"KAGGLE КЕРНЕЛ: {versioned_ref} (run_id={run_id})", flush=True)
        print(f"Смотреть live-логи: {url}", flush=True)
        print("=" * 68 + "\n", flush=True)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    time.sleep(10)
    t0 = time.time()
    net_errs = 0
    last_reported = ""
    while True:
        try:
            st_resp = api.kernels_status(versioned_ref)
            net_errs = 0
        except Exception as exc:
            net_errs += 1
            print(f"  [сеть] ошибка опроса статуса ({net_errs}/6): {exc}", flush=True)
            if net_errs >= 6:
                raise
            time.sleep(args.poll_seconds)
            continue

        status_str = normalize_status(getattr(st_resp, "status", ""))
        fail_msg = getattr(st_resp, "failure_message", "") or ""
        elapsed_min = (time.time() - t0) / 60.0
        if status_str != last_reported:
            print(f"[{elapsed_min:5.1f} мин] Статус Kaggle GPU: {status_str}", flush=True)
            last_reported = status_str
        else:
            print(f"  ... {status_str} ({elapsed_min:.1f} мин)", flush=True)

        if status_str == "COMPLETE":
            break
        if status_str in ("ERROR", "CANCEL_ACKNOWLEDGED", "CANCEL_REQUESTED", "CANCELLED"):
            dl_err = Path(args.output_dir) / "kaggle_failed_logs"
            dl_err.mkdir(parents=True, exist_ok=True)
            try:
                api.kernels_output(versioned_ref, str(dl_err), force=True, quiet=False)
                out_root = Path(args.output_dir)
                logs = sorted(dl_err.glob("*.log"))
                for log_f in logs:
                    text = format_kaggle_log(log_f.read_text(encoding="utf-8", errors="replace"))
                    print("\n================ ЛОГИ ОШИБКИ KAGGLE ================", flush=True)
                    print(text[-15000:], flush=True)
                    print("====================================================\n", flush=True)
                    if out_root.is_dir():
                        try:
                            shutil.copy2(log_f, out_root / log_f.name)
                            break
                        except Exception:
                            pass
            except Exception:
                pass
            raise SystemExit(f"Кернел Kaggle завершился со статусом {status_str}. {fail_msg}")

        time.sleep(args.poll_seconds)

    out_root = Path(args.output_dir)
    rel_dir = out_root / "release"
    rel_dir.mkdir(parents=True, exist_ok=True)

    print("\nСкачиваю .pt, bpe.json, GGUF и отчёты из Kaggle...", flush=True)
    api.kernels_output(versioned_ref, str(rel_dir), force=True, quiet=False)

    logs = sorted(rel_dir.glob("*.log"))
    if logs:
        log_f = logs[0]
        text = format_kaggle_log(log_f.read_text(encoding="utf-8", errors="replace"))
        print("\n================ ЛОГИ KAGGLE GPU ================", flush=True)
        print(text[-30000:], flush=True)
        print("=================================================\n", flush=True)
        try:
            shutil.move(str(log_f), str(out_root / log_f.name))
        except Exception:
            pass

    # Метаданные кладём и на верхний уровень output/ для удобства workflow
    for meta_name in ("run_manifest.json", "release_notes.md", "train_meta.json"):
        src_meta = rel_dir / meta_name
        if src_meta.is_file():
            try:
                shutil.copy2(src_meta, out_root / meta_name)
            except Exception:
                pass

    has_pt = (rel_dir / "model.pt").is_file()
    has_bpe = (rel_dir / "bpe.json").is_file()
    ggufs = list(rel_dir.glob("*.gguf"))
    if not (has_pt and has_bpe and ggufs):
        found = sorted(p.name for p in rel_dir.iterdir()) if rel_dir.is_dir() else []
        raise SystemExit(
            f"Неполный релизный набор файлов! Ожидались model.pt, bpe.json и *.gguf. Найдено: {found}"
        )

    print("Готовые файлы для GitHub Release:", sorted(p.name for p in rel_dir.iterdir()), flush=True)


if __name__ == "__main__":
    main()
