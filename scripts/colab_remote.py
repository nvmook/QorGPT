#!/usr/bin/env python3
"""GitHub Actions driver for Google Colab (GPU T4 or TPU v5e-1) using google-colab-cli."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qorgpt.transfer import pack_work, safe_extract_work  # noqa: E402
from qorgpt.utils import model_info, model_id  # noqa: E402
from qorgpt.runners import validate_selection  # noqa: E402

CODE_DIRS = ("qorgpt", "scripts", "configs", "data", "requirements-colab.txt")


# GitHub Actions убивает job через 355 мин. 45 мин оставляем на скачивание,
# шифрование и загрузку checkpoint.
JOB_DEADLINE = (355 - 45) * 60


def output(**values):
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a", encoding="utf-8") as f:
        for key, value in values.items():
            f.write(f"{key}={value}\n")


def call(args, *, check=True, **kwargs):
    print("+", " ".join(map(str, args)), flush=True)
    return subprocess.run(list(map(str, args)), check=check, **kwargs)


def write_kaggle_credentials():
    try:
        data = json.loads(os.environ["KAGGLE_JSON"])
        username = data["username"]
        data["key"]
    except (KeyError, ValueError, TypeError):
        raise SystemExit('Для чтения Kaggle Output нужен secret KAGGLE_JSON вида {"username":"...","key":"..."}')
    path = Path.home() / ".kaggle" / "kaggle.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    path.chmod(0o600)
    return username


def kaggle_source_bundle(mode, previous_session, previous_accelerator, smoke):
    """Fetch the previous Kaggle kernel Output and package its work directory."""
    username = write_kaggle_credentials()
    suffix = "-tpu" if previous_accelerator == "tpu" else ""
    slug = (f"{model_id().replace('.', '-')}-{mode}{suffix}-"
            f"{'a' if previous_session % 2 else 'b'}")
    ref = f"{username}/{slug}"
    target = Path("kaggle_previous_output")
    if target.exists():
        shutil.rmtree(target)
    call(["kaggle", "kernels", "output", ref, "-p", target])
    candidates = list(target.glob("**/qorgpt_work.marker"))
    expected = "luna_smoke" if smoke else "luna"
    work = next((p.parent for p in candidates if p.parent.name == expected), None)
    if work is None:
        raise SystemExit(f"В Output {ref} не найдена рабочая папка {expected} с qorgpt_work.marker")
    archive = Path("work/resume_bundle/qorgpt_resume.tar.gz")
    pack_work(work, archive)
    print(f"Получен предыдущий Kaggle checkpoint: {ref}", flush=True)
    return archive


def build_code_archive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name in CODE_DIRS:
            tar.add(ROOT / name, arcname=name,
                    filter=lambda info: None if "__pycache__" in info.name.split("/") else info)
    return path


def configure_adc():
    raw = os.environ.get("COLAB_ADC_JSON", "").strip()
    if not raw:
        raise SystemExit("Добавьте GitHub Secret COLAB_ADC_JSON с ADC credentials Google (инструкция в docs/training.md)")
    path = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw, encoding="utf-8")
    path.chmod(0o600)
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), required=True)
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--previous-platform", choices=("kaggle", "colab"), required=True)
    ap.add_argument("--previous", choices=("gpu", "tpu"), default="gpu")
    ap.add_argument("--accelerator", choices=("gpu", "tpu"), default="tpu")
    ap.add_argument("--tpu-model", choices=("v5e-8", "v5e-1"), default="v5e-1")
    ap.add_argument("--resume-bundle", default="")
    ap.add_argument("--token", required=True)
    ap.add_argument("--session-hours", type=float, default=4.6)
    ap.add_argument("--micro-batch", type=int, default=2)
    args = ap.parse_args()
    job_started = time.monotonic()
    try:
        validate_selection("colab", args.accelerator, args.tpu_model, args.previous_platform,
                           args.session, has_resume_bundle=bool(args.resume_bundle and Path(args.resume_bundle).is_file())
                           or args.previous_platform == "kaggle")
    except ValueError as exc:
        ap.error(str(exc))

    work = Path("work")
    resume = Path(args.resume_bundle) if args.resume_bundle else None
    if args.session > 1 and args.previous_platform == "colab":
        if resume is None or not resume.is_file():
            ap.error("previous_platform=colab requires the qorgpt-resume artifact from previous_run_id")
    elif args.session > 1 and args.previous_platform == "kaggle":
        resume = kaggle_source_bundle(args.mode, args.session - 1, args.previous, args.mode == "smoke")

    configure_adc()
    call([sys.executable, "-m", "pip", "install", "-q", "google-colab-cli"])

    # Выделение TPU может длиться дольше 120 с (таймаут HTTP по умолчанию).
    # Повторы делает сам CLI: он проверяет, не выделилась ли уже машина.
    os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "1800")
    os.environ.setdefault("COLAB_CLI_ASSIGN_RETRIES", "5")
    os.environ.setdefault("COLAB_CLI_RETRY_BACKOFF", "20")
    call(["colab", "version"], check=False)

    safe_token = re.sub(r"[^a-z0-9-]", "", args.token.lower())[:18] or str(int(time.time()))
    session_name = f"qorgpt-{safe_token}-s{args.session}"
    code_archive = build_code_archive(work / "qorgpt_code.tar.gz")
    config = {
        "model": model_info()[0],
        "version": model_info()[1],
        "mode": args.mode,
        "accelerator": args.accelerator,
        "resume": args.session > 1,
        "session_hours": args.session_hours,
        "micro_batch": args.micro_batch,
        "hf_token": os.environ.get("HF_TOKEN", ""),
    }
    config_path = work / "qorgpt_job.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    job_script = ROOT / "scripts" / "colab_job_runtime.py"
    created = False
    state = "error"
    remote_error = None
    try:
        hardware = ["--gpu", "T4"] if args.accelerator == "gpu" else ["--tpu", "v5e1"]
        try:
            call(["colab", "--auth=adc", "new", "-s", session_name, *hardware])
        except subprocess.CalledProcessError:
            # Показываем, не осталась ли на сервере выделенная машина.
            call(["colab", "--auth=adc", "sessions"], check=False)
            raise SystemExit(
                f"Colab не выделил {hardware[1]}. Проверьте список выше и Runtime -> Manage sessions "
                "в браузере (лишнюю машину остановите), затем перезапустите позже "
                "или выберите platform=kaggle.")
        created = True
        # Чем дольше выделялась машина, тем короче окно обучения.
        left = JOB_DEADLINE - (time.monotonic() - job_started)
        config["session_hours"] = max(0.0, min(args.session_hours, left / 3600))
        config_path.write_text(json.dumps(config), encoding="utf-8")
        call(["colab", "--auth=adc", "upload", "-s", session_name, str(code_archive.resolve()), "/content/qorgpt_code.tar.gz"])
        call(["colab", "--auth=adc", "upload", "-s", session_name, str((ROOT / "requirements-colab.txt").resolve()), "/content/requirements-colab.txt"])
        call(["colab", "--auth=adc", "upload", "-s", session_name, str(config_path.resolve()), "/content/qorgpt_job.json"])
        if resume:
            call(["colab", "--auth=adc", "upload", "-s", session_name, str(resume.resolve()), "/content/qorgpt_resume.tar.gz"])
        try:
            # По умолчанию exec обрывается после 30 с без вывода (в старых версиях CLI: всего).
            call(["colab", "--auth=adc", "exec", "-s", session_name, "--timeout", "86400",
                  "-f", str(job_script.resolve())])
        except subprocess.CalledProcessError as exc:
            remote_error = f"Colab job exited with code {exc.returncode}"
        bundle = work / "resume_bundle" / "qorgpt_resume.tar.gz"
        bundle.parent.mkdir(parents=True, exist_ok=True)
        try:
            call(["colab", "--auth=adc", "download", "-s", session_name,
                  "/content/qorgpt_resume.tar.gz", str(bundle.resolve())])
        except subprocess.CalledProcessError:
            if remote_error is None:
                raise
        result_path = work / "colab_result.json"
        try:
            call(["colab", "--auth=adc", "download", "-s", session_name,
                  "/content/qorgpt_result.json", str(result_path.resolve())])
            result = json.loads(result_path.read_text(encoding="utf-8"))
            state = result.get("state", "error")
            remote_error = result.get("error") or remote_error
        except (subprocess.CalledProcessError, ValueError, OSError):
            if remote_error is None:
                raise
    finally:
        if created:
            call(["colab", "--auth=adc", "stop", "-s", session_name], check=False)

    if state == "error":
        output(state="error")
        raise SystemExit(remote_error or "Colab run failed; see logs above")
    if not (work / "resume_bundle" / "qorgpt_resume.tar.gz").is_file():
        output(state="error")
        raise SystemExit("Colab did not return a resume archive; cannot safely continue")
    # The distribution is packed into the same result archive's work/dist folder;
    # the next workflow step may publish it after unpacking locally if complete.
    if state == "done":
        dist_dir = Path("work/dist")
        dist_dir.mkdir(parents=True, exist_ok=True)
        unpacked = Path("work/unpacked")
        safe_extract_work(work / "resume_bundle" / "qorgpt_resume.tar.gz", unpacked)
        source = unpacked / ("luna_smoke" if args.mode == "smoke" else "luna") / "dist"
        if source.exists():
            shutil.copytree(source, dist_dir, dirs_exist_ok=True)
    output(state=state)
    if remote_error:
        print(f"Предупреждение Colab: {remote_error}", flush=True)


if __name__ == "__main__":
    main()
