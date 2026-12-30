#!/usr/bin/env python3
"""GitHub Actions driver for Google Colab (GPU T4 or TPU v5e-1) using google-colab-cli."""
import argparse
import base64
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
from qorgpt import colab_store  # noqa: E402
from qorgpt.utils import model_info, model_id  # noqa: E402
from qorgpt.runners import validate_selection  # noqa: E402

CODE_DIRS = ("qorgpt", "scripts", "configs", "data", "requirements-colab.txt")


# GitHub Actions убивает job через 355 мин. 45 мин оставляем на скачивание,
# шифрование и загрузку checkpoint.
JOB_DEADLINE = (355 - 45) * 60


# Сколько один job ждёт машину, прежде чем передать ожидание новому запуску.
ALLOC_WINDOW = 90 * 60
SAVED_MARK = "Промежуточное сохранение на Kaggle готово"


def allocate(session_name, hardware, window=ALLOC_WINDOW, pause=300):
    """Пробует получить машину, пока не выйдет window. True, если получилось."""
    until = time.monotonic() + window
    while True:
        if call(["colab", "--auth=adc", "new", "-s", session_name, *hardware], check=False).returncode == 0:
            return True
        call(["colab", "--auth=adc", "sessions"], check=False)
        if time.monotonic() >= until:
            return False
        print(f"Свободной машины нет, повтор через {pause} с", flush=True)
        time.sleep(pause)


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


def resume_sources(user, mode, session, previous, previous_platform):
    """Где искать прошлое состояние: сначала выбранное в workflow, затем запасные варианты."""
    letter = "a" if (session - 1) % 2 else "b"
    base = f"{user}/{model_id().replace('.', '-')}-{mode}"
    accelerators = (previous, "tpu" if previous == "gpu" else "gpu")
    kernels = [("kernel", f"{base}{'-tpu' if acc == 'tpu' else ''}-{letter}") for acc in accelerators]
    dataset = [("dataset", colab_store.dataset_ref(user, model_id(), mode))]
    return kernels + dataset if previous_platform == "kaggle" else dataset + kernels


def find_source(user, mode, session, previous, previous_platform):
    """Первый существующий источник. Проверяется до того, как занята машина Colab."""
    sources = resume_sources(user, mode, session, previous, previous_platform)
    for index, (kind, ref) in enumerate(sources):
        if colab_store.available(kind, ref):
            if index:
                print(f"::warning::{sources[0][1]} не найден, продолжаю из {kind} {ref}", flush=True)
            return kind, ref
    checked = ", ".join(ref for _, ref in sources)
    raise SystemExit(f"Нечего продолжать для session={session}: на Kaggle нет {checked}. "
                     "Для обучения с нуля запустите с session=1; иначе проверьте model, version и mode.")


def build_code_archive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:
        for name in CODE_DIRS:
            tar.add(ROOT / name, arcname=name,
                    filter=lambda info: None if "__pycache__" in info.name.split("/") else info)
    return path


REMOTE_JOB = "/content/qorgpt_job.py"
REMOTE_LOG = "/content/qorgpt.log"
REMOTE_PID = "/content/qorgpt.pid"
REMOTE_RESULT = "/content/qorgpt_result.json"

LAUNCH = f"""
import subprocess, sys
log = open({REMOTE_LOG!r}, "ab")
p = subprocess.Popen([sys.executable, "-u", {REMOTE_JOB!r}], stdout=log, stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
open({REMOTE_PID!r}, "w").write(str(p.pid))
print("STARTED", p.pid)
"""

POLL = f"""
import base64, os
try:
    pid = int(open({REMOTE_PID!r}).read())
    alive = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()[0] != "Z"
except OSError:
    alive = False
data = b""
if os.path.exists({REMOTE_LOG!r}):
    with open({REMOTE_LOG!r}, "rb") as f:
        f.seek(OFFSET)
        data = f.read(200000)
print("@@POLL", OFFSET + len(data), int(os.path.exists({REMOTE_RESULT!r})), int(alive),
      base64.b64encode(data).decode(), "@@END")
"""


def run_detached(session_name, job_script, work, give_up_at, interval=60, max_failures=15, seen=None):
    """Запускает job фоном на VM и читает его лог короткими запросами.

    Обрыв связи не останавливает обучение: следующий запрос дочитает лог.
    Возвращает None или текст ошибки.
    """
    exec_cmd = ["colab", "--auth=adc", "exec", "-s", session_name, "--timeout", "600", "-f"]
    call(["colab", "--auth=adc", "upload", "-s", session_name, str(job_script.resolve()), REMOTE_JOB])
    launch = work / "launch.py"
    launch.write_text(LAUNCH, encoding="utf-8")
    call([*exec_cmd, str(launch.resolve())])

    poll = work / "poll.py"
    offset = failures = 0
    while time.monotonic() < give_up_at:
        poll.write_text(POLL.replace("OFFSET", str(offset)), encoding="utf-8")
        try:
            out = subprocess.run([*exec_cmd, str(poll.resolve())], capture_output=True,
                                 text=True, timeout=900).stdout
        except subprocess.TimeoutExpired:
            out = ""
        match = re.search(r"@@POLL (\d+) ([01]) ([01])(.*?)@@END", out, re.S)
        if not match:
            failures += 1
            print(f"Нет ответа от Colab ({failures}/{max_failures}), обучение не трогаю", flush=True)
            if failures >= max_failures:
                return "потеряна связь с Colab"
            time.sleep(interval)
            continue
        failures = 0
        new_offset, finished, alive = map(int, match.group(1, 2, 3))
        data = base64.b64decode("".join(match.group(4).split()))
        text = data.decode("utf-8", errors="replace")
        print(text, end="", flush=True)
        if seen is not None and SAVED_MARK in text:
            seen.add("saved")
        more = new_offset - offset >= 200000
        offset = new_offset
        if more:
            continue
        if finished:
            return None
        if not alive:
            return "процесс обучения на Colab завершился без результата"
        time.sleep(interval)
    return "вышло время GitHub job"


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
    ap.add_argument("--token", required=True)
    ap.add_argument("--session-hours", type=float, default=4.6)
    ap.add_argument("--micro-batch", type=int, default=2)
    args = ap.parse_args()
    job_started = time.monotonic()
    try:
        validate_selection("colab", args.accelerator, args.tpu_model, args.previous_platform, args.session)
    except ValueError as exc:
        ap.error(str(exc))

    work = Path("work")
    user = write_kaggle_credentials()
    state_ref = colab_store.dataset_ref(user, model_id(), args.mode)
    dist_ref = colab_store.dataset_ref(user, model_id(), args.mode, "colab-dist")
    source_kind, source_ref = "dataset", state_ref  # для session=1 не используется
    if args.session > 1:
        source_kind, source_ref = find_source(user, args.mode, args.session,
                                              args.previous, args.previous_platform)

    configure_adc()
    call([sys.executable, "-m", "pip", "install", "-q", "google-colab-cli"])

    # Выделение TPU может длиться дольше 120 с (таймаут HTTP по умолчанию).
    # Повторы делает сам CLI: он проверяет, не выделилась ли уже машина.
    os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "600")
    os.environ.setdefault("COLAB_CLI_ASSIGN_RETRIES", "2")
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
        "kaggle_json": os.environ["KAGGLE_JSON"],
        "source_kind": source_kind,
        "source_ref": source_ref,
        "state_ref": state_ref,
        "dist_ref": dist_ref,
    }
    config_path = work / "qorgpt_job.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    job_script = ROOT / "scripts" / "colab_job_runtime.py"
    created = False
    state = "error"
    remote_error = None
    seen = set()
    # Ошибка входа должна остановить job, а не крутить ожидание вечно.
    call(["colab", "--auth=adc", "sessions"])
    try:
        hardware = ["--gpu", "T4"] if args.accelerator == "gpu" else ["--tpu", "v5e1"]
        if not allocate(session_name, hardware):
            print("Машину не дали, ожидание продолжит новый запуск workflow", flush=True)
            output(state="wait")
            return
        created = True
        # Чем дольше выделялась машина, тем короче окно обучения.
        left = JOB_DEADLINE - (time.monotonic() - job_started)
        config["session_hours"] = max(0.0, min(args.session_hours, left / 3600))
        config_path.write_text(json.dumps(config), encoding="utf-8")
        call(["colab", "--auth=adc", "upload", "-s", session_name, str(code_archive.resolve()), "/content/qorgpt_code.tar.gz"])
        call(["colab", "--auth=adc", "upload", "-s", session_name, str((ROOT / "requirements-colab.txt").resolve()), "/content/requirements-colab.txt"])
        call(["colab", "--auth=adc", "upload", "-s", session_name, str(config_path.resolve()), "/content/qorgpt_job.json"])
        remote_error = run_detached(session_name, job_script, work,
                                    job_started + JOB_DEADLINE + 30 * 60, seen=seen)
        result_path = work / "colab_result.json"
        try:
            call(["colab", "--auth=adc", "download", "-s", session_name,
                  "/content/qorgpt_result.json", str(result_path.resolve())])
            result = json.loads(result_path.read_text(encoding="utf-8"))
            state = result.get("state", "error")
            remote_error = result.get("error") or remote_error
        except (subprocess.CalledProcessError, ValueError, OSError):
            if remote_error is None:
                remote_error = "не удалось получить результат с Colab"
    finally:
        if created:
            call(["colab", "--auth=adc", "stop", "-s", session_name], check=False)

    if state == "error" and "saved" in seen:
        print(f"Сбой ({remote_error}), но checkpoint сохранён: продолжит следующая сессия", flush=True)
        state = "continue"
    if state == "error":
        output(state="error")
        raise SystemExit(remote_error or "Colab run failed; see logs above")
    if state == "done":
        source = colab_store.fetch_dir(dist_ref, work / "dist_download")
        shutil.copytree(source, work / "dist", dirs_exist_ok=True)
    output(state=state)
    if remote_error:
        print(f"Предупреждение Colab: {remote_error}", flush=True)


if __name__ == "__main__":
    main()
