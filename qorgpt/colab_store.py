"""Перенос рабочей папки Colab через приватные Kaggle Datasets (без GitHub runner)."""
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from .transfer import safe_extract_work


def dataset_ref(user, model_id, mode, kind="colab"):
    return f"{user}/{model_id.replace('.', '-')}-{mode}-{kind}"


def _kaggle(*args, check=True):
    r = subprocess.run(["kaggle", *map(str, args)], capture_output=True, text=True)
    text = r.stdout + r.stderr
    print(text[-2000:], flush=True)
    if check and (r.returncode or re.search(r"\berror\b|not valid", text, re.I)):
        raise RuntimeError(f"kaggle {args[0]} {args[1]} завершился ошибкой")
    return r.returncode, text


MISSING = re.compile(r"cannot access|denied|not found|\b40[34]\b", re.I)


def available(kind, ref):
    """False только если Kaggle явно говорит, что источника нет или он недоступен.

    Сетевой сбой не считается отсутствием: ошибку тогда покажет само скачивание.
    """
    command = "kernels" if kind == "kernel" else "datasets"
    code, text = _kaggle(command, "status", ref, check=False)
    return not (code and MISSING.search(text))


def fetch(kind, ref, target, name):
    """kind: 'kernel' | 'dataset'. Возвращает папку name с qorgpt_work.marker."""
    target = Path(target)
    if kind == "kernel":
        _kaggle("kernels", "output", ref, "-p", target)
    else:
        _kaggle("datasets", "download", ref, "-p", target, "--unzip")
    for archive in target.glob(f"**/{name}.tar"):  # если Kaggle не распаковал tar сам
        safe_extract_work(archive, archive.parent)
    for marker in target.glob("**/qorgpt_work.marker"):
        if marker.parent.name == name:
            return marker.parent
    raise RuntimeError(f"в {ref} нет папки {name} с qorgpt_work.marker")


def publish(folder, ref, staging):
    """Загружает folder (вместе с именем) новой версией приватного dataset."""
    folder, staging = Path(folder), Path(staging)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    (staging / "dataset-metadata.json").write_text(json.dumps(
        {"title": ref.split("/")[1], "id": ref, "licenses": [{"name": "other"}]}))
    moved = staging / folder.name
    shutil.move(str(folder), str(moved))
    try:
        exists = _kaggle("datasets", "status", ref, check=False)[0] == 0
        if exists:
            _kaggle("datasets", "version", "-p", staging, "-m", "resume", "--dir-mode", "tar")
        else:
            _kaggle("datasets", "create", "-p", staging, "--dir-mode", "tar")
    finally:
        shutil.move(str(moved), str(folder))
    # Следующая сессия не должна прочитать старую версию.
    for _ in range(60):
        time.sleep(30)
        if "ready" in _kaggle("datasets", "status", ref, check=False)[1].lower():
            return
    raise RuntimeError(f"Kaggle не обработал {ref} за 30 минут")


def fetch_dir(ref, target):
    """Скачивает dist-dataset и возвращает папку dist."""
    _kaggle("datasets", "download", ref, "-p", target, "--unzip")
    path = Path(target) / "dist"
    if not path.is_dir():
        raise RuntimeError(f"в {ref} нет папки dist")
    return path
