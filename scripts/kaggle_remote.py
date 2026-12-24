#!/usr/bin/env python3
"""Запуск и ожидание Kaggle-kernel из GitHub Actions. Токен GitHub на Kaggle не передаётся."""
import argparse, base64, io, json, os, re, subprocess, sys, tarfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qorgpt.utils import model_id, model_info  # noqa: E402

CODE_DIRS = ("qorgpt", "scripts", "configs", "kaggle", "requirements.txt", "requirements-bench.txt")

KERNEL = '''import base64, io, json, os, shutil, subprocess, sys, tarfile, traceback
from pathlib import Path
TOKEN, SMOKE = __TOKEN__, __SMOKE__
CODE = Path("/kaggle/temp/QorGPT")
CODE.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(__CODE__)), mode="r:gz").extractall(CODE)
os.environ.update(QORGPT_WORK="/kaggle/working/" + ("luna_smoke" if SMOKE else "luna"),
                  QORGPT_SMOKE="1" if SMOKE else "0", QORGPT_TOOLS="/kaggle/temp/tools",
                  HF_HOME="/kaggle/temp/hf", QORGPT_MODEL_NAME=__NAME__, QORGPT_MODEL_VERSION=__VERSION__)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(CODE / "requirements.txt")], check=True)
sys.path[:0] = [str(CODE), str(CODE / "kaggle")]
import kaggle_setup as ks
result = {"token": TOKEN, "complete": False, "error": None}
try:
    ks.restore_previous()
    ks.run_script("train_tokenizer.py")
    ks.run_script("prepare_data.py")
    if ks.train("pretraining", 10.5) and ks.train("sft", 10.5):
        for name in ("evaluate.py", "export_pt.py", "export_gguf.py", "benchmark.py"):
            ks.run_script(name)
        shutil.make_archive("/kaggle/working/luna_dist", "zip", Path(os.environ["QORGPT_WORK"]) / "dist")
        result["complete"] = True
except BaseException as e:
    result["error"] = f"{type(e).__name__}: {e}"
    traceback.print_exc()
Path("/kaggle/working/result.json").write_text(json.dumps(result))
'''


def credentials():
    try:
        data = json.loads(os.environ["KAGGLE_JSON"])
        user, _ = data["username"], data["key"]
    except (KeyError, ValueError, TypeError):
        raise SystemExit('Secret KAGGLE_JSON должен быть вида {"username":"...","key":"..."}')
    target = Path.home() / ".kaggle" / "kaggle.json"
    target.parent.mkdir(exist_ok=True)
    with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(data, f)
    return user


def kaggle(*args):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def slug(mode, session):
    return f"{model_id().replace('.', '-')}-{mode}-{'a' if session % 2 else 'b'}"


def build_kernel(folder, user, mode, session, token):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in CODE_DIRS:
            tar.add(ROOT / name, arcname=name,
                    filter=lambda i: None if "__pycache__" in i.name else i)
    folder.mkdir(parents=True, exist_ok=True)
    code = (KERNEL.replace("__TOKEN__", repr(token)).replace("__SMOKE__", str(mode == "smoke"))
            .replace("__NAME__", repr(model_info()[0])).replace("__VERSION__", repr(model_info()[1]))
            .replace("__CODE__", repr(base64.b64encode(buf.getvalue()).decode())))
    (folder / "train.py").write_text(code, encoding="utf-8")
    name = slug(mode, session)
    meta = {"id": f"{user}/{name}", "title": name, "code_file": "train.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",  # T4 x2
            "dataset_sources": [], "competition_sources": [], "model_sources": [],
            "kernel_sources": [f"{user}/{slug(mode, session - 1)}"] if session > 1 else []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def output(**kv):
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
        f.writelines(f"{k}={v}\n" for k, v in kv.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["start", "watch"])
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--token", required=True, help="метка запуска: отсекает старые результаты")
    ap.add_argument("--hours", type=float, default=5.3)
    a = ap.parse_args()
    user = credentials()
    ref = f"{user}/{slug(a.mode, a.session)}"
    if a.command == "start":
        folder = Path("kernel")
        build_kernel(folder, user, a.mode, a.session, a.token)
        code, text = kaggle("kernels", "push", "-p", str(folder))
        print(text)
        if code or re.search(r"error|not valid", text, re.I):
            raise SystemExit("Kaggle не принял kernel")
        time.sleep(180)  # чтобы status не показал прошлую версию
    deadline = time.time() + a.hours * 3600
    failures = 0
    while True:
        code, text = kaggle("kernels", "status", ref)
        status = text.lower()
        print(text.strip(), flush=True)
        failures = failures + 1 if code else 0
        if failures >= 6:
            raise SystemExit("status недоступен 6 раз подряд")
        if not code and "running" not in status and "queued" not in status:
            break
        if time.time() > deadline:
            output(state="waiting")
            return
        time.sleep(600)
    out = Path("kaggle_output")
    code, text = kaggle("kernels", "output", ref, "-p", str(out))
    print(text[-3000:])
    result_file = out / "result.json"
    if not result_file.exists():
        raise SystemExit(f"нет result.json; откройте лог kernel {ref} на Kaggle")
    result = json.loads(result_file.read_text())
    if result["token"] != a.token:
        raise SystemExit("получен результат другого запуска")
    if result["error"]:
        raise SystemExit(f"ошибка на Kaggle: {result['error']} (лог: kernel {ref})")
    if not result["complete"]:
        output(state="continue")
        return
    import zipfile
    zipfile.ZipFile(out / "luna_dist.zip").extractall("work/dist")
    output(state="done")


if __name__ == "__main__":
    main()
