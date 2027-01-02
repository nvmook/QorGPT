#!/usr/bin/env python3
"""Запуск и ожидание Kaggle-kernel из GitHub Actions. Токен GitHub на Kaggle не передаётся."""
import argparse, base64, hashlib, io, json, os, re, subprocess, sys, tarfile, time
from contextlib import contextmanager
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qorgpt.utils import model_id, model_info  # noqa: E402
from qorgpt.runners import validate_selection  # noqa: E402
from qorgpt import hf_transfer, colab_store  # noqa: E402

TPU_SHAPE = "TpuV5E8"
CODE_DIRS = ("qorgpt", "scripts", "configs", "kaggle", "data", "requirements.txt", "requirements-bench.txt")

KERNEL = '''import base64, io, json, os, shutil, subprocess, sys, tarfile, traceback
from pathlib import Path
TOKEN, SMOKE = __TOKEN__, __SMOKE__
ACCELERATOR, RESUME = __ACCELERATOR__, __RESUME__
RESUME_DATASET = __RESUME_DATASET__
CODE = Path("/kaggle/temp/QorGPT")
CODE.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(__CODE__)), mode="r:gz").extractall(CODE)
os.environ.update(QORGPT_WORK="/kaggle/working/" + ("luna_smoke" if SMOKE else "luna"),
                  QORGPT_SMOKE="1" if SMOKE else "0", QORGPT_TOOLS="/kaggle/temp/tools",
                  HF_HOME="/kaggle/temp/hf", QORGPT_MODEL_NAME=__NAME__, QORGPT_MODEL_VERSION=__VERSION__)
sys.path[:0] = [str(CODE), str(CODE / "kaggle")]
import kaggle_setup as ks
result = {"token": TOKEN, "complete": False, "error": None}
try:
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    if ACCELERATOR == "tpu":
        os.environ.setdefault("OMP_NUM_THREADS", "2")
        # Use a matched PJRT stack only in this ephemeral TPU runtime.
        subprocess.run(pip + ["--index-url", "https://download.pytorch.org/whl/cpu",
                              "torch==2.9.0+cpu"], check=True)
        subprocess.run(pip + ["torch_xla[tpu]==2.9.0"], check=True)
    subprocess.run(pip + ["-r", str(CODE / "requirements.txt")], check=True)
    ks.receive_hf_token(__HF_HANDLE__)
    ks.setup_hf_auth()
    if __RECOVER__:
        from qorgpt.checkpoint import verify
        sources = [p.parent for p in Path("/kaggle/input").rglob("result.json")
                   if p.parent.joinpath("luna/checkpoints/sft/final.pt").is_file()
                   and json.loads(p.read_text()).get("token") == __SOURCE_TOKEN__]
        if len(sources) != 1:
            raise RuntimeError("No unique matching Kaggle output with final SFT weights")
        source = sources[0] / "luna"
        work = Path(os.environ["QORGPT_WORK"])
        for rel in ("checkpoints/sft/final.pt", "checkpoints/sft/final.pt.sha256",
                    "checkpoints/pretraining/metrics.json", "checkpoints/sft/metrics.json",
                    "tokenizer/tokenizer.model", "tokenizer/tokenizer_config.json"):
            (work / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / rel, work / rel)
        if not verify(work / "checkpoints/sft/final.pt"):
            raise RuntimeError("Invalid SFT checkpoint SHA256")
        for rel in ("data/pretrain/summary.json", "data/sft/summary.json"):
            if (source / rel).is_file():
                (work / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / rel, work / rel)
        ready = True
    else:
        ks.restore_previous()
        if RESUME:
            ks.require_checkpoint()
        ks.run_script("train_tokenizer.py")
        ks.run_script("prepare_data.py", "--stage", "pretraining")
        hours = 7.5 if ACCELERATOR == "tpu" else 9.5
        pretrained = ks.train("pretraining", hours, accelerator=ACCELERATOR)
        if pretrained:
            ks.run_script("prepare_data.py", "--stage", "sft")
        ready = pretrained and ks.train("sft", hours, accelerator=ACCELERATOR)
    if ready:
        for name in ("evaluate.py", "export_pt.py", "export_gguf.py"):
            ks.run_script(name)
        if ACCELERATOR == "tpu" and not SMOKE:
            ks.benchmark_before_deadline(8.25)
        else:
            ks.run_script("benchmark.py")
        if __RECOVER__:
            report = json.loads((work / "dist/benchmarks.json").read_text())
            if not report.get("tasks") or report.get("error"):
                raise RuntimeError("No benchmark scores, see benchmark log")
            if report.get("errors"):
                print("Partial benchmark results:", list(report["errors"]))
        shutil.make_archive("/kaggle/working/luna_dist", "zip", Path(os.environ["QORGPT_WORK"]) / "dist")
        result["complete"] = True
except BaseException as e:
    result["error"] = f"{type(e).__name__}: {e}"
    traceback.print_exc()
Path("/kaggle/working/result.json").write_text(json.dumps(result))
'''


BENCH_KERNEL = '''import base64, hashlib, io, json, os, shutil, subprocess, sys, tarfile, traceback, urllib.request
from pathlib import Path
TOKEN, BASE, MODEL_FILE = __TOKEN__, __BASE__, __MODEL__
CODE, FILES = Path("/kaggle/temp/QorGPT"), Path("/kaggle/temp/release")
CODE.mkdir(parents=True, exist_ok=True)
FILES.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(__CODE__)), mode="r:gz").extractall(CODE)
os.environ.update(QORGPT_WORK="/kaggle/temp/work", QORGPT_SMOKE="0", HF_HOME="/kaggle/temp/hf",
                  QORGPT_MODEL_NAME=__NAME__, QORGPT_MODEL_VERSION=__VERSION__)
result = {"token": TOKEN, "complete": False, "error": None}
try:
    for name in ("manifest.json", MODEL_FILE, "tokenizer.model"):
        urllib.request.urlretrieve(BASE + name, FILES / name)
    manifest = json.loads((FILES / "manifest.json").read_text())["files"]
    for name in (MODEL_FILE, "tokenizer.model"):
        if hashlib.sha256((FILES / name).read_bytes()).hexdigest() != manifest[name]["sha256"]:
            raise RuntimeError("SHA256 не совпал: " + name)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(CODE / "requirements.txt")], check=True)
    sys.path[:0] = [str(CODE), str(CODE / "kaggle")]
    import kaggle_setup as ks
    ks.receive_hf_token(__HF_HANDLE__)
    ks.setup_hf_auth()
    subprocess.run([sys.executable, str(CODE / "scripts/benchmark.py"), "--model", str(FILES / MODEL_FILE),
                    "--tokenizer", str(FILES / "tokenizer.model")], check=True)
    shutil.copy("/kaggle/temp/work/dist/benchmarks.json", "/kaggle/working/benchmarks.json")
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


@contextmanager
def progress(phase, interval=60):
    """Report the local wait separately from the last observed remote state."""
    started = time.monotonic()
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(interval):
            elapsed = int(time.monotonic() - started)
            print(f"[Kaggle] {phase} — ожидание {elapsed} с", flush=True)

    print(f"[Kaggle] {phase}", flush=True)
    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def kaggle(*args):
    status = args[:2] == ("kernels", "status")
    try:
        r = subprocess.run(["kaggle", *args], capture_output=True, text=True,
                           timeout=45 if status else None)
    except subprocess.TimeoutExpired:
        if not status:
            raise
        return 124, "Kaggle: запрос статуса не ответил за 45 с"
    return r.returncode, r.stdout + r.stderr


def slug(mode, session, accelerator="gpu"):
    suffix = "-tpu" if accelerator == "tpu" else ""
    return f"{model_id().replace('.', '-')}-{mode}{suffix}-{'a' if session % 2 else 'b'}"


def bench_slug():
    return f"{model_id().replace('.', '-')}-bench"


def build_kernel(folder, user, mode, session, token, repo=None, accelerator="gpu", previous="gpu",
                 previous_platform="kaggle", resume_dataset=None, hf_handle=None, source_token=None):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in CODE_DIRS:
            tar.add(ROOT / name, arcname=name,
                    filter=lambda i: None if "__pycache__" in i.name else i)
    folder.mkdir(parents=True, exist_ok=True)
    name_, version = model_info()
    base = f"https://github.com/{repo}/releases/download/{name_.lower()}-v{version}/"
    template = BENCH_KERNEL if repo else KERNEL
    code = (template.replace("__BASE__", repr(base)).replace("__MODEL__", repr(f"{model_id()}.pt"))
            .replace("__RECOVER__", str(bool(source_token)))
            .replace("__SOURCE_TOKEN__", repr(source_token))
            .replace("__HF_HANDLE__", repr(hf_handle))
            .replace("__ACCELERATOR__", repr(accelerator)).replace("__RESUME__", str(session > 1))
            .replace("__RESUME_DATASET__", repr(resume_dataset or ""))
            .replace("__TOKEN__", repr(token)).replace("__SMOKE__", str(mode == "smoke"))
            .replace("__NAME__", repr(model_info()[0])).replace("__VERSION__", repr(model_info()[1]))
            .replace("__CODE__", repr(base64.b64encode(buf.getvalue()).decode())))
    (folder / "train.py").write_text(code, encoding="utf-8")
    name = bench_slug() if repo else slug(mode, session, accelerator)
    tpu = accelerator == "tpu" and not repo
    meta = {"id": f"{user}/{name}", "title": name, "code_file": "train.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": not tpu, "enable_tpu": tpu, "enable_internet": True,
            "machine_shape": TPU_SHAPE if tpu else "NvidiaTeslaT4",
            "dataset_sources": [resume_dataset] if resume_dataset else [],
            "competition_sources": [], "model_sources": [],
            "kernel_sources": [f"{user}/{slug(mode, session - 1, previous)}"]
                if session > 1 and not repo and previous_platform == "kaggle" else []}
    if source_token:
        meta["kernel_sources"] = [f"{user}/{name}"]
        meta["title"] = name + "-recover"
        meta["id"] = f"{user}/{name}-recover"
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def output(**kv):
    with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
        f.writelines(f"{k}={v}\n" for k, v in kv.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["start", "watch", "recover", "recover-watch", "benchmark", "benchmark-watch"])
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    ap.add_argument("--accelerator", choices=["gpu", "tpu"], default="gpu")
    ap.add_argument("--previous", choices=["gpu", "tpu"], default="gpu")
    ap.add_argument("--previous-platform", choices=["kaggle", "colab"], default="kaggle")
    ap.add_argument("--tpu-model", choices=["v5e-8", "v5e-1"], default="v5e-8")
    ap.add_argument("--platform", choices=["kaggle"], default="kaggle")
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--token", required=True, help="метка запуска: отсекает старые результаты")
    ap.add_argument("--hours", type=float, default=5.3)
    a = ap.parse_args()
    try:
        validate_selection(a.platform, a.accelerator, a.tpu_model, a.previous_platform,
                           a.session)
    except ValueError as exc:
        ap.error(str(exc))
    # Keep the secret out of the Kaggle CLI environment and generated code.
    hf_token = os.environ.pop("HF_TOKEN", "").strip()
    user = credentials()
    bench = a.command.startswith("benchmark")
    ref = f"{user}/{bench_slug() if bench else slug(a.mode, a.session, a.accelerator)}"
    recover = a.command.startswith("recover")
    source_token = None
    if recover:
        if a.mode != "full" or a.accelerator != "gpu" or not re.fullmatch(r"run[0-9]+" if a.command == "recover" else r"run[0-9]+-recover-[0-9]+", a.token):
            ap.error("recover requires full, gpu and original run token (run + digits)")
        ref += "-recover"
        source_token = a.token
        if a.command == "recover":
            a.token += "-recover-" + os.environ.get("GITHUB_RUN_ID", str(time.time_ns()))
    print(f"[Kaggle] {a.command} · session={a.session} · https://www.kaggle.com/code/{ref}", flush=True)
    deadline = time.time() + a.hours * 3600
    if a.command in ("start", "benchmark", "recover"):
        handle = hf_transfer.new_handle(user) if hf_token else None
        folder = Path("kernel")
        resume_dataset = None
        if not bench and not recover and a.session > 1 and a.previous_platform == "colab":
            resume_dataset = colab_store.dataset_ref(user, model_id(), a.mode)
        build_kernel(folder, user, a.mode, a.session, a.token,
                     os.environ["GITHUB_REPOSITORY"] if bench else None, a.accelerator,
                     a.previous, a.previous_platform, resume_dataset, hf_handle=handle, source_token=source_token)
        flags = ["--accelerator", TPU_SHAPE] if not bench and a.accelerator == "tpu" else []
        with progress("Отправка kernel"):
            code, text = kaggle("kernels", "push", "-p", str(folder), *flags)
        print(text, flush=True)
        if code or re.search(r"error|not valid", text, re.I):
            raise SystemExit("Kaggle не принял kernel")
        pushed = time.monotonic()
        if handle:
            try:
                with progress("HF Hub — ожидание запуска kernel и передачи доступа"):
                    sent = hf_transfer.send(handle, ref, text, hf_token, kaggle,
                                            pushed + max(0, deadline - time.time() - 300))
            except Exception:
                sent = False  # keep monitoring the already-started kernel
            finally:
                del hf_token
            if sent:
                print("HF Hub: Kaggle получил HF_TOKEN. Статус авторизации в логе Kaggle.", flush=True)
            else:
                print("HF Hub: передача не подтверждена. Проверьте лог авторизации в Kaggle.", flush=True)
        # Do not mistake the preceding kernel version for this push.
        remaining = 180 - (time.monotonic() - pushed)
        if remaining > 0:
            with progress(f"Пауза до первого опроса статуса ({remaining:.0f} с)"):
                time.sleep(remaining)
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
            output(state="waiting", **({"recovery_token": a.token} if recover else {}))
            return
        if code:
            with progress("Повтор запроса статуса через 10 мин"):
                time.sleep(600)
        else:
            time.sleep(60)
    out = Path("kaggle_output")
    with progress("Скачивание результатов kernel"):
        code, text = kaggle("kernels", "output", ref, "-p", str(out))
    print(text[-3000:], flush=True)
    result_file = out / "result.json"
    if not result_file.exists():
        raise SystemExit(f"нет result.json; откройте лог kernel {ref} на Kaggle")
    result = json.loads(result_file.read_text())
    if result["token"] != a.token:
        raise SystemExit("получен результат другого запуска")
    if result["error"]:
        raise SystemExit(f"ошибка на Kaggle: {result['error']} (лог: kernel {ref})")
    if recover and not result["complete"]:
        raise SystemExit("Recovery incomplete; training disabled")
    if not result["complete"]:
        output(state="continue")
        return
    if bench:
        Path("work/dist").mkdir(parents=True, exist_ok=True)
        Path("work/dist/benchmarks.json").write_bytes((out / "benchmarks.json").read_bytes())
        output(state="done")
        return
    import zipfile
    zipfile.ZipFile(out / "luna_dist.zip").extractall("work/dist")
    output(state="done")


if __name__ == "__main__":
    main()
