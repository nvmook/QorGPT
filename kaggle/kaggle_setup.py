"""Секреты, GPU, восстановление между сессиями и запуск этапов из ноутбука."""
import getpass, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qorgpt.utils import read_json, work_dir  # noqa: E402

SESSION_START = time.time()


def secret(name, prompt=None):
    """Env -> Kaggle Secrets -> скрытый ввод. Значение нигде не печатается."""
    if os.environ.get(name):
        return os.environ[name]
    value = None
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret(name)
    except Exception:
        pass
    if not value and prompt:
        value = getpass.getpass(prompt).strip()
    if value:
        os.environ[name] = value
    return value


def receive_hf_token(handle):
    if not handle:
        return
    from qorgpt.hf_transfer import receive
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "PyNaCl>=1.5,<2", "kagglehub>=0.3.12"], check=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        print("HF Hub: проверяю доступные библиотеки для передачи токена.", flush=True)
    receive(handle)


def setup_hf_auth():
    """Load credentials inside Kaggle before starting any dataset workers."""
    token = (secret("HF_TOKEN") or "").strip()
    if not token:
        os.environ.pop("HF_TOKEN", None)
        print("HF Hub: HF_TOKEN недоступен. Подключите его в Kaggle Secrets для этого ядра.", flush=True)
        return

    os.environ["HF_TOKEN"] = token
    from huggingface_hub import whoami
    try:
        whoami(token=token)
    except Exception as exc:
        # Never log the exception or response body. A transient failure should
        # not disable auth or prevent a checkpoint from resuming.
        if getattr(getattr(exc, "response", None), "status_code", None) == 401:
            os.environ.pop("HF_TOKEN", None)
            print("HF Hub: HF_TOKEN отклонён (401). Продолжаем без него.", flush=True)
        else:
            print("HF Hub: проверка не удалась. Продолжаем с HF_TOKEN.", flush=True)
    else:
        print("HF Hub: авторизация подтверждена.", flush=True)


def setup_kaggle_auth(upload_path=None):
    """Необязательна для обучения; нужна только для Kaggle API."""
    works = lambda: subprocess.run(["kaggle", "datasets", "list", "-p", "1"],
                                   capture_output=True).returncode == 0
    if shutil.which("kaggle") and works():
        print("Kaggle API: уже авторизован")
        return True
    raw = Path(upload_path).read_text() if upload_path else secret("KAGGLE_JSON")
    if not raw:
        print("Kaggle API не настроен (для обучения не требуется)")
        return False
    data = json.loads(raw)
    if not {"username", "key"} <= data.keys():
        raise ValueError("kaggle.json должен содержать username и key")
    target = Path.home() / ".kaggle" / "kaggle.json"
    target.parent.mkdir(mode=0o700, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.chmod(target, 0o600)
    ok = bool(shutil.which("kaggle")) and works()
    print("Kaggle API:", "OK" if ok else "проверка не прошла")
    return ok


def gpu_count():
    import torch
    n = torch.cuda.device_count()
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU{i}: {p.name}, {p.total_memory / 2**30:.1f} GiB")
    if n == 0:
        raise RuntimeError("GPU не найдена: Settings → Accelerator → GPU T4 x2")
    if n == 1:
        print("ВНИМАНИЕ: одна GPU, DDP не используется")
    return n


def restore_previous():
    """Копирует work/ из Output прошлой сессии, подключённого как Input."""
    w = work_dir()
    if any((w / p).exists() for p in ("tokenizer", "checkpoints", "data")):
        return
    found = sorted(Path("/kaggle/input").glob("**/qorgpt_work.marker"),
                   key=lambda p: p.stat().st_mtime)
    if found:
        print("Восстанавливаю из", found[-1].parent)
        shutil.copytree(found[-1].parent, w, dirs_exist_ok=True)


def require_checkpoint():
    """A continuation must never fall back to a fresh tokenizer or random weights."""
    from qorgpt.checkpoint import verify
    w = work_dir()
    if not all((w / "tokenizer" / f).is_file() for f in ("tokenizer.model", "tokenizer_config.json")):
        raise RuntimeError("В Output предыдущей сессии нет tokenizer.model. Проверьте session и previous.")
    pre = w / "checkpoints/pretraining"
    if verify(pre / "final.pt"):
        return
    if not any(verify(pre / name) for name in ("last.pt", "last.prev.pt")):
        raise RuntimeError("В Output нет целого checkpoint pretraining. Запуск с нуля отменён.")
    if not (w / "data/pretrain/summary.json").is_file():
        raise RuntimeError("Не найден подготовленный корпус предыдущей сессии.")


def worker_env(script):
    env = os.environ.copy()
    if script not in ("train_tokenizer.py", "prepare_data.py", "benchmark.py"):
        env.pop("HF_TOKEN", None)
    return env


def run_script(name, *args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args], check=True, cwd=ROOT,
                   env=worker_env(name))
    (work_dir() / "qorgpt_work.marker").touch()


def benchmark_before_deadline(session_hours):
    """CPU benchmarks must leave time for Kaggle to persist TPU outputs."""
    left = session_hours * 3600 - (time.time() - SESSION_START)
    if left > 0:
        try:
            subprocess.run([sys.executable, str(ROOT / "scripts/benchmark.py")],
                           check=True, cwd=ROOT, timeout=left)
            return
        except subprocess.TimeoutExpired:
            pass
    message = "TPU session deadline reached. Run command=benchmark on GPU after publication."
    print(message, flush=True)
    (work_dir() / "dist/benchmarks.json").write_text(json.dumps({"error": message}))


def train(stage, session_hours=11.0, accelerator="gpu"):
    """torchrun на всех GPU; OOM -> micro_batch/2; сбой DDP -> одна GPU."""
    w = work_dir()
    (w / "qorgpt_work.marker").touch()
    script = ROOT / "scripts" / ("pretrain.py" if stage == "pretraining" else "sft.py")
    if accelerator == "tpu":
        script = ROOT / "scripts/train_tpu.py"
        gpus, micro = 0, 2
    elif accelerator == "gpu":
        gpus, micro = gpu_count(), 8
    else:
        raise ValueError(f"Unknown accelerator: {accelerator}")
    while True:
        left = session_hours * 3600 - (time.time() - SESSION_START)
        if left < 300:
            print("Время сессии на исходе. Save Version, затем подключите Output как Input.")
            return False
        (w / "status.json").unlink(missing_ok=True)
        cmd = [sys.executable]
        if gpus > 1:
            cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}"]
        cmd += [str(script), "--max-seconds", str(left), "--micro-batch", str(micro)]
        if accelerator == "tpu":
            cmd += ["--stage", stage]
        proc = subprocess.Popen(cmd, cwd=ROOT, env=worker_env(script.name))
        try:
            code = proc.wait()
        except KeyboardInterrupt:  # Stop в ноутбуке: даём сохранить checkpoint
            proc.send_signal(2)
            proc.wait(timeout=120)
            raise
        state = (read_json(w / "status.json") or {}).get("state")
        if code == 0 and state == "completed":
            return True
        if state == "interrupted":
            print(f"{stage}: сохранён checkpoint. Запустите снова для продолжения.")
            return False
        if state == "oom" and micro > 1:
            micro //= 2
            print(f"OOM: повтор с micro_batch={micro} (accumulation увеличится)")
            continue
        if state == "ddp_failed" and gpus > 1:
            print("ВНИМАНИЕ: DDP недоступен, переключаюсь на одну GPU")
            gpus = 1
            continue
        raise RuntimeError(f"{stage} завершился с кодом {code}, state={state}. См. лог выше.")
