#!/usr/bin/env python3
"""Remote entry point executed inside a Colab GPU (T4) or TPU v5e-1 runtime."""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

CONFIG_PATH = Path("/content/qorgpt_job.json")
CODE_ARCHIVE = Path("/content/qorgpt_code.tar.gz")
RESUME_ARCHIVE = Path("/content/qorgpt_resume.tar.gz")
WORK_ROOT = Path("/content")
RESULT_PATH = Path("/content/qorgpt_result.json")


def run(cmd, **kwargs):
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kwargs)


def main():
    cfg = json.loads(CONFIG_PATH.read_text())
    result = {"complete": False, "state": "error", "error": None}
    started = time.monotonic()
    work = WORK_ROOT / ("luna_smoke" if cfg["mode"] == "smoke" else "luna")
    code = WORK_ROOT / "QorGPT"
    gpu = cfg.get("accelerator", "tpu") == "gpu"
    try:
        if gpu:
            # CUDA-сборка torch уже есть в образе Colab; без GPU не учим на CPU.
            run([sys.executable, "-c", "import torch; assert torch.cuda.is_available(), 'нет GPU'; "
                 "print(torch.cuda.get_device_name(0))"])
        else:
            # TorchTPU's official install pairs CPU PyTorch with the TPU backend.
            run([sys.executable, "-m", "pip", "install", "-q", "torch",
                 "--index-url", "https://download.pytorch.org/whl/cpu"])
            run([sys.executable, "-m", "pip", "install", "-q", "torch_tpu",
                 "--extra-index-url", "https://download.pytorch.org/whl/cpu"])
        run([sys.executable, "-m", "pip", "install", "-q", "-r", "/content/requirements-colab.txt"])

        if code.exists():
            shutil.rmtree(code)
        code.mkdir(parents=True)
        with tarfile.open(CODE_ARCHIVE, "r:gz") as archive:
            archive.extractall(code)
        sys.path.insert(0, str(code))
        os.environ.update(
            QORGPT_WORK=str(work),
            QORGPT_SMOKE="1" if cfg["mode"] == "smoke" else "0",
            QORGPT_MODEL_NAME=cfg["model"],
            QORGPT_MODEL_VERSION=cfg["version"],
            HF_HOME="/content/hf-cache",
        )
        if cfg.get("hf_token"):
            os.environ["HF_TOKEN"] = cfg["hf_token"]

        from qorgpt.transfer import safe_extract_work, pack_work
        if cfg.get("resume"):
            if not RESUME_ARCHIVE.is_file():
                raise RuntimeError("Resume requested, but qorgpt_resume.tar.gz was not uploaded")
            safe_extract_work(RESUME_ARCHIVE, WORK_ROOT)
            if not work.exists():
                raise RuntimeError(f"Resume archive did not contain {work.name}/")
            (work / "qorgpt_work.marker").touch()
            from qorgpt.checkpoint import verify
            pre = work / "checkpoints" / "pretraining"
            if not (verify(pre / "final.pt") or verify(pre / "last.pt") or verify(pre / "last.prev.pt")):
                raise RuntimeError("The imported work directory has no valid pretraining checkpoint")

        work.mkdir(parents=True, exist_ok=True)
        (work / "qorgpt_work.marker").touch()

        def script(name, *args):
            run([sys.executable, code / "scripts" / name, *args], cwd=code)

        if not (work / "tokenizer" / "tokenizer_config.json").exists():
            script("train_tokenizer.py")
        if not (work / "data" / "pretrain" / "summary.json").exists():
            script("prepare_data.py", "--stage", "pretraining")

        def train(stage, seconds):
            if gpu:
                # micro_batch берётся из config (8), как на Kaggle T4.
                script("pretrain.py" if stage == "pretraining" else "sft.py",
                       "--max-seconds", int(seconds))
            else:
                script("train_tpu_colab.py", "--stage", stage, "--max-seconds", int(seconds),
                       "--micro-batch", int(cfg.get("micro_batch", 2)))

        # One Colab allocation gets a bounded work window so Actions can collect
        # its checkpoint bundle before the job timeout.
        budget = float(cfg.get("session_hours", 4.6)) * 3600
        left = max(0, budget - (time.monotonic() - started))
        if not (work / "checkpoints" / "pretraining" / "final.pt").exists():
            if left < 300:
                raise RuntimeError("Not enough runtime remains to start pretraining safely")
            train("pretraining", left)
        from qorgpt.utils import read_json
        state = read_json(work / "status.json", {}) or {}
        pre_done = (work / "checkpoints" / "pretraining" / "final.pt").exists() and state.get("state") == "completed"
        if (work / "checkpoints" / "pretraining" / "final.pt").exists():
            pre_done = True
        if not pre_done:
            result.update(state="continue", error=None)
        else:
            if not (work / "data" / "sft" / "summary.json").exists():
                script("prepare_data.py", "--stage", "sft")
            left = max(0, budget - (time.monotonic() - started))
            if not (work / "checkpoints" / "sft" / "final.pt").exists() and left >= 300:
                train("sft", left)
            state = read_json(work / "status.json", {}) or {}
            sft_done = (work / "checkpoints" / "sft" / "final.pt").exists()
            if sft_done:
                script("evaluate.py")
                script("export_pt.py")
                script("export_gguf.py")
                script("benchmark.py")
                result.update(state="done", complete=True, error=None)
            else:
                result.update(state="continue", error=None)

    except BaseException as exc:
        result.update(state="error", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        if work.exists():
            try:
                from qorgpt.transfer import pack_work
                pack_work(work, RESUME_ARCHIVE)
            except Exception:
                traceback.print_exc()
        RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print("RESULT", json.dumps(result, ensure_ascii=False), flush=True)
    if result["state"] == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
