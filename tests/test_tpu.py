"""Kaggle routing and optional PyTorch/XLA checkpoint interoperability."""
import importlib.util
import os
from unittest.mock import patch

import numpy as np
import pytest


# Autograd creates its device queues on first backward, including CPU tests.
XLA_TEST = os.getenv("PJRT_DEVICE") == "CPU" and importlib.util.find_spec("torch_xla") is not None
if XLA_TEST:
    import torch_xla
    torch_xla.device()


@pytest.mark.skipif(not XLA_TEST,
                    reason="set PJRT_DEVICE=CPU with torch_xla installed")
def test_resume_on_xla_and_return_to_cpu(tmp_path, monkeypatch):
    import torch
    import torch_xla
    from qorgpt import training as tr
    from qorgpt.utils import load_config

    device = torch_xla.device()
    loader = torch.utils.data.DataLoader

    def synchronous_loader(*args, **kwargs):
        kwargs.update(num_workers=0, persistent_workers=False, prefetch_factor=None)
        return loader(*args, **kwargs)

    monkeypatch.setattr(torch.utils.data, "DataLoader", synchronous_loader)
    cfg = load_config(smoke=True)
    cfg["model"].update(vocab_size=128, dim=32, ffn_dim=64, max_seq_len=16, layers=1)
    cfg["pretraining"]["train"].update(batch=4, log_every=1, eval_every=2)
    cfg["sft"]["train"].update(batch=4, log_every=1)
    pre = tmp_path / "data/pretrain"
    sft = tmp_path / "data/sft"
    pre.mkdir(parents=True)
    sft.mkdir()
    for split in ("train", "val"):
        (np.arange(17 * 12, dtype=np.uint16) % 128).tofile(pre / f"{split}_0.bin")
        lens = np.arange(5, 13)
        ids = np.arange(lens.sum()) % 128
        labels = ids.copy()
        labels[np.cumsum(lens) - lens] = -100
        for key, value in (("len", lens), ("ids", ids), ("labels", labels)):
            np.save(sft / f"{split}_{key}.npy", value)
    with patch.object(tr, "Tokenizer") as tokenizer:
        tokenizer.return_value.vocab_size = 128
        tokenizer.return_value.path = pre / "train_0.bin"

        def train(stage, device, stop_at=None):
            calls = 0

            def check(values, dev, op):
                nonlocal calls
                calls += 1
                return [calls > stop_at, False]

            out = tmp_path / "checkpoints" / stage
            out.mkdir(parents=True, exist_ok=True)
            with patch.object(tr, "reduce_", check if stop_at else tr.reduce_):
                tr._train(stage, cfg, tmp_path, out, tmp_path / "status.json",
                          0, 1, device, 0, 2)
            return tr.ckpt.load(out / "last.pt")

        cpu = torch.device("cpu")
        first = train("pretraining", cpu, 1)
        assert first["step"] == 1
        second = train("pretraining", device, 1)
        assert second["step"] == 2 and second["tokens"] == 128
        assert second["sched"]["last_epoch"] == 2
        assert next(iter(second["opt"]["state"].values()))["step"].item() == 2
        assert all(t.device.type == "cpu" and torch.isfinite(t).all() for t in second["model"].values())
        assert train("pretraining", cpu)["step"] == 3
        assert train("sft", device)["step"] == 2


def test_kernel_handoff(tmp_path, monkeypatch):
    from scripts import kaggle_remote as remote

    monkeypatch.setenv("QORGPT_MODEL_NAME", "Luna")
    monkeypatch.setenv("QORGPT_MODEL_VERSION", "0.4")
    gpu = remote.build_kernel(tmp_path, "user", "full", 2, "tag")
    assert gpu["enable_gpu"] and not gpu["enable_tpu"]
    assert gpu["id"] == "user/luna-0-4-full-b"
    tpu = remote.build_kernel(tmp_path, "user", "full", 3, "tag", accelerator="tpu")
    assert tpu["enable_tpu"] and not tpu["enable_gpu"]
    assert tpu["machine_shape"] == "TpuV5E8"
    assert tpu["id"] == "user/luna-0-4-full-tpu-a"
    assert tpu["kernel_sources"] == [gpu["id"]]
    code = (tmp_path / "train.py").read_text()
    compile(code, "train.py", "exec")
    assert "ACCELERATOR, RESUME = 'tpu', True" in code
    for target in ("gpu", "tpu"):
        nxt = remote.build_kernel(tmp_path, "user", "full", 4, "tag", accelerator=target, previous="tpu")
        assert nxt["kernel_sources"] == [tpu["id"]]

    colab_source = remote.build_kernel(tmp_path, "user", "full", 4, "tag", accelerator="tpu",
                                       previous="tpu", previous_platform="colab",
                                       resume_dataset="user/qorgpt-resume-test")
    assert colab_source["kernel_sources"] == []
    assert colab_source["dataset_sources"] == ["user/qorgpt-resume-test"]
    generated = (tmp_path / "train.py").read_text()
    compile(generated, "train.py", "exec")
    assert "RESUME_DATASET = 'user/qorgpt-resume-test'" in generated


def test_reject_missing_or_corrupt_resume(tmp_path, monkeypatch):
    from scripts import kaggle_remote
    from qorgpt import checkpoint
    monkeypatch.syspath_prepend(str(kaggle_remote.ROOT / "kaggle"))
    import kaggle_setup as ks

    monkeypatch.setenv("QORGPT_WORK", str(tmp_path))
    with pytest.raises(RuntimeError, match="tokenizer"):
        ks.require_checkpoint()
    (tmp_path / "tokenizer").mkdir()
    for name in ("tokenizer.model", "tokenizer_config.json"):
        (tmp_path / "tokenizer" / name).touch()
    (tmp_path / "data/pretrain").mkdir(parents=True)
    (tmp_path / "data/pretrain/summary.json").touch()
    path = tmp_path / "checkpoints/pretraining/last.pt"
    checkpoint.save({"step": 42}, path)
    ks.require_checkpoint()
    path.write_bytes(b"broken")
    with pytest.raises(RuntimeError, match="checkpoint"):
        ks.require_checkpoint()


def test_tpu_launcher_skips_cuda(tmp_path, monkeypatch):
    from scripts import kaggle_remote
    monkeypatch.syspath_prepend(str(kaggle_remote.ROOT / "kaggle"))
    import kaggle_setup as ks

    monkeypatch.setenv("QORGPT_WORK", str(tmp_path))
    with patch.object(ks, "gpu_count", side_effect=AssertionError), patch.object(ks.subprocess, "Popen") as popen:
        popen.return_value.wait.return_value = 0
        with patch.object(ks, "read_json", return_value={"state": "interrupted"}):
            assert not ks.train("sft", accelerator="tpu")
        cmd = popen.call_args.args[0]
        assert cmd[1].endswith("train_tpu.py") and cmd[-2:] == ["--stage", "sft"]
