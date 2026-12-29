"""Exercise the actual sealed box with a local substitute for the Kaggle APIs."""
import base64
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from qorgpt import hf_transfer as handoff
from scripts import kaggle_remote as remote


@pytest.mark.parametrize("repo,accelerator", [(None, "gpu"), (None, "tpu"), ("owner/repo", "gpu")])
def test_generated_scripts_do_not_contain_secret(tmp_path, monkeypatch, repo, accelerator):
    token = "dummy-credential-for-isolation-test"
    handle = handoff.new_handle("owner")
    monkeypatch.setenv("HF_TOKEN", token)
    remote.build_kernel(tmp_path, "owner", "full", 1, "run1", repo, accelerator, hf_handle=handle)
    code = (tmp_path / "train.py").read_text()
    compile(code, "train.py", "exec")
    assert token not in code + (tmp_path / "kernel-metadata.json").read_text()
    assert code.index(f"ks.receive_hf_token('{handle}')") < code.index("ks.setup_hf_auth()")
    archive = base64.b64decode(re.search(r"b64decode\('([^']+)'\)", code).group(1))
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for item in tar:
            if item.isfile():
                assert token.encode() not in tar.extractfile(item).read()


def test_encrypted_delivery_and_cleanup(tmp_path, monkeypatch, capsys):
    pytest.importorskip("nacl.public")
    from nacl.public import PrivateKey

    monkeypatch.delenv("HF_TOKEN", raising=False)
    key = PrivateKey.generate()
    handle = handoff.new_handle("owner")
    token = "fake-access-value"
    kernel = "owner/luna-full-a"
    calls = []

    def cli(*args):
        calls.append(args)
        assert token not in str(args)
        if args[:2] == ("kernels", "status"):
            assert args[2] == kernel + "/37"
            return 0, "running"
        if args[:2] == ("datasets", "create"):
            assert args[2:] == ("-p", args[3])
            path = Path(args[3])
            meta = json.loads((path / "dataset-metadata.json").read_text())
            assert meta["id"] == handle and meta["isPrivate"]
            sealed = (path / "envelope.bin").read_bytes()
            assert token.encode() not in sealed and bytes(key) not in sealed
            (tmp_path / "envelope.bin").write_bytes(sealed)
            handoff.receive(handle)
            return 0, "Your private Dataset is being created."
        assert args == ("datasets", "delete", "-y", handle)
        return 0, "deleted"

    hub = SimpleNamespace(dataset_download=Mock(return_value=str(tmp_path)))
    with patch.dict(sys.modules, {"kagglehub": hub}), patch.object(PrivateKey, "generate", return_value=key), \
            patch.object(handoff.time, "sleep"), patch.object(handoff, "_logs", side_effect=[
                f"QORGPT_HF_KEY {handle} {bytes(key.public_key).hex()}",
                f"QORGPT_HF_RECEIVED {handle}"]) as logs:
        assert handoff.send(handle, kernel, "Kernel version 37 successfully pushed.",
                            token, cli, time.monotonic() + 60)
    assert os.environ["HF_TOKEN"] == token
    assert token not in capsys.readouterr().out
    assert all(c.args[0] == kernel + "/37" for c in logs.call_args_list)
    assert calls[-1] == ("datasets", "delete", "-y", handle)
    hub.dataset_download.assert_called_once_with(handle)


def test_no_version_no_upload():
    pytest.importorskip("nacl.public")
    cli = Mock()
    assert not handoff.send(handoff.new_handle("owner"), "owner/luna", "unversioned",
                            "dummy", cli, time.monotonic() + 60)
    cli.assert_not_called()


def test_no_handoff_without_secret():
    with patch.dict(os.environ, {}, clear=True), patch("builtins.print") as log:
        handoff.receive(None)
        assert "HF_TOKEN" not in os.environ
        log.assert_not_called()


def test_unchanged_dataset_on_create_failure():
    pytest.importorskip("nacl.public")
    from nacl.public import PrivateKey
    handle = handoff.new_handle("owner")
    cli = Mock(return_value=(1, "slug exists"))
    with patch.object(handoff, "_wait_key", return_value=bytes(PrivateKey.generate().public_key)):
        assert not handoff.send(handle, "owner/luna", "Kernel version 1 successfully pushed.",
                                "dummy", cli, time.monotonic() + 60)
    assert cli.call_count == 1
    assert cli.call_args.args[:2] == ("datasets", "create")


def test_cleanup_after_ack_timeout(monkeypatch):
    pytest.importorskip("nacl.public")
    from nacl.public import PrivateKey
    handle = handoff.new_handle("owner")
    cli = Mock(side_effect=[(0, "Your private Dataset is being created."), (0, "deleted")])
    clock = Mock()
    clock.monotonic.side_effect = [0, 211]
    monkeypatch.setattr(handoff, "time", clock)
    with patch.object(handoff, "_wait_key", return_value=bytes(PrivateKey.generate().public_key)):
        assert not handoff.send(handle, "owner/luna", "Kernel version 1 successfully pushed.",
                                "dummy", cli, 300)
    assert cli.call_args.args == ("datasets", "delete", "-y", handle)


@pytest.mark.parametrize("secret", ["", "dummy-value"])
def test_workflow_start(tmp_path, monkeypatch, capsys, secret):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", secret)
    monkeypatch.setattr(sys, "argv", ["kaggle_remote.py", "start", "--mode", "full", "--token", "run1"])
    monkeypatch.setattr(remote, "credentials", lambda: "owner")
    monkeypatch.setattr(remote.time, "sleep", lambda _: None)

    def cli(*args):
        assert "HF_TOKEN" not in os.environ
        if args[:2] == ("kernels", "push"):
            return 0, "Kernel version 4 successfully pushed."
        if args[:2] == ("kernels", "status"):
            return 0, "complete"
        assert args[:2] == ("kernels", "output")
        path = Path(args[-1])
        path.mkdir()
        work = path / "luna"
        work.mkdir()
        (work / "qorgpt_work.marker").touch()
        (work / "checkpoints").mkdir()
        (path / "result.json").write_text(json.dumps({"token": "run1", "complete": False, "error": None}))
        return 0, "downloaded"

    with patch.object(remote, "kaggle", cli), patch.object(handoff, "send", return_value=True) as send:
        remote.main()
        if secret:
            assert send.call_count == 1 and send.call_args.args[3] == secret
            assert secret not in capsys.readouterr().out
        else:
            send.assert_not_called()
            assert "ks.receive_hf_token(None)" in Path("kernel/train.py").read_text()


def test_worker_environment(monkeypatch):
    monkeypatch.syspath_prepend(str(remote.ROOT / "kaggle"))
    import kaggle_setup
    monkeypatch.setenv("HF_TOKEN", "test-token")
    for name in ("prepare_data.py", "train_tokenizer.py", "benchmark.py"):
        assert kaggle_setup.worker_env(name)["HF_TOKEN"] == "test-token"
    for name in ("train_tpu.py", "sft.py", "pretrain.py", "export_gguf.py"):
        assert "HF_TOKEN" not in kaggle_setup.worker_env(name)
