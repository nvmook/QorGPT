import tarfile
from pathlib import Path

import pytest

from qorgpt.runners import validate_selection
from qorgpt.transfer import pack_work, safe_extract_work


def test_provider_selector_rules():
    assert validate_selection("kaggle", "tpu", "v5e-8", "kaggle", 3)
    assert validate_selection("kaggle", "gpu", "v5e-1", "colab", 3, has_resume_bundle=True)
    assert validate_selection("colab", "tpu", "v5e-1", "kaggle", 3)
    assert validate_selection("colab", "tpu", "v5e-1", "colab", 2, has_resume_bundle=True)
    with pytest.raises(ValueError, match="Kaggle TPU"):
        validate_selection("kaggle", "tpu", "v5e-1", "kaggle", 2)
    assert validate_selection("colab", "gpu", "v5e-8", "kaggle", 3)
    with pytest.raises(ValueError, match="Colab TPU"):
        validate_selection("colab", "tpu", "v5e-8", "kaggle", 1)
    with pytest.raises(ValueError, match="resume artifact"):
        validate_selection("colab", "tpu", "v5e-1", "colab", 2)


def test_work_archive_round_trip(tmp_path):
    work = tmp_path / "luna"
    (work / "tokenizer").mkdir(parents=True)
    (work / "tokenizer" / "tokenizer.model").write_bytes(b"tokenizer")
    (work / "checkpoints" / "pretraining").mkdir(parents=True)
    (work / "checkpoints" / "pretraining" / "last.pt").write_bytes(b"checkpoint")
    archive = pack_work(work, tmp_path / "resume.tar.gz")
    target = tmp_path / "restored"
    safe_extract_work(archive, target)
    assert (target / "luna" / "tokenizer" / "tokenizer.model").read_bytes() == b"tokenizer"
    assert (target / "luna" / "checkpoints" / "pretraining" / "last.pt").read_bytes() == b"checkpoint"


def test_work_archive_rejects_path_traversal(tmp_path):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        import io
        info = tarfile.TarInfo("../escape.txt")
        payload = b"nope"
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    with pytest.raises(RuntimeError, match="unsafe path"):
        safe_extract_work(archive, tmp_path / "restore")
    assert not (tmp_path / "escape.txt").exists()
