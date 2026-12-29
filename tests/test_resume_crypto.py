import pytest

from scripts.resume_crypto import decrypt, encrypt


def test_resume_crypto_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("RESUME_ENCRYPTION_KEY", "a-long-test-secret-key-for-qorgpt")
    source = tmp_path / "resume.tar.gz"
    source.write_bytes(b"checkpoint plus optimizer state")
    encrypted = encrypt(source, tmp_path / "resume.enc")
    assert encrypted.read_bytes() != source.read_bytes()
    restored = decrypt(encrypted, tmp_path / "restored.tar.gz")
    assert restored.read_bytes() == source.read_bytes()


def test_resume_crypto_rejects_wrong_key(tmp_path, monkeypatch):
    monkeypatch.setenv("RESUME_ENCRYPTION_KEY", "a-long-test-secret-key-for-qorgpt")
    source = tmp_path / "resume.tar.gz"
    source.write_bytes(b"secret checkpoint")
    encrypted = encrypt(source, tmp_path / "resume.enc")
    monkeypatch.setenv("RESUME_ENCRYPTION_KEY", "different-test-secret-key-for-qorgpt")
    with pytest.raises(Exception):
        decrypt(encrypted, tmp_path / "restored.tar.gz")


def test_resume_crypto_rejects_short_key(tmp_path, monkeypatch):
    monkeypatch.setenv("RESUME_ENCRYPTION_KEY", "a-long-test-secret-key-for-qorgpt")
    source = tmp_path / "resume.tar.gz"
    source.write_bytes(b"a valid archive payload")
    encrypted = encrypt(source, tmp_path / "resume.enc")
    monkeypatch.setenv("RESUME_ENCRYPTION_KEY", "short")
    with pytest.raises(SystemExit, match="too short"):
        decrypt(encrypted, tmp_path / "out.tar.gz")
