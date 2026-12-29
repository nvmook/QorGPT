#!/usr/bin/env python3
"""Authenticated encryption for checkpoint archives stored as Actions artifacts."""
import argparse
import hashlib
import os
from pathlib import Path

MAGIC = b"QORGPT-RESUME-AESGCM-v1\0"


def _cipher():
    secret = os.environ.get("RESUME_ENCRYPTION_KEY", "")
    if len(secret) < 16:
        raise SystemExit("RESUME_ENCRYPTION_KEY is missing or too short (minimum 16 characters)")
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    except ImportError as exc:
        raise SystemExit("Install cryptography: python -m pip install cryptography") from exc
    key = hashlib.sha256(secret.encode("utf-8")).digest()
    return AESGCM(key)


def encrypt(source, destination):
    source, destination = Path(source), Path(destination)
    if not source.is_file():
        raise FileNotFoundError(source)
    nonce = os.urandom(12)
    encrypted = _cipher().encrypt(nonce, source.read_bytes(), MAGIC)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(MAGIC + nonce + encrypted)
    return destination


def decrypt(source, destination):
    source, destination = Path(source), Path(destination)
    raw = source.read_bytes()
    if not raw.startswith(MAGIC) or len(raw) < len(MAGIC) + 12 + 16:
        raise RuntimeError("Not a valid encrypted QorGPT resume archive")
    nonce = raw[len(MAGIC):len(MAGIC) + 12]
    plain = _cipher().decrypt(nonce, raw[len(MAGIC) + 12:], MAGIC)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(plain)
    return destination


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("encrypt", "decrypt"))
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    result = encrypt(args.source, args.destination) if args.action == "encrypt" else decrypt(args.source, args.destination)
    print(f"{args.action}: {result} ({result.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
