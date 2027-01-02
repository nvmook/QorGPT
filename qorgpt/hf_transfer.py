"""One private, encrypted HF handoff per Kaggle kernel version."""
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import time


def new_handle(owner):
    return f"{owner}/qorgpt-handoff-{secrets.token_hex(16)}"


def _logs(ref, seconds=15):
    # The unversioned log can belong to a different run. Never echo log contents.
    try:
        proc = subprocess.run(["kaggle", "kernels", "logs", "-f", ref],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=seconds)
        data = proc.stdout
    except subprocess.TimeoutExpired as exc:
        data = exc.stdout
    return (data or b"").decode("utf-8", errors="replace")


def _wait_key(ref, handle, kaggle, deadline):
    pattern = re.compile(r"QORGPT_HF_KEY " + re.escape(handle) + r" ([0-9a-f]{64})\b")
    running_since = None
    previous = None
    while time.monotonic() < deadline:
        code, status = kaggle("kernels", "status", ref)
        # Only log known state names, never the handoff or raw CLI/log data.
        match = re.search(r"\b(queued|running|complete|error|cancelled|canceled)\b", status, re.I)
        state = "STATUS_UNAVAILABLE" if code else (match[1].upper() if match else "UNKNOWN")
        if state != previous:
            print(f"[Kaggle] {ref} · {state} (HF Hub)", flush=True)
            previous = state
        if not code and "queued" in status.lower():
            time.sleep(20)
            continue
        if not code and "running" not in status.lower():
            return None
        running_since = running_since or time.monotonic()
        if time.monotonic() - running_since > 900:
            return None
        match = pattern.search(_logs(ref))
        if match:
            return bytes.fromhex(match.group(1))
        time.sleep(5)
    return None


def send(handle, kernel, push_output, token, kaggle, deadline):
    """Actions side. Bind the recipient to this push, never to the latest version."""
    from nacl.public import PublicKey, SealedBox

    version = re.search(r"Kernel version (\d+) successfully pushed", push_output)
    if not version or not re.fullmatch(re.escape(kernel.split("/")[0]) + r"/qorgpt-handoff-[0-9a-f]{32}", handle):
        return False
    ref = kernel + "/" + version.group(1)
    key = _wait_key(ref, handle, kaggle, deadline)
    if key is None:
        return False
    sealed = SealedBox(PublicKey(key)).encrypt(token.encode())
    with tempfile.TemporaryDirectory() as folder:
        meta = {"id": handle, "title": handle.split("/")[1],
                "licenses": [{"name": "unknown"}], "isPrivate": True}
        Path(folder, "dataset-metadata.json").write_text(json.dumps(meta))
        Path(folder, "envelope.bin").write_bytes(sealed)
        # datasets create is private by default. Never update an existing dataset.
        code, message = kaggle("datasets", "create", "-p", folder)
    if code or "private dataset is being created" not in message.lower():
        return False
    try:
        until = time.monotonic() + 210
        while time.monotonic() < until:
            if f"QORGPT_HF_RECEIVED {handle}" in _logs(ref):
                return True
            time.sleep(5)
        return False
    finally:
        code, _ = kaggle("datasets", "delete", "-y", handle)
        if code:
            print(f"HF Hub: не удалось удалить временный зашифрованный датасет {handle}", flush=True)


def receive(handle):
    """Kaggle side. Only the public key and a receipt appear in the session log."""
    if not handle:
        return
    try:
        import kagglehub
        from nacl.public import PrivateKey, SealedBox

        key = PrivateKey.generate()
        print(f"QORGPT_HF_KEY {handle} {bytes(key.public_key).hex()}", flush=True)
        until = time.monotonic() + 180
        while time.monotonic() < until:
            time.sleep(10)
            try:
                folder = kagglehub.dataset_download(handle)
                sealed = Path(folder, "envelope.bin").read_bytes()
            except Exception:
                continue  # the private dataset may still be processing
            token = SealedBox(key).decrypt(sealed).decode().strip()
            if token:
                os.environ["HF_TOKEN"] = token
                print(f"QORGPT_HF_RECEIVED {handle}", flush=True)
                return
            break
    except Exception:
        # Never log exception bodies or untrusted credential contents.
        pass
    print("HF Hub: передача из GitHub не удалась. Проверяю Kaggle Secrets.", flush=True)
