"""Общие функции без зависимости от torch."""
import hashlib, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def work_dir() -> Path:
    p = Path(os.environ.get("QORGPT_WORK", ROOT / "work")).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
    return out


def load_config(smoke=None) -> dict:
    import yaml
    def read(n):
        return yaml.safe_load((ROOT / "configs" / n).read_text(encoding="utf-8"))
    cfg = read("luna_0.1.0.yaml")
    cfg["pretraining"], cfg["sft"] = read("pretraining.yaml"), read("sft.yaml")
    if smoke is None:
        smoke = os.environ.get("QORGPT_SMOKE") == "1"
    if smoke:
        cfg = _merge(cfg, read("smoke.yaml"))
    cfg["smoke"] = smoke
    return cfg


def log(*a):
    if int(os.environ.get("RANK", 0)) == 0:
        print(*a, flush=True)
        sys.stdout.flush()
