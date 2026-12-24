"""Атомарные checkpoints с SHA256 и резервной копией."""
import os, random
from pathlib import Path

import numpy as np
import torch

from .utils import sha256_file


def rng_state():
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state()
    return s


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"].cpu())
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state(s["cuda"].cpu())


def _side(p):
    return Path(str(p) + ".sha256")


def save(obj, path, keep_previous=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    digest = sha256_file(tmp)
    if keep_previous and path.exists() and _side(path).exists():
        prev = path.with_suffix(".prev.pt")
        os.replace(path, prev)
        os.replace(_side(path), _side(prev))
    os.replace(tmp, path)
    _side(path).write_text(digest)


def verify(path):
    path = Path(path)
    return path.exists() and _side(path).exists() and sha256_file(path) == _side(path).read_text().strip()


def load(path, map_location="cpu"):
    """Возвращает None, если checkpoint ещё нет; ошибка, если есть только повреждённые."""
    path = Path(path)
    cands = [path, path.with_suffix(".prev.pt")]
    for p in cands:
        if verify(p):
            if p != path:
                print(f"ВНИМАНИЕ: {path.name} повреждён/отсутствует, беру {p.name}", flush=True)
            return torch.load(p, map_location=map_location, weights_only=False)
    if any(p.exists() for p in cands):
        raise RuntimeError(f"checkpoint {path} повреждён (SHA256). Обучение не начинается заново молча.")
    return None
