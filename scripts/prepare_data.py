#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qorgpt.dataset import prepare_pretrain, prepare_sft
from qorgpt.tokenizer import Tokenizer
from qorgpt.utils import load_config, log, work_dir

ap = argparse.ArgumentParser()
ap.add_argument("--stage", choices=["pretraining", "sft", "all"], default="all")
a = ap.parse_args()
cfg, w = load_config(), work_dir()
tok = Tokenizer(w / "tokenizer" / "tokenizer.model")
if a.stage in ("pretraining", "all"):
    log(prepare_pretrain(cfg, tok, w / "data" / "pretrain"))
if a.stage in ("sft", "all"):
    log(prepare_sft(cfg, tok, w / "data" / "sft"))
