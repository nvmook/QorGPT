#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qorgpt.training import run

ap = argparse.ArgumentParser()
ap.add_argument("--max-seconds", type=float, default=0, help="сохранить и выйти по времени")
ap.add_argument("--micro-batch", type=int, default=0)
a = ap.parse_args()
run("pretraining", a.max_seconds, a.micro_batch)
