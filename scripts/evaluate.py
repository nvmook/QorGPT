#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qorgpt.evaluation import evaluate

argparse.ArgumentParser().parse_args()
out = evaluate()
for r in out["generations"]:
    print(f"[{r['kind']}] {r['prompt']}\n{r['answer']}\n")
