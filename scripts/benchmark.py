#!/usr/bin/env python3
import argparse, subprocess, sys, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qorgpt.benchmarks import markdown_table, run_benchmarks
from qorgpt.utils import load_config, work_dir, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, help="примеров на задачу (по умолчанию все)")
limit = ap.parse_args().limit
smoke = load_config()["smoke"]
limit = limit or (20 if smoke else None)
w = work_dir()
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    str(ROOT / "requirements-bench.txt")], check=True)
    from qorgpt.evaluation import load_model
    from qorgpt.tokenizer import Tokenizer
    model, _ = load_model(w / "checkpoints" / "sft" / "final.pt")
    report = {"tasks": run_benchmarks(model, Tokenizer(w / "tokenizer" / "tokenizer.model"), limit),
              "limit": limit}
except Exception as e:
    traceback.print_exc()
    if smoke:  # в пробном прогоне ошибка должна быть видна
        raise
    report = {"error": f"{type(e).__name__}: {e}"[:300]}
write_json(w / "dist" / "benchmarks.json", report)
print(markdown_table(report))
