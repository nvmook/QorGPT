#!/usr/bin/env python3
import argparse, subprocess, sys, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qorgpt.benchmarks import markdown_table, run_benchmarks
from qorgpt.utils import load_config, work_dir, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, help="примеров на задачу (по умолчанию все)")
ap.add_argument("--model", help="файл .pt из релиза (иначе берётся из work/)")
ap.add_argument("--tokenizer", help="tokenizer.model из релиза")
args = ap.parse_args()
limit = args.limit
smoke = load_config()["smoke"]
limit = limit or (20 if smoke else None)
w = work_dir()
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                    str(ROOT / "requirements-bench.txt")], check=True)
    import torch
    from qorgpt.evaluation import load_model
    from qorgpt.model import Luna
    from qorgpt.tokenizer import Tokenizer
    if args.model:
        data = torch.load(args.model, map_location="cpu", weights_only=True)
        model = Luna(data["config"]["model"])
        model.load_state_dict(data["model"])
        model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    else:
        model, _ = load_model(w / "checkpoints" / "sft" / "final.pt")
    tok = Tokenizer(args.tokenizer or w / "tokenizer" / "tokenizer.model")
    tasks, errors = run_benchmarks(model, tok, limit)
    report = {"tasks": tasks, "errors": errors, "limit": limit}
except Exception as e:
    traceback.print_exc()
    report = {"error": f"{type(e).__name__}: {e}"[:300]}
write_json(w / "dist" / "benchmarks.json", report)
print(markdown_table(report))
if smoke and (report.get("errors") or report.get("error")):  # в пробном прогоне ошибка должна быть видна
    raise SystemExit(1)
