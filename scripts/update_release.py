#!/usr/bin/env python3
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qorgpt.github import GitHub, PublishError, update_benchmarks
from qorgpt.utils import model_info, read_json, work_dir

ap = argparse.ArgumentParser(description="обновить бенчмарки в существующем релизе")
ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
a = ap.parse_args()
name, version = model_info()
dist = work_dir() / "dist"
try:
    gh = GitHub(os.environ.get("GITHUB_TOKEN"), a.repo)
    report = read_json(dist / "benchmarks.json") or {}
    print("Обновлён:", update_benchmarks(gh, f"{name.lower()}-v{version}", report, dist / "update"))
except PublishError as e:
    raise SystemExit(f"РЕЛИЗ НЕ ОБНОВЛЁН: {e}")
