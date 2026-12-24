#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qorgpt.export import export_gguf

ap = argparse.ArgumentParser()
ap.add_argument("--tools-dir")
print(export_gguf(ap.parse_args().tools_dir))
