#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qorgpt.export import export_weights

argparse.ArgumentParser(description=".pt + .safetensors").parse_args()
print(export_weights())
