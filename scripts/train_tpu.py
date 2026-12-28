#!/usr/bin/env python3
"""Single-host Kaggle TPU v5e-8. One PJRT process per chip, no CPU fallback."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def worker(index, args):
    import torch_xla
    import torch_xla.runtime as xr
    from qorgpt.training import run

    device = torch_xla.device()
    rank, world = xr.global_ordinal(), xr.world_size()
    if xr.device_type() != "TPU" or world != 8:
        raise RuntimeError(f"Expected TPU v5e-8, got {xr.device_type()} x {world}")
    os.environ["RANK"] = str(rank)
    run(args.stage, args.max_seconds, args.micro_batch, replica=(rank, world, device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("pretraining", "sft"), required=True)
    parser.add_argument("--max-seconds", type=float, default=0)
    parser.add_argument("--micro-batch", type=int, default=2)
    args = parser.parse_args()
    os.environ["PJRT_DEVICE"] = "TPU"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch_xla
    torch_xla.launch(worker, args=(args,))
