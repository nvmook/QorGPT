#!/usr/bin/env python3
"""Single-chip TorchTPU launcher for Google Colab TPU v5e-1."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("pretraining", "sft"), required=True)
    parser.add_argument("--max-seconds", type=float, default=0)
    parser.add_argument("--micro-batch", type=int, default=2)
    args = parser.parse_args()

    import torch
    import torch_tpu  # noqa: F401 - registers the "tpu" device backend
    if not torch.amp.autocast_mode.is_autocast_available("tpu"):
        raise RuntimeError("TorchTPU BF16 autocast is unavailable; refusing to run Colab TPU in silent FP32 fallback")
    device = torch.device("tpu")
    torch.set_float32_matmul_precision("medium")
    probe = torch.ones((2, 2), device=device)
    _ = probe @ probe
    print(f"TorchTPU ready: {device}", flush=True)

    from qorgpt.training import run
    run(args.stage, args.max_seconds, args.micro_batch, replica=(0, 1, device))


if __name__ == "__main__":
    main()
