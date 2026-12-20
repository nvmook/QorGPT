"""Сборка датасета QorGPT 1 Luna: QorBPE (2048) + pretrain tokens.bin + anti-template SFT jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qorgpt.data import build_pretrain_dataset
from qorgpt.model import MODEL_PRESETS


def main() -> None:
    ap = argparse.ArgumentParser(description="Собрать корпус QorGPT (1 Luna / 2 Eclipse / 350M).")
    ap.add_argument("--preset", default="1-luna", choices=sorted(MODEL_PRESETS))
    ap.add_argument("--out-dir", default="data/1luna")
    ap.add_argument("--target-tokens", type=int, default=100_000_000)
    ap.add_argument("--vocab", type=int, default=0, help="0 = размер словаря из пресета")
    ap.add_argument("--sft-conversations", type=int, default=65_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    vocab = args.vocab or int(MODEL_PRESETS[args.preset]["vocab"])
    meta = build_pretrain_dataset(
        out_dir=Path(args.out_dir),
        target_tokens=args.target_tokens,
        vocab_size=vocab,
        sft_conversations=args.sft_conversations,
        seed=args.seed,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
