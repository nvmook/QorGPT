"""Локальный чат с QorGPT 1 Luna: `python chat.py --ckpt path/to/release`."""

from __future__ import annotations

import argparse
import os
import sys

from qorgpt.infer import load_checkpoint, reply_once, run_cli_chat


def main() -> None:
    ap = argparse.ArgumentParser(description="Чат с QorGPT (1 Luna) из checkpoint-папки.")
    ap.add_argument("--ckpt", required=True, help="Папка с model.pt/best_model.pt и bpe.json")
    ap.add_argument("--prompt", default="", help="Один вопрос (без интерактива)")
    ap.add_argument("--temp", type=float, default=0.65)
    ap.add_argument("--min-p", type=float, default=0.08)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--greedy", action="store_true")
    args = ap.parse_args()

    if os.name == "nt":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stdin.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if args.prompt:
        tok, model, _ = load_checkpoint(args.ckpt)
        print(reply_once(tok, model, args.prompt, max_new=args.max_new, temp=args.temp,
                         min_p=args.min_p, greedy=args.greedy))
    else:
        run_cli_chat(args.ckpt, temp=args.temp, min_p=args.min_p)


if __name__ == "__main__":
    main()
