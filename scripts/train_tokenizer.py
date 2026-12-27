#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qorgpt.dataset import doc_text, iter_local, iter_rows, pretrain_doc, to_messages
from qorgpt.tokenizer import Tokenizer, train_tokenizer
from qorgpt.utils import load_config, log, work_dir

cfg = load_config()
argparse.ArgumentParser(description="SentencePiece BPE").parse_args()
out = work_dir() / "tokenizer"
if (out / "tokenizer_config.json").exists():
    log("tokenizer уже есть")
else:
    t = cfg["tokenizer"]
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / "corpus.txt"
    with open(corpus, "w", encoding="utf-8") as f:
        def write(text):
            for line in text.split("\n"):
                if line.strip():
                    f.write(line[:2000] + "\n")
        for src in cfg["pretraining"]["data"]["sources"]:
            n = 0
            for row in iter_rows(src["path"], src.get("config")):
                doc = pretrain_doc(src, row, cfg["pretraining"]["data"])
                if doc:
                    write(doc_text(doc))
                    n += 1
                if n >= int(t["docs_per_source"] * src["share"] * 2):
                    break
        for src in cfg["sft"]["data"]["sources"]:
            if src.get("format") == "oasst":  # individual nodes, reconstructed at SFT only
                continue
            local = src.get("local")  # свои примеры читаются целиком из data/mini
            rows = iter_local(local) if local else iter_rows(src["path"], src.get("config"), src.get("file"))
            for i, row in enumerate(rows):
                if not local and i >= t["docs_per_source"] // 4:
                    break
                for m in to_messages(row) or []:
                    write(m["content"])
    train_tokenizer(corpus, out, cfg["model"]["vocab_size"], t["character_coverage"],
                    t["max_sentences"], hard_limit=not cfg["smoke"])
    corpus.unlink()
tok = Tokenizer(out / "tokenizer.model")
if tok.vocab_size != cfg["model"]["vocab_size"]:
    raise SystemExit(f"получен vocab {tok.vocab_size}, нужен {cfg['model']['vocab_size']}: мало текста")
for s in ["Привет! Как дела? Ёжик, 2026.", "Hello, world! def f(x):\n    return x**2"]:
    back = tok.decode(tok.encode(s))
    log(repr(s), "->", len(tok.encode(s)), "токенов, roundtrip:", back == s)
    if back != s:
        raise SystemExit("encode/decode не совпадают")
