#!/usr/bin/env python3
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from qorgpt.generation import generate
from qorgpt.tokenizer import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="файл .pt из релиза")
ap.add_argument("--tokenizer", default="tokenizer.model")
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--system", default="Ты полезный ассистент.")
a = ap.parse_args()
tok = Tokenizer(a.tokenizer)
# файл из релиза не имеет .sha256-соседа: сверьте его с manifest.json до запуска
data = torch.load(a.model, map_location="cpu", weights_only=True)
from qorgpt.model import Luna
model = Luna(data["config"]["model"])
model.load_state_dict(data["model"])
model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
history = [{"role": "system", "content": a.system}]
while True:
    try:
        q = input("> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    history.append({"role": "user", "content": q})
    while len(tok.chat_prompt(history)) > model.cfg["max_seq_len"] - 200 and len(history) > 2:
        del history[1:3]
    new = generate(model, tok.chat_prompt(history), 200, (tok.eos_id, tok.im_end), a.temperature)
    history.append({"role": "assistant", "content": tok.decode(new)})
    print(history[-1]["content"])
