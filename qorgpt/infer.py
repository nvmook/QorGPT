"""Инференс с KV-Cache и min-p сэмплированием + интерактивный терминальный чат QorGPT (1-Luna).

Сэмплирование `min_p` (отсечение хвоста менее `min_p * p_max`) критически улучшает связность
у микро-моделей масштаба 1M параметров, убирая случайные редкие слоги без зацикливания argmax.
"""

from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys

import torch

from qorgpt.model import QorGPT
from qorgpt.tokenizer import QorBPE


def load_checkpoint(ckpt_dir: str | Path, device: str | None = None) -> tuple[QorBPE, QorGPT, dict]:
    ckpt_dir = Path(ckpt_dir)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tok_path = ckpt_dir / "bpe.json"
    pt_path = ckpt_dir / "best_model.pt" if (ckpt_dir / "best_model.pt").is_file() else (ckpt_dir / "model.pt")
    if not tok_path.is_file() or not pt_path.is_file():
        raise FileNotFoundError(f"Не найдены {tok_path} и {pt_path}")

    tok = QorBPE.load(tok_path)
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    model = QorGPT.from_checkpoint(ck, dropout=0.0).to(device).eval()
    return tok, model, ck


def sample_next_token(
    logits: torch.Tensor,
    recent_ids: list[int] | tuple[int, ...] = (),
    temp: float = 0.65,
    min_p: float = 0.08,
    top_k: int = 40,
    top_p: float = 0.90,
    freq_penalty: float = 0.45,
    presence_penalty: float = 0.25,
    greedy: bool = False,
    ban_ids: tuple[int | None, ...] = (),
) -> int:
    logits = logits.float().clone()
    for bid in ban_ids:
        if bid is not None and 0 <= bid < logits.numel():
            logits[bid] = -float("inf")

    if greedy or temp <= 0.01:
        return int(logits.argmax())

    if recent_ids and (freq_penalty > 0 or presence_penalty > 0):
        for tid, cnt in Counter(recent_ids).items():
            logits[tid] -= presence_penalty + freq_penalty * cnt

    logits = logits / max(temp, 0.02)

    if min_p and 0.0 < min_p < 1.0:
        probs_raw = torch.softmax(logits, dim=-1)
        p_max = probs_raw.max()
        logits[probs_raw < (min_p * p_max)] = -float("inf")

    if top_k and top_k > 0:
        k = min(int(top_k), logits.numel())
        vals, _ = torch.topk(logits, k)
        logits[logits < vals[-1]] = -float("inf")

    if top_p and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        cutoff = cumprobs > top_p
        cutoff[..., 1:] = cutoff[..., :-1].clone()
        cutoff[..., 0] = False
        sorted_logits[cutoff] = -float("inf")
        logits.scatter_(0, sorted_idx, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, 1))


@torch.no_grad()
def generate_ids(
    tok: QorBPE,
    model: QorGPT,
    prompt_ids: list[int],
    max_new: int = 128,
    temp: float = 0.65,
    min_p: float = 0.08,
    top_k: int = 40,
    top_p: float = 0.90,
    freq_penalty: float = 0.45,
    presence_penalty: float = 0.25,
    window: int = 72,
    greedy: bool = False,
):
    device = next(model.parameters()).device
    ids = list(prompt_ids) if prompt_ids else [tok.bos_id]
    priority_bans = (tok.pad_id, tok.unk_id, tok.bos_id, tok.assistant_id)
    ban_ids = tuple(priority_bans) + tuple(sorted(tok.banned_ids))
    stop_ids = tok.stop_token_ids()

    kv_cache = None
    prefilled = False

    for _ in range(max_new):
        cached_len = kv_cache[0][0].size(2) if (kv_cache and kv_cache[0] is not None) else 0
        if not prefilled or cached_len >= model.seq_len:
            keep = min(len(ids), max(1, model.seq_len - min(max_new, model.seq_len // 2)))
            if prefilled and cached_len >= model.seq_len:
                keep = min(len(ids), max(1, model.seq_len // 2))
            ctx = torch.tensor([ids[-keep:]], dtype=torch.long, device=device)
            logits_all, kv_cache = model(ctx, kv_cache=None, use_cache=True)
            logits = logits_all[0, -1]
            prefilled = True
        else:
            step_in = torch.tensor([[ids[-1]]], dtype=torch.long, device=device)
            logits_all, kv_cache = model(step_in, kv_cache=kv_cache, use_cache=True)
            logits = logits_all[0, -1]

        nxt = sample_next_token(
            logits,
            recent_ids=ids[-window:] if window else (),
            temp=temp,
            min_p=min_p,
            top_k=top_k,
            top_p=top_p,
            freq_penalty=freq_penalty,
            presence_penalty=presence_penalty,
            greedy=greedy,
            ban_ids=ban_ids,
        )
        if nxt in stop_ids:
            break
        ids.append(nxt)
        yield nxt


@torch.no_grad()
def reply_once(
    tok: QorBPE,
    model: QorGPT,
    user_text: str,
    history: list[tuple[str, str]] | None = None,
    max_new: int = 120,
    temp: float = 0.65,
    min_p: float = 0.08,
    top_k: int = 40,
    top_p: float = 0.90,
    greedy: bool = False,
) -> str:
    cur_ids = tok.encode(f"<user>{user_text}\n<assistant>")
    prefix_ids: list[int] = []
    if history:
        budget = max(24, model.seq_len - min(max_new, model.seq_len // 2) - len(cur_ids))
        kept: list[list[int]] = []
        used = 0
        for pq, pa in reversed(history):
            t_ids = tok.encode(f"<user>{pq}\n<assistant>{pa}<eos>\n")
            if used + len(t_ids) > budget:
                break
            kept.append(t_ids)
            used += len(t_ids)
        prefix_ids = [tid for chunk in reversed(kept) for tid in chunk]

    out_ids: list[int] = []
    for nxt in generate_ids(
        tok,
        model,
        prefix_ids + cur_ids,
        max_new=max_new,
        temp=temp,
        min_p=min_p,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
    ):
        out_ids.append(nxt)
        partial = tok.decode(out_ids, skip_special=True)
        if "<user>" in partial:
            break

    return tok.decode(out_ids, skip_special=True).split("<user>")[0].strip()


def run_cli_chat(ckpt_dir: str | Path, temp: float = 0.65, min_p: float = 0.08) -> None:
    if os.name == "nt":
        os.system("chcp 65001 > nul")
    tok, model, ck = load_checkpoint(ckpt_dir)
    device = next(model.parameters()).device
    print(f"\n=== QorGPT · {model.codename} ({model.count_params():,} params | {device} | step {ck.get('step', '?')}) ===")
    print("Команды: /new — сбросить историю, /quit — выход\n")

    history: list[tuple[str, str]] = []
    while True:
        try:
            q = input("Ты: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/q", "/exit"):
            break
        if q == "/new":
            history.clear()
            print("[история очищена]")
            continue

        sys.stdout.write("Luna: ")
        sys.stdout.flush()
        ans = reply_once(tok, model, q, history=history, temp=temp, min_p=min_p)
        print(ans)
        if ans:
            history.append((q, ans))


def main():
    ap = argparse.ArgumentParser(description="Интерактивный чат и генерация QorGPT (1-Luna).")
    ap.add_argument("--ckpt", required=True, help="Папка с model.pt (или best_model.pt) и bpe.json")
    ap.add_argument("--prompt", default="", help="Одиночный запрос (если не указан — интерактивный чат)")
    ap.add_argument("--temp", type=float, default=0.65)
    ap.add_argument("--min-p", type=float, default=0.08)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--greedy", action="store_true")
    args = ap.parse_args()

    if args.prompt:
        tok, model, _ = load_checkpoint(args.ckpt)
        print(reply_once(tok, model, args.prompt, max_new=args.max_new, temp=args.temp, min_p=args.min_p, greedy=args.greedy))
    else:
        run_cli_chat(args.ckpt, temp=args.temp, min_p=args.min_p)


if __name__ == "__main__":
    main()
