"""Autoregressive generation: temperature, top-k, top-p, repetition penalty, KV cache."""
import torch


def filter_logits(logits, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0, seen=()):
    """logits: 1D. Возвращает отфильтрованные logits."""
    logits = logits.float().clone()
    if repetition_penalty != 1.0 and len(seen):
        idx = torch.tensor(sorted(set(seen)), device=logits.device)
        v = logits[idx]
        logits[idx] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
    if temperature <= 0:
        out = torch.full_like(logits, float("-inf"))
        best = logits.argmax()
        out[best] = logits[best]
        return out
    logits = logits / temperature
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < kth] = float("-inf")
    if top_p < 1.0:
        s, i = torch.sort(logits, descending=True)
        p = torch.softmax(s, -1)
        drop = p.cumsum(-1) - p > top_p   # первый токен всегда остаётся
        logits[i[drop]] = float("-inf")
    return logits


def find_loop(tokens, max_period=64, repeats=4):
    """Период p, если хвост — один и тот же блок из p токенов repeats раз подряд; иначе 0."""
    for p in range(1, max_period + 1):
        if len(tokens) >= p * repeats and all(
                tokens[-p * (k + 1):len(tokens) - p * k] == tokens[-p:] for k in range(1, repeats)):
            return p
    return 0


@torch.inference_mode()
def generate(model, ids, max_new_tokens=128, eos_ids=(), temperature=0.7, top_k=50,
             top_p=0.9, repetition_penalty=1.1, use_cache=True, stop_on_loop=False):
    """Возвращает только новые токены (без EOS)."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    limit = model.cfg["max_seq_len"]
    seq = list(ids)[-(limit - 1):]
    out, cache, inp = [], None, seq
    for _ in range(max_new_tokens):
        if len(seq) >= limit:
            break
        x = torch.tensor([inp], device=device)
        if use_cache:
            logits, cache = model(x, cache=cache, use_cache=True)
        else:
            logits = model(torch.tensor([seq], device=device))
        # A follow-up may need to quote the user or a previous reply verbatim.
        f = filter_logits(logits[0, -1], temperature, top_k, top_p, repetition_penalty, out)
        nxt = int(f.argmax()) if temperature <= 0 else int(torch.multinomial(torch.softmax(f, -1), 1))
        if nxt in eos_ids:
            break
        out.append(nxt)
        seq.append(nxt)
        inp = [nxt]
        if stop_on_loop:
            p = find_loop(out)
            if p:  # оставляем один период и останавливаемся
                del out[-p * 3:]
                break
    model.train(was_training)
    return out
