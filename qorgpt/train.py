"""Двухэтапное обучение QorGPT (`1-Luna` ~1.0M параметров и выше): Pretrain + Anti-Overfit SFT.

Защита от переобучения и шаблонов на масштабе 1 млн параметров:
1. Однопроходный / низкоэпоховый Pretrain по большому пулу уникальных русских токенов (`100M+` токенов = 100× параметров).
2. SFT с маскированием промпта (`ignore_index=-100` на `<user>...\n<assistant>`), `dropout=0.05`,
   `label_smoothing=0.05`, `weight_decay=0.08` и **20% Pretrain Replay** (каждый 5-й батч — чистый связный текст).
3. Выбор `best_model.pt` строго по held-out `val_loss` + ранний стоп (early stopping patience) при росте val_loss.
4. Нативная поддержка `2× Tesla T4` через `torchrun` DDP с аппаратным `float16` (Tensor Cores).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from qorgpt.infer import reply_once
from qorgpt.model import MODEL_PRESETS, QorGPT
from qorgpt.tokenizer import QorBPE

LIVE_SAMPLE_PROMPTS = [
    "Привет! Как у тебя дела?",
    "Кто ты и как тебя зовут?",
    "Чем можно заняться вечером, когда устал?",
    "Почему осенью желтеют листья?",
    "Расскажи очень короткую добрую историю про кота.",
]


def atomic_save(obj: dict, path: Path) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def select_amp(device: str) -> tuple[bool, torch.dtype, bool]:
    if not str(device).startswith("cuda"):
        return False, torch.float32, False
    # На Tesla T4 (sm_75, Turing) принудительно используем аппаратный float16 вместо эмулируемого bfloat16
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        try:
            bf16_ok = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:
            bf16_ok = torch.cuda.is_bf16_supported()
        if bf16_ok:
            return True, torch.bfloat16, False
    return True, torch.float16, True


def setup_ddp():
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if torch.cuda.is_available():
            device = f"cuda:{local_rank}"
            torch.cuda.set_device(device)
        else:
            device = "cpu"
        return True, rank, local_rank, world_size, device, (rank == 0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return False, 0, 0, 1, device, True


@torch.no_grad()
def evaluate_pretrain(
    model: QorGPT,
    val_arr: np.ndarray,
    seq_len: int,
    batch_size: int,
    vocab_size: int,
    device: str,
    use_amp: bool,
    amp_dtype: torch.dtype,
    eval_batches: int = 24,
) -> float:
    max_start = len(val_arr) - seq_len - 1
    if max_start <= 0:
        return float("nan")
    dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
    was_train = model.training
    model.eval()
    losses: list[float] = []
    starts = np.linspace(0, max_start - 1, num=min(eval_batches * batch_size, max_start), dtype=np.int64)
    for b0 in range(0, len(starts), batch_size):
        idx = starts[b0 : b0 + batch_size]
        buf = np.stack([np.asarray(val_arr[j : j + seq_len + 1]) for j in idx]).astype(np.int64)
        bt = torch.from_numpy(buf).to(device)
        x, y = bt[:, :-1].contiguous(), bt[:, 1:].contiguous()
        with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
        losses.append(float(loss.item()))
    if was_train:
        model.train()
    return float(np.mean(losses)) if losses else float("nan")


def run_pretrain(args) -> None:
    ddp, rank, local_rank, world_size, device, is_master = setup_ddp()
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    out_dir = Path(args.out)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)
    if ddp:
        dist.barrier()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if dev_type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    use_amp, amp_dtype, use_scaler = select_amp(device)
    bin_path = Path(args.tokens_bin)
    bpe_src = bin_path.parent / "bpe.json"
    if not bin_path.is_file() or not bpe_src.is_file():
        raise FileNotFoundError(f"Не найдены {bin_path} или {bpe_src}")

    if is_master and (out_dir / "bpe.json").resolve() != bpe_src.resolve():
        shutil.copy2(bpe_src, out_dir / "bpe.json")
    if ddp:
        dist.barrier()

    tok = QorBPE.load(out_dir / "bpe.json")
    n_tok = bin_path.stat().st_size // 2
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r", shape=(n_tok,))

    raw_model = QorGPT.from_preset(args.preset, vocab_override=len(tok.vocab), dropout=args.dropout).to(device)
    seq_len = raw_model.seq_len
    if n_tok <= seq_len * 4:
        raise ValueError(f"Слишком маленький корпус ({n_tok} токенов) для seq_len={seq_len}")

    val_size = max(seq_len * 8, min(int(n_tok * 0.01), seq_len * 512))
    train_arr = arr[:-val_size] if n_tok > val_size * 4 else arr
    val_arr = arr[-val_size:] if n_tok > val_size * 4 else arr

    if is_master:
        prec = str(amp_dtype).replace("torch.", "") if use_amp else "float32"
        print(
            f"[pretrain] {raw_model.codename} | params={raw_model.count_params():,} | "
            f"layers={raw_model.n_layer}x{raw_model.dim} | vocab={len(tok.vocab)} | seq={seq_len}",
            flush=True,
        )
        print(
            f"[pretrain] train={len(train_arr) / 1e6:.2f}M tok | val={len(val_arr) / 1e3:.1f}k tok | "
            f"device={device} ({prec}) | world_size={world_size}",
            flush=True,
        )

    # Для 1M-модели оптимален более высокий LR (1.2e-3), чем для 150M+ моделей
    lr_max = args.lr if args.lr > 0 else (1.2e-3 if raw_model.count_params() < 5_000_000 else 6e-4)
    opt = raw_model.configure_optimizers(lr=lr_max, weight_decay=args.weight_decay, device_type=dev_type)

    np.random.seed(args.seed + rank * 131)
    random.seed(args.seed + rank * 131)

    if ddp and dev_type == "cuda":
        model = DDP(raw_model, device_ids=[local_rank])
    elif ddp:
        model = DDP(raw_model)
    else:
        model = raw_model
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    warm = min(600, max(20, args.steps // 15))
    n_train = len(train_arr) - seq_len - 2
    tok_per_step = args.batch * args.grad_accum * seq_len * world_size
    best_val = float("inf")
    t0 = time.time()

    for step in range(args.steps):
        progress = step / max(1, args.steps)
        lr = lr_max * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            sync_ctx = model.no_sync() if (ddp and micro < args.grad_accum - 1) else contextlib.nullcontext()
            idx = np.random.randint(0, n_train, size=args.batch)
            buf = np.stack([np.asarray(train_arr[j : j + seq_len + 1]) for j in idx]).astype(np.int64)
            bt = torch.from_numpy(buf)
            if dev_type == "cuda":
                bt = bt.pin_memory()
            bt = bt.to(device, non_blocking=(dev_type == "cuda"))
            x, y = bt[:, :-1].contiguous(), bt[:, 1:].contiguous()

            with sync_ctx:
                with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(x)
                    loss = F.cross_entropy(logits.view(-1, len(tok.vocab)), y.view(-1)) / args.grad_accum
                scaler.scale(loss).backward()
            loss_accum += loss.detach()

        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if is_master and (step % 50 == 0 or step == args.steps - 1):
            el = max(1e-6, time.time() - t0)
            tok_s = (step + 1) * tok_per_step / el
            print(
                f"step {step + 1:6d}/{args.steps} | loss {float(loss_accum.item()):.3f} | "
                f"grad {float(gnorm):.2f} | lr {lr:.2e} | {tok_s / 1e3:.1f}k tok/s | {el:5.0f}s",
                flush=True,
            )

        if args.eval_every > 0 and ((step + 1) % args.eval_every == 0 or step == args.steps - 1):
            if is_master:
                vl = evaluate_pretrain(raw_model, val_arr, seq_len, args.batch, len(tok.vocab), device, use_amp, amp_dtype)
                ppl = math.exp(min(20.0, vl)) if not math.isnan(vl) else float("nan")
                tag = ""
                if vl < best_val:
                    best_val = vl
                    tag = " *best*"
                    atomic_save(
                        {"state_dict": raw_model.state_dict(), "step": step + 1, "val_loss": vl, "config": raw_model.get_config()},
                        out_dir / "best_model.pt",
                    )
                print(f"  [val] step {step + 1:6d} | val_loss {vl:.3f} | ppl {ppl:.2f}{tag}", flush=True)
            if ddp:
                dist.barrier()

    if is_master:
        atomic_save(
            {"state_dict": raw_model.state_dict(), "step": args.steps, "best_val": best_val, "config": raw_model.get_config()},
            out_dir / "model.pt",
        )
        if not (out_dir / "best_model.pt").is_file():
            shutil.copy2(out_dir / "model.pt", out_dir / "best_model.pt")
        meta = {
            "stage": "pretrain",
            "codename": raw_model.codename,
            "params": raw_model.count_params(),
            "steps": args.steps,
            "best_val": best_val,
            "seq_len": seq_len,
            "vocab": len(tok.vocab),
            "config": raw_model.get_config(),
        }
        (out_dir / "pretrain_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[pretrain] готово.", flush=True)

    if ddp:
        dist.barrier()
        dist.destroy_process_group()


# ---------------------------------------------------- SFT (Anti-Overfit)

def pack_sft_windows(jsonl_path: Path, tok: QorBPE, seq_len: int, seed: int = 42) -> list[tuple[list[int], list[int]]]:
    rng = random.Random(seed)
    examples: list[tuple[list[int], list[int]]] = []
    cache: dict[str, list[int]] = {}

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            turns = obj.get("turns") or []
            full_ids: list[int] = []
            full_mask: list[int] = []
            for t_idx, (u, a) in enumerate(turns):
                prefix = "\n" if t_idx > 0 else ""
                p_ids = tok.encode(f"{prefix}<user>{u}\n<assistant>", cache=cache)
                a_ids = tok.encode(f"{a}<eos>", cache=cache)
                if not a_ids:
                    continue
                full_ids.extend(p_ids + a_ids)
                full_mask.extend([0] * len(p_ids) + [1] * len(a_ids))
            if sum(full_mask[1:]) > 0:
                examples.append((full_ids, full_mask))

    rng.shuffle(examples)
    target_len = seq_len + 1
    windows: list[tuple[list[int], list[int]]] = []
    cur_ids: list[int] = []
    cur_mask: list[int] = []
    nl_id = tok.nl_id

    for ids, mask in examples:
        if len(ids) > target_len:
            ids, mask = ids[:target_len], mask[:target_len]
        if sum(mask[1:]) == 0:
            continue
        sep_len = 1 if cur_ids else 0
        if len(cur_ids) + sep_len + len(ids) > target_len:
            if len(cur_ids) >= 2 and sum(cur_mask[1:]) > 0:
                windows.append((cur_ids, cur_mask))
            cur_ids, cur_mask = list(ids), list(mask)
        else:
            if cur_ids:
                cur_ids.append(nl_id)
                cur_mask.append(0)
            cur_ids.extend(ids)
            cur_mask.extend(mask)

    if len(cur_ids) >= 2 and sum(cur_mask[1:]) > 0:
        windows.append((cur_ids, cur_mask))
    rng.shuffle(windows)
    return windows


def make_sft_batch(windows: list[tuple[list[int], list[int]]], idxs: list[int], seq_len: int, pad_id: int, device: str):
    B = len(idxs)
    x = np.full((B, seq_len), pad_id, dtype=np.int64)
    y = np.full((B, seq_len), -100, dtype=np.int64)
    for row, w_idx in enumerate(idxs):
        ids, mask = windows[w_idx]
        L = min(len(ids) - 1, seq_len)
        x[row, :L] = ids[:L]
        for t in range(L):
            if mask[t + 1]:
                y[row, t] = ids[t + 1]
    non_b = str(device).startswith("cuda")
    return torch.from_numpy(x).to(device, non_blocking=non_b), torch.from_numpy(y).to(device, non_blocking=non_b)


@torch.no_grad()
def evaluate_sft(model: QorGPT, val_windows, seq_len: int, batch_size: int, pad_id: int, vocab_size: int, device: str, use_amp: bool, amp_dtype: torch.dtype) -> float:
    if not val_windows:
        return float("nan")
    dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
    was_train = model.training
    model.eval()
    losses: list[float] = []
    for i in range(0, min(len(val_windows), batch_size * 24), batch_size):
        idxs = list(range(i, min(i + batch_size, len(val_windows))))
        x, y = make_sft_batch(val_windows, idxs, seq_len, pad_id, device)
        if int((y != -100).sum().item()) == 0:
            continue
        with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1), ignore_index=-100)
        losses.append(float(loss.item()))
    if was_train:
        model.train()
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def log_live_samples(raw_model: QorGPT, tok: QorBPE, label: str) -> list[dict]:
    was_train = raw_model.training
    raw_model.eval()
    snaps: list[dict] = []
    print(f"  [live samples · {label}]", flush=True)
    for q in LIVE_SAMPLE_PROMPTS:
        ans = reply_once(tok, raw_model, q, max_new=96, temp=0.65, min_p=0.08)
        snaps.append({"question": q, "answer": ans})
        print(f"    Ты: {q}\n    Luna: {ans}", flush=True)
    if was_train:
        raw_model.train()
    return snaps


def run_sft(args) -> None:
    ddp, rank, local_rank, world_size, device, is_master = setup_ddp()
    dev_type = "cuda" if device.startswith("cuda") else "cpu"

    ckpt_dir = Path(args.ckpt)
    out_dir = Path(args.out)
    if is_master:
        out_dir.mkdir(parents=True, exist_ok=True)
    if ddp:
        dist.barrier()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    if dev_type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    use_amp, amp_dtype, use_scaler = select_amp(device)
    tok = QorBPE.load(ckpt_dir / "bpe.json")
    if is_master and (out_dir / "bpe.json").resolve() != (ckpt_dir / "bpe.json").resolve():
        shutil.copy2(ckpt_dir / "bpe.json", out_dir / "bpe.json")

    ck_file = ckpt_dir / "best_model.pt" if (ckpt_dir / "best_model.pt").is_file() else (ckpt_dir / "model.pt")
    ck = torch.load(ck_file, map_location="cpu", weights_only=False)
    pre_step = int(ck.get("step", 0) or 0)
    raw_model = QorGPT.from_checkpoint(ck, dropout=args.sft_dropout).to(device)
    seq_len = raw_model.seq_len
    pad_id = tok.pad_id

    windows = pack_sft_windows(Path(args.sft_jsonl), tok, seq_len=seq_len, seed=args.seed)
    if len(windows) < 8:
        raise ValueError(f"Слишком мало упакованных окон SFT: {len(windows)}")

    n_val = max(2, min(int(len(windows) * 0.04), 512))
    val_windows = windows[-n_val:] if len(windows) > n_val * 3 else windows[:2]
    train_windows = windows[:-n_val] if len(windows) > n_val * 3 else windows

    replay_arr = None
    if args.replay_bin and Path(args.replay_bin).is_file() and args.replay_share > 0:
        r_p = Path(args.replay_bin)
        n_rt = r_p.stat().st_size // 2
        if n_rt > seq_len + 8:
            replay_arr = np.memmap(r_p, dtype=np.uint16, mode="r", shape=(n_rt,))

    if is_master:
        print(
            f"[sft] {raw_model.codename} | train_windows={len(train_windows):,} | val_windows={len(val_windows):,} | "
            f"dropout={args.sft_dropout} | smoothing={args.label_smoothing} | replay={args.replay_share:.0%}",
            flush=True,
        )

    lr_max = args.lr if args.lr > 0 else (3.5e-4 if raw_model.count_params() < 5_000_000 else 8e-5)
    opt = raw_model.configure_optimizers(lr=lr_max, weight_decay=args.weight_decay, device_type=dev_type)
    if ddp and dev_type == "cuda":
        model = DDP(raw_model, device_ids=[local_rank])
    elif ddp:
        model = DDP(raw_model)
    else:
        model = raw_model
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    rng = random.Random(args.seed + rank * 97)
    order = list(range(len(train_windows)))
    rng.shuffle(order)
    cursor = 0

    warm = min(150, max(10, args.steps // 12))
    best_val = float("inf")
    best_step = 0
    worse_evals = 0
    sample_history: list[dict] = []
    t0 = time.time()
    steps_done = 0

    for step in range(args.steps):
        steps_done = step + 1
        progress = step / max(1, args.steps)
        lr = lr_max * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss_accum = torch.zeros((), device=device)

        for micro in range(args.grad_accum):
            sync_ctx = model.no_sync() if (ddp and micro < args.grad_accum - 1) else contextlib.nullcontext()
            use_replay = replay_arr is not None and (rng.random() < args.replay_share)
            if use_replay:
                r_idx = np.random.randint(0, len(replay_arr) - seq_len - 2, size=args.batch)
                buf = np.stack([np.asarray(replay_arr[j : j + seq_len + 1]) for j in r_idx]).astype(np.int64)
                bt = torch.from_numpy(buf).to(device, non_blocking=(dev_type == "cuda"))
                x, y = bt[:, :-1].contiguous(), bt[:, 1:].contiguous()
                smooth = 0.0
            else:
                if cursor + args.batch > len(order):
                    rng.shuffle(order)
                    cursor = 0
                b_idxs = order[cursor : cursor + args.batch]
                cursor += args.batch
                x, y = make_sft_batch(train_windows, b_idxs, seq_len, pad_id, device)
                smooth = args.label_smoothing

            if int((y != -100).sum().item()) == 0:
                continue

            with sync_ctx:
                with torch.amp.autocast(dev_type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(x)
                    loss = (
                        F.cross_entropy(logits.view(-1, len(tok.vocab)), y.view(-1), ignore_index=-100, label_smoothing=smooth)
                        / args.grad_accum
                    )
                scaler.scale(loss).backward()
            loss_accum += loss.detach()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if is_master and (step % 50 == 0 or step == args.steps - 1):
            print(
                f"sft step {step + 1:5d}/{args.steps} | loss {float(loss_accum.item()):.3f} | "
                f"lr {lr:.2e} | {time.time() - t0:5.0f}s",
                flush=True,
            )

        stop_early = torch.zeros(1, dtype=torch.int32, device=device)
        if args.eval_every > 0 and ((step + 1) % args.eval_every == 0 or step == args.steps - 1):
            if is_master:
                vl = evaluate_sft(raw_model, val_windows, seq_len, args.batch, pad_id, len(tok.vocab), device, use_amp, amp_dtype)
                tag = ""
                if vl < best_val - 1e-4:
                    best_val = vl
                    best_step = step + 1
                    worse_evals = 0
                    tag = " *best*"
                    atomic_save(
                        {
                            "state_dict": raw_model.state_dict(),
                            "step": step + 1,
                            "pretrain_step": pre_step,
                            "sft_val_loss": vl,
                            "config": raw_model.get_config(),
                        },
                        out_dir / "best_model.pt",
                    )
                else:
                    worse_evals += 1
                print(f"  [sft val] step {step + 1:5d} | val_loss {vl:.3f}{tag} (patience {worse_evals}/{args.patience})", flush=True)
                if args.patience > 0 and worse_evals >= args.patience:
                    print("  [early-stop] val_loss перестал улучшаться — останавливаю SFT против переобучения!", flush=True)
                    stop_early.fill_(1)
            if ddp:
                dist.broadcast(stop_early, src=0)

        if args.sample_every > 0 and (step + 1) % args.sample_every == 0 and step < args.steps - 1:
            if is_master:
                snaps = log_live_samples(raw_model, tok, f"step {step + 1}")
                sample_history.append({"step": step + 1, "samples": snaps})
            if ddp:
                dist.barrier()

        if int(stop_early.item()) == 1:
            break

    if is_master:
        # Загружаем лучший непереобученный чекпойнт перед финальными сэмплами и сохранением
        if (out_dir / "best_model.pt").is_file():
            best_ck = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
            raw_model.load_state_dict(best_ck["state_dict"])
        final_snaps = log_live_samples(raw_model, tok, "best_final")
        sample_history.append({"step": "best", "samples": final_snaps})
        (out_dir / "sft_samples.json").write_text(json.dumps(sample_history, ensure_ascii=False, indent=2), encoding="utf-8")
        atomic_save(
            {"state_dict": raw_model.state_dict(), "step": args.steps, "pretrain_step": pre_step, "sft_val_loss": best_val, "config": raw_model.get_config()},
            out_dir / "model.pt",
        )
        sft_meta = {
            "stage": "sft",
            "codename": raw_model.codename,
            "params": raw_model.count_params(),
            "pretrain_step": pre_step,
            "sft_steps_planned": args.steps,
            "sft_steps_run": steps_done,
            "best_step": best_step,
            "best_sft_val_loss": None if best_val == float("inf") else best_val,
            "train_windows": len(train_windows),
            "val_windows": len(val_windows),
            "dropout": args.sft_dropout,
            "label_smoothing": args.label_smoothing,
            "replay_share": args.replay_share,
        }
        (out_dir / "sft_meta.json").write_text(json.dumps(sft_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[sft] готово (сохранён пик обобщения best_model.pt).", flush=True)

    if ddp:
        dist.barrier()
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser(description="Обучение QorGPT (1-Luna): stage=pretrain или stage=sft.")
    ap.add_argument("--stage", required=True, choices=["pretrain", "sft"])
    ap.add_argument("--preset", default="1-luna", choices=sorted(MODEL_PRESETS))
    ap.add_argument("--tokens-bin", default="data/tokens.bin")
    ap.add_argument("--sft-jsonl", default="data/sft.jsonl")
    ap.add_argument("--replay-bin", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--weight-decay", type=float, default=0.08)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--sft-dropout", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--replay-share", type=float, default=0.20)
    ap.add_argument("--patience", type=int, default=4, help="Early stopping по val_loss в SFT (0 = выкл)")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--sample-every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.stage == "pretrain":
        run_pretrain(args)
    else:
        run_sft(args)


if __name__ == "__main__":
    main()
