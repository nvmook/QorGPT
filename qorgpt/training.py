"""Общий цикл pretraining и SFT: GPU (DDP/FP16) или TPU (PJRT/BF16), resume."""
import math, os, signal, subprocess, sys, threading, time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from . import checkpoint as ckpt
from .dataset import PretrainData, SftData, collate
from .model import Luna
from .tokenizer import Tokenizer
from .utils import load_config, log, read_json, sha256_file, work_dir, write_json

_STOP = False


def _on_signal(signum, frame):
    global _STOP
    _STOP = True


def lr_factor(step, total, warmup, min_ratio):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))


def gpu_stats():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return " | ".join(f"GPU{i} {u.strip()}% {m.strip()}MiB" for i, (u, m) in
                          enumerate(l.split(",") for l in out.strip().splitlines()))
    except Exception:
        return "nvidia-smi недоступен"


class BatchSampler:
    def __init__(self, data, start, total, batch, micro, rank, world, seed):
        self.data, self.start, self.total = data, start, total
        self.batch, self.micro, self.rank, self.world, self.seed = batch, micro, rank, world, seed

    def __iter__(self):
        for step in range(self.start, self.total):
            mine = self.data.step_indices(step, self.batch, self.seed)[self.rank::self.world]
            for i in range(0, len(mine), self.micro):
                yield mine[i:i + self.micro]


def init_distributed(status_file):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        try:
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo",
                                    timeout=timedelta(minutes=30))
        except Exception as e:
            write_json(status_file, {"state": "ddp_failed", "error": str(e)})
            raise
    return rank, world, device


def reduce_(values, device, op="sum"):
    if device.type == "xla":
        import torch_xla.core.xla_model as xm
        t = torch.tensor(values, dtype=torch.float32, device=device)
        return xm.all_reduce(xm.REDUCE_SUM if op == "sum" else xm.REDUCE_MAX, t).cpu().tolist()
    # TorchTPU v5e-1 is a single-device runtime: no cross-replica reduction.
    if device.type == "tpu" or not dist.is_initialized():
        return values
    t = torch.tensor(values, dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM if op == "sum" else dist.ReduceOp.MAX)
    return t.tolist()


def loss_sum(model, x, y, device, amp):
    dtype = torch.bfloat16 if device.type in ("xla", "tpu") else torch.float16
    can_autocast = torch.amp.autocast_mode.is_autocast_available(device.type)
    if device.type == "xla" or (can_autocast and (amp or device.type == "tpu")):
        context = torch.autocast(device.type, dtype=dtype, enabled=True)
    else:
        context = _Null()
    with context:
        logits = model(x)
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum")


def pad_batch(x, y, length):
    pad = (0, length - x.shape[1])
    if pad[1] < 0:
        raise ValueError("последовательность длиннее контекста")
    return F.pad(x, pad), F.pad(y, pad, value=-100)


@torch.no_grad()
def validate(model, data, batches, micro, rank, world, device, amp):
    model.eval()
    xla = device.type == "xla"
    is_tpu = device.type in ("xla", "tpu")
    total = torch.zeros((), device=device, dtype=torch.float32 if is_tpu else torch.float64)
    count = 0
    n = min(len(data), batches * micro * world)
    # равномерно по всему validation, а не только первый источник
    idx = [int(i * len(data) / n) for i in range(n)][rank::world]
    for i in range(0, len(idx), micro):
        part = idx[i:i + micro]
        x, y = collate([data[j] for j in part])
        if is_tpu and isinstance(data, SftData):
            x, y = pad_batch(x, y, model.cfg["max_seq_len"])
        total.add_(loss_sum(model, x.to(device), y.to(device), device, amp))
        count += int((y != -100).sum())
        if xla:
            import torch_xla
            torch_xla.sync()
    model.train()
    stats = torch.stack((total, total.new_tensor(count)))
    if xla:
        import torch_xla.core.xla_model as xm
        stats = xm.all_reduce(xm.REDUCE_SUM, stats).cpu()
    elif dist.is_initialized():
        dist.all_reduce(stats)
    total, count = stats.tolist()
    return total / max(count, 1)


def run(stage, max_seconds=0, micro_batch=0, replica=None):
    """stage: 'pretraining' | 'sft'."""
    # PJRT invokes the worker from a thread, where signal.signal is illegal.
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    cfg = load_config()
    w = work_dir()
    out = w / "checkpoints" / stage
    out.mkdir(parents=True, exist_ok=True)
    status_file = w / "status.json"
    rank, world, device = replica or init_distributed(status_file)
    try:
        _train(stage, cfg, w, out, status_file, rank, world, device, max_seconds, micro_batch)
    except torch.cuda.OutOfMemoryError:
        write_json(status_file, {"state": "oom"})
        raise
    finally:
        if dist.is_initialized() and sys.exc_info()[0] is None:
            dist.destroy_process_group()


def _train(stage, cfg, w, out, status_file, rank, world, device, max_seconds, micro_batch):
    xla = device.type == "xla"
    is_tpu = device.type in ("xla", "tpu")
    if xla:
        import torch_xla
        import torch_xla.core.xla_model as xm
        from torch_xla.amp.syncfree import AdamW
    else:
        # TorchTPU uses the regular PyTorch optimizer API. Keep the optimizer
        # class identical to the CPU/GPU checkpoint format for portable resume.
        AdamW = torch.optim.AdamW
    t = cfg[stage]["train"]
    mc = cfg["model"]
    start_time = time.time()
    final = out / "final.pt"
    if ckpt.verify(final):
        log(f"[{stage}] уже завершён")
        if rank == 0:
            write_json(status_file, {"state": "completed"})
        return
    tok = Tokenizer(w / "tokenizer" / "tokenizer.model")
    if tok.vocab_size != mc["vocab_size"]:
        raise RuntimeError(f"vocab tokenizer {tok.vocab_size} != config {mc['vocab_size']}")
    batch, micro = t["batch"], micro_batch or t["micro_batch"]
    micro = min(micro, batch // world)
    if micro <= 0 or batch % (micro * world):
        raise ValueError(f"batch={batch} не делится на micro_batch*world={micro}*{world}")
    accum = batch // (micro * world)
    seed = cfg["seed"] + (0 if stage == "pretraining" else 1000)
    if stage == "pretraining":
        train = PretrainData(w / "data" / "pretrain", "train", mc["max_seq_len"])
        val = PretrainData(w / "data" / "pretrain", "val", mc["max_seq_len"])
        total = len(train) // batch
    else:
        train, val = SftData(w / "data" / "sft", "train"), SftData(w / "data" / "sft", "val")
        total = t["epochs"] * (len(train) // batch)
    if total < 1:
        raise RuntimeError("недостаточно данных для одного шага")

    torch.manual_seed(cfg["seed"])
    model = Luna(mc).to(device)
    if xla and mc["tie_weights"]:
        # XLA device transfer can split aliased parameters. Retie before AdamW.
        model.lm_head.weight = model.embed.weight
    model.grad_checkpointing = t["grad_checkpointing"]
    if stage == "sft":
        base = ckpt.load(w / "checkpoints" / "pretraining" / "final.pt")
        if base is None:
            raise RuntimeError("SFT требует завершённый pretraining")
        model.load_state_dict(base["model"])
        del base
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    opt = AdamW([{"params": decay, "weight_decay": t["weight_decay"]},
                 {"params": rest, "weight_decay": 0.0}], lr=t["lr"], betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, total, t["warmup"], t["min_lr"] / t["lr"]))
    amp = device.type in ("cuda", "tpu")
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    signature = {"model": mc, "batch": batch, "total": total, "seed": seed,
                 "tokenizer": sha256_file(tok.path)}
    step, tokens, best = 0, 0, float("inf")
    state = ckpt.load(out / "last.pt")
    if state:
        if state["signature"] != signature:
            raise RuntimeError("config/данные/tokenizer изменились: checkpoint несовместим")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        # GradScaler is CUDA/FP16-specific. Do not import its state into BF16 TPU runs.
        if device.type == "cuda" and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        if xla:
            # syncfree keeps step on device and requires an empty AMSGrad slot.
            for slot in opt.state.values():
                slot["step"] = slot["step"].to(device)
                slot.setdefault("max_exp_avg_sq", torch.empty(0, device=device))
        step, tokens, best = state["step"], state["tokens"], state["best"]
        if rank < len(state["rng"]):
            ckpt.set_rng_state(state["rng"][rank])
        log(f"[{stage}] продолжаю с шага {step}/{total}")
    del state
    saved_best = read_json(out / "best.json")
    if saved_best:
        best = min(best, saved_best["val_loss"])

    # Буферы cos/sin одинаковы и неизменны на всех GPU.
    net = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
              broadcast_buffers=False) if world > 1 and not is_tpu else model
    backend = "TPU/XLA" if xla else "TPU/TorchTPU" if device.type == "tpu" else "GPU/процессов"
    log(f"[{stage}] параметры {model.num_parameters():,} | {backend} {world} | micro {micro} x accum "
        f"{accum} x {world} = {batch} посл./шаг | шагов {total}")
    if rank == 0 and not is_tpu:
        log(f"  {gpu_stats()}")

    def save(obj, path, **kwargs):
        if is_tpu:  # CPU tensors keep checkpoints portable across backends.
            from torch.utils._pytree import tree_map
            obj = tree_map(lambda v: v.detach().cpu() if torch.is_tensor(v) else v, obj)
        ckpt.save(obj, path, **kwargs)

    def save_last():
        # Вызывается всеми ранками, пишет только rank 0.
        rng = [ckpt.rng_state()]
        if xla and world > 1:
            # The sampler is stateless by step, the model has no dropout.
            xm.rendezvous("before-save")
        elif world > 1:
            rng = [None] * world
            dist.all_gather_object(rng, ckpt.rng_state())
        if rank == 0:
            save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                       "scaler": scaler.state_dict(), "step": step, "tokens": tokens, "best": best,
                       "rng": rng, "signature": signature, "config": cfg}, out / "last.pt")
            mirror = os.environ.get("QORGPT_MIRROR_DIR")
            if mirror:
                # Mirror only the stage's checkpoint files. Dataset shards are
                # copied once by the Colab launcher, avoiding repeated GB copies.
                import shutil
                target = Path(mirror) / "checkpoints" / stage
                target.mkdir(parents=True, exist_ok=True)
                for item in out.iterdir():
                    if item.is_file() and (item.suffix == ".pt" or item.name.endswith((".sha256", ".json"))):
                        tmp = target / (item.name + ".sync")
                        shutil.copy2(item, tmp)
                        os.replace(tmp, target / item.name)
            log(f"  [checkpoint, шаг {step}]")
        if xla and world > 1:
            xm.rendezvous("after-save")

    def evaluate():
        nonlocal best
        v = validate(model, val, t["eval_batches"], micro, rank, world, device, amp)
        log(f"[{stage}] step {step} val_loss {v:.4f} perplexity {math.exp(min(v, 30)):.2f}")
        if v < best:
            best = v
            if rank == 0:
                save({"model": model.state_dict(), "config": cfg, "step": step, "val_loss": v},
                          out / "best.pt")
                write_json(out / "best.json", {"val_loss": v, "step": step})
        return v

    loader = torch.utils.data.DataLoader(
        train, batch_sampler=BatchSampler(train, step, total, batch, micro, rank, world, seed),
        collate_fn=collate, num_workers=0 if is_tpu else 2,
        pin_memory=(device.type == "cuda"), persistent_workers=not is_tpu,
        prefetch_factor=None if is_tpu else 4)
    batches = iter(loader)
    model.train()
    t_log = t_save = time.time()
    acc_loss = torch.zeros((), device=device, dtype=torch.float32 if is_tpu else torch.float64)
    acc_tokens = 0
    log_start_step = step
    last_scale = scaler.get_scale()
    last_train = read_json(out / "metrics.json", {}).get("train_loss")
    train_seconds = read_json(out / "metrics.json", {}).get("seconds", 0.0)
    mark = time.time()

    while step < total:
        stop = _STOP or (max_seconds and time.time() - start_time > max_seconds)
        due = time.time() - t_save > t["save_every_minutes"] * 60
        if not xla or step % 10 == 0 or step == log_start_step:
            stop, due = reduce_([float(bool(stop)), float(due)], device, "max")
        else:
            stop = due = False
        if stop:
            save_last()
            if rank == 0:
                write_json(status_file, {"state": "interrupted", "step": step, "total": total})
            return
        if due:
            train_seconds += time.time() - mark
            mark = time.time()
            save_last()
            if rank == 0:
                write_json(out / "metrics.json", {"train_loss": last_train, "seconds": train_seconds})
            t_save = time.time()
        # Число целей известно для всего глобального batch до копирования на GPU.
        if stage == "pretraining":
            denom = batch * train.seq
            step_tokens = denom // world
        else:
            indices = train.step_indices(step, batch, seed)
            denom = train.targets(indices)
            if step == 0 and world > 1:
                step_tokens = train.targets(indices[rank::world])
        for micro_i in range(accum):
            x, y = next(batches)
            if is_tpu and stage == "sft":
                # All replicas use the same bucket to limit graph recompilations.
                length = int(train.len[indices].max()) - 1
                x, y = pad_batch(x, y, min(mc["max_seq_len"], 128 * ((length + 127) // 128)))
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            sync = micro_i == accum - 1
            ctx = net.no_sync() if (world > 1 and not xla and not sync) else _Null()
            with ctx:
                ls = loss_sum(net, x, y, device, amp)
                # DDP усредняет по ранкам, поэтому умножаем на world
                divisor = torch.tensor(float(denom), device=device) if xla else denom
                scaler.scale(ls * world / divisor).backward()
            acc_loss.add_(ls.detach())
            if xla and not sync:
                torch_xla.sync()
        if xla:
            xm.reduce_gradients(opt)  # average once, before clipping
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        if xla:
            opt.step(found_inf=torch.zeros((), device=device))
        else:
            scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if xla:
            torch_xla.sync()
        new_scale = scaler.get_scale()
        if new_scale >= last_scale:  # шаг не пропущен из-за inf/nan
            sched.step()
        last_scale = new_scale
        step += 1
        tokens += denom
        acc_tokens += denom

        if step == 1 and world > 1 and not xla:  # доказательство участия всех GPU и синхронности весов
            info = [None] * world
            mem = torch.cuda.max_memory_allocated() if amp else 0
            dist.all_gather_object(info, (rank, step_tokens, mem, float(sum(p.sum() for p in model.parameters()))))
            log("  DDP: " + "; ".join(f"rank{r}: {n} целей, {m / 2**30:.1f} GiB" for r, n, m, _ in info))
            sums = [i[3] for i in info]
            if max(sums) - min(sums) > 1e-3 * max(1.0, abs(sums[0])) or any(i[1] == 0 for i in info):
                raise RuntimeError(f"DDP не синхронизирован или GPU простаивает: {info}")
        if step % t["log_every"] == 0 or step == total:
            # acc_tokens уже включает все ранки, суммировать нужно только loss.
            if xla:
                acc_loss = xm.all_reduce(xm.REDUCE_SUM, acc_loss)
            elif world > 1:
                dist.all_reduce(acc_loss)
            last_train = acc_loss.item() / max(acc_tokens, 1)
            dt = time.time() - t_log
            eta = (total - step) * dt / (step - log_start_step) / 3600
            info = backend if is_tpu else gpu_stats() if rank == 0 else ""
            memory = (f"VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
                      if device.type == "cuda" else "")
            log(f"[{stage}] {step}/{total} ({100 * step / total:.1f}%) loss {last_train:.4f} "
                f"lr {opt.param_groups[0]['lr']:.2e} {acc_tokens / dt:,.0f} tok/s {memory}"
                f"ETA {eta:.2f}h | {info}")
            log_start_step = step
            t_log = time.time()
            acc_loss.zero_()
            acc_tokens = 0
        if step % t["eval_every"] == 0 and step < total:
            evaluate()

    val_loss = evaluate()
    save_last()
    if rank == 0:
        weights = model.state_dict()
        if stage == "sft":
            weights = ckpt.load(out / "best.pt")["model"]
        save({"model": weights, "config": cfg}, final, keep_previous=False)
        seconds = train_seconds + time.time() - mark
        write_json(out / "metrics.json", {
            "train_loss": last_train, "val_loss": val_loss, "best_val_loss": best,
            "perplexity": math.exp(min(best if stage == "sft" else val_loss, 30)),
            "target_tokens_trained": tokens, "steps": total, "seconds": seconds,
            "tokens_per_sec": tokens / max(seconds, 1e-9), "gpus": 0 if is_tpu else world,
            "tpu_cores": world if is_tpu else 0,
            "parameters": model.num_parameters()})
        write_json(status_file, {"state": "completed"})


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
