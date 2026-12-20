"""Архитектура QorGPT (Decoder-only Transformer: RMSNorm, QK-Norm, RoPE, GQA, SwiGLU, Weight Tying).

Модельный ряд QorGPT:
- `1-luna`       — экспериментальная микро-модель ровно на ~1.00 млн параметров (`1,001,152` params):
                   deep-and-narrow дизайн (MobileLLM-стиль: 5 слоёв × 128 dim, GQA 4/2, SwiGLU 256,
                   компактный словарь 2048 токенов), где 74% бюджета отдано глубоким слоям внимания/FFN,
                   а не раздутой таблице эмбеддингов.
- `2-eclipse`    — промежуточная модель ~15M параметров для быстрых экспериментов.
- `qorgpt-350m`  — целевая флагманская архитектура проекта (`349.5M` параметров, 25 слоёв × 1024 dim).
"""

from __future__ import annotations

import inspect
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_PRESETS: dict[str, dict] = {
    "1-luna": {
        "codename": "1 Luna",
        "vocab": 2048,
        "n_layer": 5,
        "n_head": 4,
        "n_kv_head": 2,
        "dim": 128,
        "hidden_dim": 256,
        "seq_len": 384,
        "rope_theta": 10000.0,
    },
    "2-eclipse": {
        "codename": "2 Eclipse",
        "vocab": 8192,
        "n_layer": 8,
        "n_head": 8,
        "n_kv_head": 4,
        "dim": 384,
        "hidden_dim": 1024,
        "seq_len": 512,
        "rope_theta": 10000.0,
    },
    "qorgpt-350m": {
        "codename": "QorGPT-350M",
        "vocab": 16384,
        "n_layer": 25,
        "n_head": 16,
        "n_kv_head": 4,
        "dim": 1024,
        "hidden_dim": 2816,
        "seq_len": 1024,
        "rope_theta": 10000.0,
    },
}


def default_hidden_dim(dim: int) -> int:
    return ((int(8 * dim / 3) + 31) // 32) * 32


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(norm + self.eps)).to(x.dtype) * self.weight


def build_rope_cache(seq_len: int, head_dim: int, theta: float = 10000.0, device=None):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
    T = x.size(2)
    half = x.size(-1) // 2
    c = cos[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)
    s = sin[start_pos : start_pos + T].unsqueeze(0).unsqueeze(0)
    xf = x.float()
    x1, x2 = xf[..., :half], xf[..., half:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).to(x.dtype)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    B, H_kv, S, D = x.shape
    return x[:, :, None, :, :].expand(B, H_kv, n_rep, S, D).reshape(B, H_kv * n_rep, S, D)


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, n_head: int, n_kv_head: int | None = None, dropout: float = 0.0):
        super().__init__()
        assert dim % n_head == 0
        n_kv_head = n_kv_head or n_head
        assert n_head % n_kv_head == 0
        self.head_dim = dim // n_head
        assert self.head_dim % 2 == 0

        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.n_rep = n_head // n_kv_head
        self.dropout = dropout

        self.q_proj = nn.Linear(dim, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_head * self.head_dim, dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, layer_cache=None, use_cache: bool = False, start_pos: int = 0):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

        q = apply_rope(self.q_norm(q), cos, sin, start_pos=start_pos)
        k = apply_rope(self.k_norm(k), cos, sin, start_pos=start_pos)

        if layer_cache is not None:
            prev_k, prev_v = layer_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)

        new_cache = (k, v) if use_cache else None
        k_exp = repeat_kv(k, self.n_rep)
        v_exp = repeat_kv(v, self.n_rep)
        S = k_exp.size(2)
        drop_p = self.dropout if self.training else 0.0

        if T == S:
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=None, dropout_p=drop_p, is_causal=(T > 1))
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=False)
        else:
            q_idx = torch.arange(start_pos, start_pos + T, device=x.device)[:, None]
            k_idx = torch.arange(S, device=x.device)[None, :]
            mask = torch.where(q_idx >= k_idx, 0.0, float("-inf")).to(q.dtype)
            y = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=mask, dropout_p=drop_p, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(B, T, self.n_head * self.head_dim)
        return self.o_proj(y), new_cache


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        hidden_dim = hidden_dim or default_hidden_dim(dim)
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_head: int, n_kv_head: int | None = None, hidden_dim: int | None = None, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, n_head, n_kv_head=n_kv_head, dropout=dropout)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, layer_cache=None, use_cache: bool = False, start_pos: int = 0):
        a, new_cache = self.attn(self.norm1(x), cos, sin, layer_cache=layer_cache, use_cache=use_cache, start_pos=start_pos)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class QorGPT(nn.Module):
    def __init__(
        self,
        vocab: int = 2048,
        n_layer: int = 5,
        n_head: int = 4,
        n_kv_head: int | None = 2,
        dim: int = 128,
        hidden_dim: int | None = 256,
        seq_len: int = 384,
        dropout: float = 0.0,
        rope_theta: float = 10000.0,
        tie_weights: bool = True,
        codename: str = "1 Luna",
    ):
        super().__init__()
        n_kv_head = n_kv_head or n_head
        hidden_dim = hidden_dim or default_hidden_dim(dim)

        self.codename = codename
        self.vocab = vocab
        self.n_layer = n_layer
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.seq_len = seq_len
        self.rope_theta = rope_theta
        self.tie_weights = tie_weights

        self.tok = nn.Embedding(vocab, dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, n_head, n_kv_head=n_kv_head, hidden_dim=hidden_dim, dropout=dropout) for _ in range(n_layer)]
        )
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        if tie_weights:
            self.head.weight = self.tok.weight

        cos, sin = build_rope_cache(max(seq_len, 2048), dim // n_head, theta=rope_theta)
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        # Масштабированная инициализация (GPT-NeoX / SmallInit) особенно важна для микро-моделей 1M
        std = 0.02
        residual_std = std / math.sqrt(max(1, 2 * self.n_layer))
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=std)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(blk.ffn.w_down.weight, mean=0.0, std=residual_std)

    def set_dropout(self, p: float) -> None:
        self.drop.p = p
        for blk in self.blocks:
            blk.attn.dropout = p
            blk.ffn.drop.p = p

    def _ensure_rope(self, needed_len: int, device) -> None:
        if self._rope_cos.size(0) < needed_len or self._rope_cos.device != device:
            new_len = max(needed_len, self._rope_cos.size(0) * 2)
            cos, sin = build_rope_cache(new_len, self.dim // self.n_head, theta=self.rope_theta, device=device)
            self._rope_cos = cos
            self._rope_sin = sin

    def forward(self, idx: torch.Tensor, kv_cache=None, use_cache: bool = False):
        _, T = idx.shape
        start_pos = 0
        if kv_cache is not None and len(kv_cache) > 0 and kv_cache[0] is not None:
            start_pos = kv_cache[0][0].size(2)

        self._ensure_rope(start_pos + T, idx.device)
        x = self.drop(self.tok(idx))
        new_caches = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            layer_cache = kv_cache[i] if kv_cache is not None else None
            x, new_c = blk(
                x,
                self._rope_cos,
                self._rope_sin,
                layer_cache=layer_cache,
                use_cache=use_cache,
                start_pos=start_pos,
            )
            if use_cache:
                new_caches.append(new_c)

        logits = self.head(self.norm(x))
        if use_cache:
            return logits, new_caches
        return logits

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def configure_optimizers(self, lr: float, weight_decay: float, betas=(0.9, 0.95), device_type: str = "cpu"):
        decay, no_decay = [], []
        seen: set[int] = set()
        for name, p in self.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            if p.ndim >= 2 and "tok" not in name:
                decay.append(p)
            else:
                no_decay.append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        use_fused = device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters
        extra = {"fused": True} if use_fused else {}
        return torch.optim.AdamW(groups, lr=lr, betas=betas, **extra)

    def get_config(self) -> dict:
        return {
            "arch": "qorgpt",
            "codename": self.codename,
            "vocab": self.vocab,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "n_kv_head": self.n_kv_head,
            "dim": self.dim,
            "hidden_dim": self.hidden_dim,
            "seq_len": self.seq_len,
            "rope_theta": self.rope_theta,
            "tie_weights": self.tie_weights,
        }

    @classmethod
    def from_preset(cls, preset_name: str, vocab_override: int = 0, dropout: float = 0.0) -> "QorGPT":
        if preset_name not in MODEL_PRESETS:
            raise ValueError(f"Неизвестный пресет {preset_name!r}. Доступны: {sorted(MODEL_PRESETS)}")
        cfg = dict(MODEL_PRESETS[preset_name])
        if vocab_override > 0:
            cfg["vocab"] = vocab_override
        return cls(dropout=dropout, **cfg)

    @classmethod
    def from_checkpoint(cls, ck: dict, dropout: float = 0.0) -> "QorGPT":
        cfg = dict(ck.get("config") or {})
        sd = dict(ck["state_dict"] if "state_dict" in ck else ck)
        model = cls(
            vocab=int(cfg["vocab"]),
            n_layer=int(cfg["n_layer"]),
            n_head=int(cfg["n_head"]),
            n_kv_head=int(cfg.get("n_kv_head", cfg["n_head"])),
            dim=int(cfg["dim"]),
            hidden_dim=int(cfg.get("hidden_dim", default_hidden_dim(int(cfg["dim"])))),
            seq_len=int(cfg.get("seq_len", 384)),
            dropout=dropout,
            rope_theta=float(cfg.get("rope_theta", 10000.0)),
            tie_weights=bool(cfg.get("tie_weights", True)),
            codename=str(cfg.get("codename", "1 Luna")),
        )
        if model.tie_weights and "head.weight" not in sd and "tok.weight" in sd:
            sd["head.weight"] = sd["tok.weight"]
        model.load_state_dict(sd, strict=True)
        return model
