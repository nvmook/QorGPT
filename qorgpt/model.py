"""Luna: decoder-only Llama-style модель."""
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .attention import GroupedQueryAttention, rope_table


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        h = x.float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return (h * self.weight.float()).type_as(x)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attn_norm = RMSNorm(c["dim"], c["norm_eps"])
        self.attn = GroupedQueryAttention(c["dim"], c["heads"], c["kv_heads"])
        self.ffn_norm = RMSNorm(c["dim"], c["norm_eps"])
        self.ffn = SwiGLU(c["dim"], c["ffn_dim"])

    def forward(self, x, cos, sin, cache=None):
        a, new_cache = self.attn(self.attn_norm(x), cos, sin, cache)
        x = x + a
        return x + self.ffn(self.ffn_norm(x)), new_cache


class Luna(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.embed = nn.Embedding(cfg["vocab_size"], cfg["dim"])
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["layers"]))
        self.norm = RMSNorm(cfg["dim"], cfg["norm_eps"])
        self.lm_head = nn.Linear(cfg["dim"], cfg["vocab_size"], bias=False)
        self.apply(self._init)
        for b in self.blocks:  # меньшая инициализация выходов residual-веток
            for m in (b.attn.o_proj, b.ffn.down_proj):
                nn.init.normal_(m.weight, std=0.02 / (2 * cfg["layers"]) ** 0.5)
        if cfg["tie_weights"]:
            self.lm_head.weight = self.embed.weight
        cos, sin = rope_table(cfg["dim"] // cfg["heads"], cfg["max_seq_len"], cfg["rope_theta"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.grad_checkpointing = False

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, ids, cache=None, use_cache=False):
        past = cache[0][0].shape[2] if cache else 0
        end = past + ids.shape[1]
        if end > self.cfg["max_seq_len"]:
            raise ValueError(f"длина {end} > context {self.cfg['max_seq_len']}")
        cos, sin = self.cos[past:end], self.sin[past:end]
        x = self.embed(ids)
        new_cache = []
        for i, block in enumerate(self.blocks):
            if self.grad_checkpointing and self.training and not use_cache:
                x, c = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x, c = block(x, cos, sin, cache[i] if cache else None)
            if use_cache:
                new_cache.append(c)
        logits = self.lm_head(self.norm(x))
        return (logits, new_cache) if use_cache else logits
