"""RoPE и causal Grouped Query Attention."""
import torch
import torch.nn.functional as F
from torch import nn


def rope_table(head_dim, max_len, theta):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.outer(torch.arange(max_len).float(), freqs)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """Поворот соседних пар (x0,x1),(x2,x3)... — раскладка llama.cpp (ROPE_TYPE_NORM),
    поэтому веса Q/K экспортируются в GGUF без перестановки."""
    fp32 = x.float()
    a, b = fp32[..., 0::2], fp32[..., 1::2]
    out = torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class GroupedQueryAttention(nn.Module):
    def __init__(self, dim, heads, kv_heads):
        super().__init__()
        if dim % heads:
            raise ValueError("dim должен делиться на heads")
        if heads % kv_heads:
            raise ValueError("heads должен делиться на kv_heads")
        self.heads, self.kv_heads, self.hd = heads, kv_heads, dim // heads
        if self.hd % 2:
            raise ValueError("размер головы должен быть чётным (RoPE)")
        self.q_proj = nn.Linear(dim, heads * self.hd, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(heads * self.hd, dim, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.heads, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv_heads, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv_heads, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        past = 0
        if cache is not None:
            past = cache[0].shape[2]
            k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
        new_cache = (k, v)
        rep = self.heads // self.kv_heads
        if rep > 1:
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        if past == 0:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v)
        else:  # несколько новых токенов поверх кэша: нужна явная маска
            mask = torch.ones(T, past + T, dtype=torch.bool, device=x.device).tril(past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(y.transpose(1, 2).reshape(B, T, -1)), new_cache
