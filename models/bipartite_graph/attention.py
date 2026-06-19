import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BipartiteMaskedAttention(nn.Module):
    def __init__(self, dim_q, dim_k, dim_v, out_dim, num_heads, ln=False):
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError("out_dim must be divisible by num_heads")
        self.dim_V = dim_v
        self.num_heads = num_heads
        self.n_dim = out_dim
        self.head_dim = out_dim // num_heads

        self.fc_q = nn.Linear(dim_q, out_dim)
        self.fc_k = nn.Linear(dim_k, out_dim)
        self.fc_v = nn.Linear(dim_k, out_dim)
        if ln:
            self.ln0 = nn.LayerNorm(out_dim)
            self.ln1 = nn.LayerNorm(out_dim)
        self.fc_o = nn.Linear(out_dim, out_dim)

    def forward(self, q, k, mask=None):
        q = self.fc_q(q)
        k_proj = self.fc_k(k)
        v_proj = self.fc_v(k)

        bsz, q_len, _ = q.shape
        _, k_len, _ = k_proj.shape
        num_heads, head_dim = self.num_heads, self.head_dim

        q_heads = q.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        k_heads = k_proj.view(bsz, k_len, num_heads, head_dim).transpose(1, 2)
        v_heads = v_proj.view(bsz, k_len, num_heads, head_dim).transpose(1, 2)

        q_flat = q_heads.reshape(bsz * num_heads, q_len, head_dim)
        k_flat = k_heads.reshape(bsz * num_heads, k_len, head_dim)
        v_flat = v_heads.reshape(bsz * num_heads, k_len, head_dim)

        attn = q_flat.bmm(k_flat.transpose(1, 2)) / math.sqrt(head_dim)
        if mask is not None:
            mask_heads = mask[:, None, :, :].expand(bsz, num_heads, q_len, k_len).reshape(
                bsz * num_heads,
                q_len,
                k_len,
            )
            attn = attn.masked_fill(mask_heads == 0, torch.finfo(attn.dtype).min)

        weights = torch.softmax(attn, dim=2)
        out_flat = q_flat + weights.bmm(v_flat)
        out = out_flat.view(bsz, num_heads, q_len, head_dim).transpose(1, 2).contiguous()
        out = out.view(bsz, q_len, num_heads * head_dim)

        out = out if getattr(self, "ln0", None) is None else self.ln0(out)
        out = out + F.gelu(self.fc_o(out))
        out = out if getattr(self, "ln1", None) is None else self.ln1(out)
        return out
