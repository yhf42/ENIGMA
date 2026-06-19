from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class MMTokenOutputs:
    mm_tokens: torch.Tensor

@dataclass
class MMPMNTokenOutputs:
    mm_tokens: torch.Tensor
    pmn_tokens: torch.Tensor


def sin_time_encoding(time: torch.Tensor, dim: int) -> torch.Tensor:
    """Create sinusoidal time encoding: (B,T) -> (B,T,dim)."""
    if time.dim() != 2:
        raise ValueError(f"Expected time shape (B,T), got {time.shape}")
    device = time.device
    half = dim // 2
    freqs = torch.exp(
        -torch.log(torch.tensor(10000.0, device=device)) * torch.arange(half, device=device) / max(half - 1, 1)
    )
    angles = time.unsqueeze(-1) * freqs
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def flatten_time(x: torch.Tensor) -> torch.Tensor:
    """Flatten (B, T, N, D) -> (B, T*N, D)."""
    if x.dim() != 4:
        raise ValueError(f"Expected 4D tensor (B,T,N,D), got {x.shape}")
    b, t, n, d = x.shape
    return x.reshape(b, t * n, d)


def _add_time_pos_enc(tokens: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    if tokens.dim() != 4:
        raise ValueError(f"Expected tokens shape (B,T,N,D), got {tokens.shape}")
    b, t, _, d = tokens.shape
    time_emb = sin_time_encoding(time, d)  # (B, T, D)
    return tokens + time_emb.unsqueeze(2).expand(b, t, tokens.shape[2], d)


def prepare_mm_tokens(
    enc_out: Dict[str, torch.Tensor],
    mm_projector: nn.Module,
    enc_time_pos_enc: bool = False,
    target_dtype: torch.dtype | None = None,
) -> MMTokenOutputs:
    mm = enc_out["mm_embd"]
    time = enc_out["time"]

    if mm.dim() != 4:
        raise ValueError(f"Expected mm_embd shape (B,T,N,D), got {mm.shape}")

    mm_tokens = mm
    if enc_time_pos_enc:
        mm_tokens = _add_time_pos_enc(mm_tokens, time)

    mm_tokens = flatten_time(mm_tokens)
    mm_tokens = mm_projector(mm_tokens)

    if target_dtype is not None:
        mm_tokens = mm_tokens.to(dtype=target_dtype)
    return MMTokenOutputs(mm_tokens=mm_tokens)

def prepare_mm_pmn_tokens(
    enc_out: Dict[str, torch.Tensor],
    mm_projector: nn.Module,
    pmn_projector: nn.Module,
    enc_time_pos_enc: bool = False,
    target_dtype: torch.dtype | None = None,
) -> MMPMNTokenOutputs:
    mm = enc_out["mm_embd"]
    time = enc_out["time"]
    pmn_tokens = enc_out["pmn_selected"]

    if mm.dim() != 4:
        raise ValueError(f"Expected mm_embd shape (B,T,N,D), got {mm.shape}")

    mm_tokens = mm
    if enc_time_pos_enc:
        mm_tokens = _add_time_pos_enc(mm_tokens, time)

    mm_tokens = flatten_time(mm_tokens)
    mm_tokens = mm_projector(mm_tokens)
    pmn_tokens = pmn_projector(pmn_tokens)
    if target_dtype is not None:
        mm_tokens = mm_tokens.to(dtype=target_dtype)
        pmn_tokens = pmn_tokens.to(dtype=target_dtype)
    return MMPMNTokenOutputs(mm_tokens=mm_tokens, pmn_tokens=pmn_tokens)
