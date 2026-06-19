from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch
from mlm.encoder.bge_dpm import _build_encoder_inputs, load_mmgrats_encoder


def _get_dpm_router(encoder):
    dpm = getattr(encoder, "dpm", None)
    if dpm is not None and hasattr(dpm, "router"):
        return dpm.router
    pmn = getattr(encoder, "pmn", None)
    if pmn is not None and hasattr(pmn, "router"):
        return pmn.router
    raise ValueError("Encoder must expose dpm.router or pmn.router.")


def load_bge_dpm(
    ckpt_path: str | Path,
    device: str | torch.device | None = None,
    strict: bool = False,
):
    encoder, cfg, load_info = load_mmgrats_encoder(
        ckpt_path=ckpt_path,
        device=device,
        strict=strict,
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    router = _get_dpm_router(encoder)
    for p in router.parameters():
        p.requires_grad = True
    trainable_router = sum(p.numel() for p in router.parameters() if p.requires_grad)
    print(f"[load_bge_dpm] router trainable params: {trainable_router}")
    return encoder, cfg, load_info


load_mmgrats = load_bge_dpm


def build_encoder_inputs(
    batch: Dict[str, torch.Tensor],
    cfg,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return _build_encoder_inputs(batch, cfg, device)


def parse_encoder_outputs(
    enc_out: Dict[str, torch.Tensor],
    enc_inputs: Dict[str, torch.Tensor],
    enc_output_fn: str = "query",
    use_encoder_cls_token=False
) -> Dict[str, torch.Tensor]:
    if enc_output_fn not in {"query", "observe", "all"}:
        raise ValueError(f"Unsupported enc_output_fn: {enc_output_fn}")

    obs_time = enc_inputs.get("obs_time")
    query_time = enc_inputs.get("query_time")

    cls_token_all = enc_out.get("cls_token")
    if cls_token_all is None:
        raise ValueError("enc_out must contain cls_token")

    if enc_output_fn == "query":
        tab = enc_out["tab_embd_query"]
        img = enc_out["img_embd_query"]
        # time = query_time
        time = torch.cat([obs_time, query_time], dim=1)
        cls_token = cls_token_all[:, -query_time.shape[1] :]  # take query time cls token
    elif enc_output_fn == "observe":
        tab = enc_out["tab_embd"]
        img = enc_out["img_embd"]
        time = obs_time
        cls_token = cls_token_all[:, : obs_time.shape[1]]
    else:
        tab = torch.cat([enc_out["tab_embd"], enc_out["tab_embd_query"]], dim=1)
        img = torch.cat([enc_out["img_embd"], enc_out["img_embd_query"]], dim=1)
        time = torch.cat([obs_time, query_time], dim=1)
        cls_token = cls_token_all

    # Encoder image embeddings include an image-level cls token at index 0.
    # Keep it only when explicitly requested by the release config.
    if not use_encoder_cls_token:
        img = img[:, :, 1:, :]

    mm_embd = torch.cat([tab, img], dim=2)
    pmn_selected = enc_out.get("dpm_selected", enc_out.get("pmn_selected"))
    if pmn_selected is None:
        raise ValueError("enc_out must contain dpm_selected or pmn_selected")
    if pmn_selected.dim() != 3:
        raise ValueError(f"Expected pmn_selected shape (B,K,D), got {tuple(pmn_selected.shape)}")
    return {
        "mm_embd": mm_embd,
        "time": time,
        "enc_out": enc_out,
        "cls_token": cls_token,
        "pmn_selected": pmn_selected,
    }
