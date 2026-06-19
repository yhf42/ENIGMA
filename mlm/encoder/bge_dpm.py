from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from omegaconf import DictConfig, OmegaConf


from models.network.BGE_DPM_encoder import BGEDPMEncoder

def _load_checkpoint_state(ckpt: dict[str, Any] | str | Path) -> Dict[str, torch.Tensor]:
    """
    Accepts either a loaded checkpoint dict or a path to a checkpoint.
    Returns the raw state_dict-compatible mapping.
    """
    if isinstance(ckpt, (str, Path)):
        ckpt = torch.load(str(ckpt), map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict):
        return ckpt
    raise ValueError(f"Unsupported checkpoint format: {type(ckpt)}")


def _extract_encoder_state(
    ckpt_state: Dict[str, torch.Tensor],
    encoder_state_keys: set[str],
) -> Dict[str, torch.Tensor]:
    direct = {k: v for k, v in ckpt_state.items() if k in encoder_state_keys}
    if direct:
        return direct

    prefixes = ["encoder.", "model.encoder.", "module.encoder."]
    for prefix in prefixes:
        stripped = {
            k[len(prefix):]: v for k, v in ckpt_state.items() if k.startswith(prefix)
        }
        filtered = {k: v for k, v in stripped.items() if k in encoder_state_keys}
        if filtered:
            return filtered

    if any(k.startswith("module.") for k in ckpt_state):
        stripped = {k[len("module."):]: v for k, v in ckpt_state.items()}
        filtered = {k: v for k, v in stripped.items() if k in encoder_state_keys}
        if filtered:
            return filtered

    return {}


def _flatten_release_hparams(hparams: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(hparams, dict) or hparams.get("architecture") != "BGE_DPM_enc":
        return hparams
    encoder = hparams["encoder"]
    graph = hparams["bipartite_graph"]
    dpm = hparams["dpm"]
    return {
        "seq_len": encoder["seq_len"],
        "num_cls": encoder["num_cls"],
        "num_metadata": encoder["num_metadata"],
        "num_tabTS": encoder["num_tabTS"],
        "model": encoder["model"],
        "in_channels": encoder["in_channels"],
        "input_size": encoder["input_size"],
        "drop_rate": encoder["drop_rate"],
        "graph_in_dim": graph["graph_in_dim"],
        "graph_latent_dim": graph["graph_latent_dim"],
        "graph_layers": graph["graph_layers"],
        "graph_num_heads": graph["graph_num_heads"],
        "graph_init_query_fn": graph["graph_init_query_fn"],
        "graph_embd_dropout": graph["graph_embd_dropout"],
        "graph_edge_dropout": graph["graph_edge_dropout"],
        "graph_cl_token": graph["graph_cl_token"],
        "clip_input_fn": graph["clip_input_fn"],
        "dpm_d_proto": dpm["d_proto"],
        "dpm_memory_len": dpm["memory_len"],
        "dpm_text_dim": dpm["text_dim"],
        "dpm_use_text_memory": dpm["use_text_memory"],
        "dpm_w_swav": dpm["w_swav"],
        "dpm_w_txt": dpm["w_txt"],
        "dpm_m_ratio": dpm["m_ratio"],
        "dpm_w_gate_budget": dpm["w_gate_budget"],
        "dpm_w_gate_sharp": dpm["w_gate_sharp"],
        "pmn_d_proto": dpm["d_proto"],
        "pmn_memory_len": dpm["memory_len"],
        "pmn_text_dim": dpm["text_dim"],
        "pmn_use_text_memory": dpm["use_text_memory"],
    }


def load_mmgrats_encoder(
    ckpt_path: str | Path = None,
    device: str | torch.device | None = None,
    strict: bool = False,
) -> Tuple[BGEDPMEncoder, DictConfig, Dict[str, Any]]:
    """
    Load a pretrained BGEDPMEncoder from a Lightning checkpoint, using
    the checkpoint's own `hyper_parameters` as model config.

    The encoder.forward returns a dict with
    observation/query splits:
      - tab_embd: (B, N, C_tab, D)
      - img_embd: (B, N, N_img, D)
      - tab_embd_query: (B, K, C_tab, D)
      - img_embd_query: (B, K, N_img, D)
      - init_tab_embd: (B, N, C_tab, D)
      - init_img_embd: (B, N, N_img, D)

    Returns:
        encoder, resolved_config, load_info
    """
    if ckpt_path is None:
        raise ValueError("ckpt_path is required.")
    # 1) load full checkpoint (needed to read hyper_parameters)
    # NOTE: allow full checkpoint loading (includes OmegaConf objects in hyper_parameters)
    ckpt_full = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    # 2) use checkpoint-stored hyper_parameters as config
    if isinstance(ckpt_full, dict) and "hyper_parameters" in ckpt_full:
        cfg = OmegaConf.create(_flatten_release_hparams(ckpt_full["hyper_parameters"]))
    else:
        raise ValueError("Checkpoint lacks 'hyper_parameters'; cannot build encoder without them.")

    # 3) build model
    encoder = BGEDPMEncoder(cfg)

    # 4) extract encoder weights
    ckpt_state = _load_checkpoint_state(ckpt_full)
    encoder_state = _extract_encoder_state(ckpt_state, set(encoder.state_dict().keys()))
    if not encoder_state:
        raise ValueError(
            "No encoder weights found in checkpoint. "
            "Expected keys like 'encoder.*' or raw encoder state_dict."
        )
    missing, unexpected = encoder.load_state_dict(encoder_state, strict=strict)
    if device is not None:
        encoder = encoder.to(device)
    encoder.eval()
    return encoder, cfg, {"missing_keys": missing, "unexpected_keys": unexpected}

def _build_encoder_inputs(
    batch: Dict[str, torch.Tensor],
    cfg: DictConfig,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    required_keys = ("img", "tab", "missing_mask", "time", "meta_data")
    for key in required_keys:
        if key not in batch:
            raise ValueError(f"mmGraTS._build_encoder_inputs() missing required key: {key}")

    available_len = int(batch["img"].shape[1])
    seq_len = int(getattr(cfg, "seq_len", available_len))
    if seq_len < 2:
        raise ValueError(f"cfg.seq_len must be >= 2, got {seq_len}")
    if seq_len > available_len:
        raise ValueError(
            f"cfg.seq_len={seq_len} exceeds batch temporal length={available_len}. "
            "Please align upstream sequence trimming."
        )

    query_time_idx = int(getattr(cfg, "query_time_idx", 1))  # TODO: pass cfg here if  query_time_idx is not -1
    if query_time_idx < 1 or query_time_idx >= seq_len:
        raise ValueError(
            f"query_time_idx must satisfy 1 <= query_time_idx < seq_len. "
            f"Got query_time_idx={query_time_idx}, seq_len={seq_len}."
        )

    img_full = batch["img"][:, :seq_len].to(device)
    tab_full = batch["tab"][:, :seq_len].to(device)
    missing_full = batch["missing_mask"][:, :seq_len].to(device)
    time = batch["time"][:, :seq_len].to(device)

    meta_mask: Optional[torch.Tensor] = None
    meta_full = batch["meta_data"][:, :seq_len].to(device)
    x_meta = meta_full[:, 0:1, :]

    if "meta_missing_mask" in batch:
        if int(batch["meta_missing_mask"].shape[1]) < seq_len:
            raise ValueError(
                f"meta_missing_mask temporal length {int(batch['meta_missing_mask'].shape[1])} "
                f"is shorter than seq_len={seq_len}."
            )
        meta_missing = batch["meta_missing_mask"][:, :seq_len].to(device)
        meta_mask = (~meta_missing[:, 0:1, :]).bool() # conver missing indicator from 0:observed 1:missing into 0:missing 1:observed
    
    # Note: query time and observed time split 
    observed_time_idx =  seq_len - query_time_idx 

    x_img = img_full[:, : observed_time_idx]
    tab_mask = (~missing_full[:, : observed_time_idx]).bool() # conver missing indicator from 0:observed 1:missing into 0:missing 1:observed
    x_tab = tab_full[:, : observed_time_idx, :] * tab_mask.float()
    obs_time = time[:, : observed_time_idx]
    query_time = time[:, -query_time_idx:]

    return {
        "x_img": x_img,
        "x_tab": x_tab,
        "x_meta": x_meta,
        "obs_time": obs_time,
        "query_time": query_time,
        "tab_mask": tab_mask,
        "meta_mask": meta_mask,
    }

