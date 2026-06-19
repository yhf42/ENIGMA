from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Optional
from huggingface_hub import snapshot_download
import torch
from torch import nn

import open_clip
from open_clip.factory import _MODEL_CONFIGS, HF_HUB_PREFIX


DEFAULT_MODEL_ID = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def _resolve_project_root() -> Path:
    env_root = os.environ.get("IMGTAB_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[3]


DEFAULT_LOCAL_CKPT_DIR = _resolve_project_root() / "ckpt" / "clip" / "biomedclip"


class BioMedCLIPTextEncoder(nn.Module):
    """BioMedCLIP text encoder wrapper using open_clip.

    Behavior:
    - Check DEFAULT_LOCAL_CKPT_DIR (or ckpt_path) for required files; download if missing.
    - Load model weights from the local directory only (no fallback).
    - Tokenizer is local by default; callers may override via tokenizer_name / hf_text_path.
    - encode(): pooled embedding only (default, backward-compatible).
    - encode_with_tokens(): pooled + token-level embeddings.
    """

    def __init__(
        self,
        ckpt_path: Optional[str | Path] = DEFAULT_LOCAL_CKPT_DIR,
        out_token_length: Optional[int] = 256,
        model_id: str = DEFAULT_MODEL_ID,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.freeze = bool(freeze)

        # Ensure local snapshot exists at the configured directory; download if needed.
        ckpt_dir = Path(ckpt_path) if ckpt_path is not None else DEFAULT_LOCAL_CKPT_DIR
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        snapshot_dir = self._ensure_local_snapshot(model_id, ckpt_dir)

        # Load from local snapshot (registers config) to avoid repeated downloads.
        self.model, _ = self._load_local_open_clip(snapshot_dir)

        tokenizer_id = f"local-dir:{snapshot_dir}"

        self.tokenizer = open_clip.get_tokenizer(tokenizer_id)

        if self.freeze:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad_(False)
        else:
            self.model.train()
            for param in self.model.parameters():
                param.requires_grad_(True)

        self.out_token_length = out_token_length

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def _tokenize(self, texts: Iterable[str]) -> torch.LongTensor:
        tokens = self.tokenizer(
            list(texts),
            context_length=self.out_token_length,
        )
        return tokens.to(self.device)

    def _resolve_text_tower(self) -> nn.Module:
        required_attrs = (
            "token_embedding",
            "positional_embedding",
            "transformer",
            "ln_final",
            "text_projection",
        )
        if all(hasattr(self.model, name) for name in required_attrs):
            return self.model

        text_tower = getattr(self.model, "text", None)
        if text_tower is not None and all(hasattr(text_tower, name) for name in required_attrs):
            return text_tower

        model_type = type(self.model).__name__
        if text_tower is None:
            raise RuntimeError(
                f"Unsupported OpenCLIP text structure for {model_type}: missing text tower attrs {required_attrs}."
            )
        text_type = type(text_tower).__name__
        raise RuntimeError(
            f"Unsupported OpenCLIP text structure for {model_type}/{text_type}: "
            f"missing attrs {required_attrs} on both model and model.text."
        )

    def _resolve_attn_mask(
        self,
        text_tower: nn.Module,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        attn_mask = getattr(text_tower, "attn_mask", None)
        if attn_mask is None:
            attn_mask = getattr(self.model, "attn_mask", None)
        if not isinstance(attn_mask, torch.Tensor):
            return None
        if attn_mask.ndim >= 2 and attn_mask.shape[0] >= seq_len and attn_mask.shape[1] >= seq_len:
            attn_mask = attn_mask[:seq_len, :seq_len]
        if torch.is_floating_point(attn_mask):
            return attn_mask.to(device=device, dtype=dtype)
        return attn_mask.to(device=device)

    @staticmethod
    def _run_transformer(
        transformer: nn.Module,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if attn_mask is not None:
            try:
                return transformer(x, attn_mask=attn_mask)
            except TypeError:
                try:
                    return transformer(x, attn_mask)
                except TypeError:
                    pass
        return transformer(x)

    def _try_encode_with_output_tokens(self, tokens: torch.LongTensor) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        text_tower = getattr(self.model, "text", None)
        if text_tower is None or not hasattr(text_tower, "output_tokens"):
            return None

        original_output_tokens = bool(getattr(text_tower, "output_tokens"))
        try:
            setattr(text_tower, "output_tokens", True)
            outputs = text_tower(tokens)
        finally:
            setattr(text_tower, "output_tokens", original_output_tokens)

        if not isinstance(outputs, tuple) or len(outputs) < 2:
            return None
        pooled, token_embeddings = outputs[0], outputs[1]
        if not isinstance(pooled, torch.Tensor) or not isinstance(token_embeddings, torch.Tensor):
            return None
        return pooled, token_embeddings

    def _encode_text_with_tokens(self, tokens: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor]:
        output_tokens_result = self._try_encode_with_output_tokens(tokens)
        if output_tokens_result is not None:
            return output_tokens_result

        text_tower = self._resolve_text_tower()

        token_embedding = getattr(text_tower, "token_embedding")
        positional_embedding = getattr(text_tower, "positional_embedding")
        transformer = getattr(text_tower, "transformer")
        ln_final = getattr(text_tower, "ln_final")
        text_projection = getattr(text_tower, "text_projection")

        x = token_embedding(tokens)
        if positional_embedding.shape[0] < x.shape[1]:
            raise RuntimeError(
                f"Token length {x.shape[1]} exceeds positional embedding length {positional_embedding.shape[0]}."
            )
        pos = positional_embedding[: x.shape[1]].to(device=x.device, dtype=x.dtype)
        x = x + pos

        x = x.permute(1, 0, 2)
        attn_mask = self._resolve_attn_mask(text_tower, seq_len=x.shape[0], device=x.device, dtype=x.dtype)
        x = self._run_transformer(transformer, x, attn_mask=attn_mask)
        x = x.permute(1, 0, 2)
        token_embeddings = ln_final(x)

        eot_index = tokens.argmax(dim=-1)
        pooled = token_embeddings[torch.arange(token_embeddings.shape[0], device=token_embeddings.device), eot_index]
        if text_projection is not None:
            if isinstance(text_projection, nn.Linear):
                pooled = text_projection(pooled)
            else:
                pooled = pooled @ text_projection

        return pooled, token_embeddings

    def encode(
        self,
        texts: Iterable[str],
        return_all_tokens: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        tokens = self._tokenize(texts)
        if self.freeze:
            with torch.no_grad():
                if return_all_tokens:
                    return self._encode_text_with_tokens(tokens)
                return self.model.encode_text(tokens)
        if return_all_tokens:
            return self._encode_text_with_tokens(tokens)
        return self.model.encode_text(tokens)

    def encode_with_tokens(self, texts: Iterable[str]) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self._tokenize(texts)
        if self.freeze:
            with torch.no_grad():
                return self._encode_text_with_tokens(tokens)
        return self._encode_text_with_tokens(tokens)

    def forward(self, texts: Iterable[str]) -> torch.Tensor:  # type: ignore[override]
        return self.encode(texts, return_all_tokens=False)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _ensure_local_snapshot(model_id: str, target_dir: Path) -> Path:
        """Download BioMedCLIP weights into target_dir if missing, return snapshot path."""
        config_path = target_dir / "open_clip_config.json"
        model_path = target_dir / "open_clip_pytorch_model.bin"
        if not (config_path.exists() and model_path.exists()):
            allow_download = os.environ.get("HF_ALLOW_DOWNLOAD", "1").strip() not in {"0", "false", "False"}
            if not allow_download:
                raise FileNotFoundError(
                    f"BioMedCLIP checkpoint not found at {target_dir}. "
                    "Set HF_ALLOW_DOWNLOAD=1 to enable auto-download."
                )
            snapshot_download(
                repo_id=model_id,
                local_dir=target_dir,
                local_dir_use_symlinks=False,
                allow_patterns=[
                    "open_clip_config.json",
                    "open_clip_pytorch_model.bin",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "vocab.txt",
                    "*.safetensors",
                    "*.bin",
                ],
            )
        return target_dir

    @staticmethod
    def _load_local_open_clip(local_dir: Path) -> tuple[nn.Module, Optional[str]]:
        """Load OpenCLIP model from a local directory containing open_clip_config.json."""
        config_path = local_dir / "open_clip_config.json"
        model_path = local_dir / "open_clip_pytorch_model.bin"
        if not config_path.exists():
            raise FileNotFoundError(f"Missing open_clip_config.json at {config_path}")
        if not model_path.exists():
            raise FileNotFoundError(f"Missing open_clip_pytorch_model.bin at {model_path}")

        with config_path.open("r", encoding="utf-8") as f:
            config = json.load(f)
        model_cfg = config.get("model_cfg", {})
        preprocess_cfg = config.get("preprocess_cfg", {})

        model_name = "biomedclip_local"
        if (
            not model_name.startswith(HF_HUB_PREFIX)
            and model_name not in _MODEL_CONFIGS
            and model_cfg
        ):
            _MODEL_CONFIGS[model_name] = model_cfg

        model, _, _ = open_clip.create_model_and_transforms(
            model_name=model_name,
            pretrained=str(model_path),
            **{f"image_{k}": v for k, v in preprocess_cfg.items()},
        )

        suggested_tokenizer = model_cfg.get("text_cfg", {}).get("hf_tokenizer_name")
        return model, suggested_tokenizer


if __name__ == "__main__":
    texts = ["a short biomedical sentence.",
             "a clinical diagnosis summary.",
             "This record represents a subject with normal neuropsychology. ADAS13 score is normal. MMSE score is normal. CDRSB score is normal. LDELTOTAL performance is normal. TRABSCOR performance is normal. Hippocampus volume is within the normal range. Parahippocampal volume is within the normal range. CerebralCortex volume is within the normal range. Ventricles volume is within the normal range. FrontalLobe volume is within the normal range."]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = BioMedCLIPTextEncoder().to(device)
    pooled = encoder.encode(texts)
    pooled_full, token_embeddings = encoder.encode_with_tokens(texts)
    max_diff = (pooled - pooled_full).abs().max().item()
    print("BioMedCLIP pooled embedding shape:", tuple(pooled.shape))
    print("BioMedCLIP token embedding shape:", tuple(token_embeddings.shape))
    print("Max abs diff between pooled paths:", max_diff)
    print("Local ckpt directory:", DEFAULT_LOCAL_CKPT_DIR)
