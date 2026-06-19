import torch
import torch.nn as nn

from .net import ViT

# ============================================
# Model Configuration Registry (MODEL_ZOO)
# ============================================

MODEL_ZOO = {
    "vit-s": {
        "type": "vit",
        "hidden_size": 384,
        "num_heads": 6,
        "num_layers": 12,
        "mlp_dim": 1536,
        "feature_dim": 384,
    },

    "vit-b": {
        "type": "vit",
        "hidden_size": 768,
        "num_heads": 12,
        "num_layers": 12,
        "mlp_dim": 3072,
        "feature_dim": 768,
    },

    "vit-l": {
        "type": "vit",
        "hidden_size": 1024,
        "num_heads": 16,
        "num_layers": 24,
        "mlp_dim": 4096,
        "feature_dim": 1024,
    },
}

__all_methods__ = list(MODEL_ZOO.keys())


class Identity(nn.Module):
    def forward(self, x):
        return x



# =========================================================
# image Feautre to proces Processing
# =========================================================

def fea2clinput(features: torch.Tensor, model_name: str) -> torch.Tensor:
    if "vit" not in model_name.lower():
        raise ValueError("BGE_DPM_enc only supports ViT image encoders.")
    return features[:, 0, :]


# =========================================================
# Unified Encoder API
# =========================================================
def create_img_encoder(hparams):
    """
      - hparams.model (vit-s / vit-b / vit-l / or *_3d)
      - hparams.in_channels
      - hparams.input_size
    """
    encoder, feature_dim = monai_ssl_encoder(
        name=hparams.model,
        in_channels=hparams.in_channels,
        input_size=hparams.input_size,
        dropout_rate=getattr(hparams,"drop_rate",0.5),
    )
    return encoder, feature_dim


def monai_ssl_encoder(
        name: str,
        in_channels: int = 1,
        input_size: int = 128,
        dropout_rate: float = 0.5,
):
    # format the image encoder name:
    name = name.lower()
    if name.endswith("_3d"):
        name = name[:-3]

    assert name in MODEL_ZOO, f"Unknown ViT model: {name}"
    cfg = MODEL_ZOO[name]

    model_type = cfg["type"]

    if model_type != "vit":
        raise ValueError(f"BGE_DPM_enc only supports ViT image encoders, got {model_type}.")
    model = ViT(
        in_channels=in_channels,
        img_size=input_size,
        patch_size=16,
        spatial_dims=3,
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        hidden_size=cfg["hidden_size"],
        mlp_dim=cfg["mlp_dim"],
        dropout_rate=dropout_rate,
        use_cls_token=True,
        pos_embed_type="learnable"
    )
    encoder = _ViT_Wrapper(model)
    feature_dim = cfg["feature_dim"]

    return encoder, feature_dim

# =========================================================
# Encoder wrappers
# =========================================================

class _ViT_Wrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0] # (B, 1+N, D) [cls token | patch token]
