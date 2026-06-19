from pathlib import Path
import os
import torch
from torch import nn
from typing import Tuple, List

from models.clip.bioMedCLIP.biomedclip_text_encoder import BioMedCLIPTextEncoder


def _resolve_project_root() -> Path:
    env_root = os.environ.get("IMGTAB_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


BASE_CKPT_DIR = _resolve_project_root()


class CLIPLoss(torch.nn.Module):
    """
    Loss function for multimodal contrastive learning based off of the CLIP paper.

    Embeddings are taken, L2 normalized and dot product between modalities is calculated to generate a cosine
    similarity between all combinations of subjects in a cross-modal fashion. Tempered by temperature.
    Loss is calculated attempting to match each subject's embeddings between the modalities i.e. the diagonal.
    """

    def __init__(self,
                 temperature: float,
                 lambda_0: float = 0.5) -> None:
        super(CLIPLoss, self).__init__()

        self.temperature = temperature
        self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

        if lambda_0 > 1 or lambda_0 < 0:
            raise ValueError('lambda_0 must be a float between 0 and 1.')
        self.lambda_0 = lambda_0
        self.lambda_1 = 1 - lambda_0

    def forward(self, out0: torch.Tensor, out1: torch.Tensor, indices: List[int] = None) -> Tuple:
        # normalize the embedding onto the unit hypersphere
        out0 = nn.functional.normalize(out0, dim=1)
        out1 = nn.functional.normalize(out1, dim=1)

        # logits = torch.matmul(out0, out1.T) * torch.exp(torch.tensor(self.temperature))
        logits = torch.matmul(out0, out1.T) / self.temperature
        labels = torch.arange(len(out0), device=out0.device)

        loss_0 = self.lambda_0 * self.cross_entropy(logits, labels)
        loss_1 = self.lambda_1 * self.cross_entropy(logits.T, labels)
        loss = loss_0 + loss_1

        return loss, logits, labels

class CLIPTextEncoder(nn.Module):
    def __init__(self, clip_text_fn: str = "bioMedCLIP", device: str = "auto", freeze_text_encoder: bool = True):
        super().__init__()
        self.clip_text_fn = clip_text_fn
        self.freeze_text_encoder = bool(freeze_text_encoder)

        if clip_text_fn != "bioMedCLIP":
            raise ValueError("BGE_DPM_enc only supports clip_text_fn='bioMedCLIP'.")
        ckpt_path = BASE_CKPT_DIR / "ckpt/clip/biomedclip"
        self.encoder = BioMedCLIPTextEncoder(
            ckpt_path=ckpt_path,
            out_token_length=256,
            freeze=self.freeze_text_encoder,
        )

        self.encoder.to(device if device != "auto" else self.device)
        with torch.no_grad():
            self.text_dim = self.encoder.encode(["a"]).shape[-1]

    @property
    def device(self):
        return next(self.encoder.parameters()).device

    def encode(self, texts):
        return self.encoder.encode(texts)

class MMAlignCLIPLoss(nn.Module):
    def __init__(self, args, in_dim, clip_text_fn: str="bioMedCLIP",temperature=0.07, lambda_0=0.5, freeze_text_encoder: bool=True):
        super().__init__()
        self.text_encoder = CLIPTextEncoder(
            clip_text_fn=clip_text_fn,
            freeze_text_encoder=freeze_text_encoder,
        )
        self.text_encoding_dim = self.text_encoder.text_dim
        self.criterion = CLIPLoss(temperature, lambda_0)
        self.img_proj = nn.Linear(in_dim, self.text_encoding_dim, bias=False)
        self.freeze_text_encoder = freeze_text_encoder
        if self.freeze_text_encoder:
            self.text_encoder.eval()
            for param in self.text_encoder.parameters():
                param.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_text_encoder:
            # Keep frozen text encoder deterministic during outer-module train().
            self.text_encoder.eval()
        return self

    def forward(self, img_embd, texts):
        img_embd = self.img_proj(img_embd)
        text_embd = self.text_encoder.encode(texts).to(device=img_embd.device, dtype=img_embd.dtype)
        loss, _, _ = self.criterion(img_embd, text_embd)
        return loss

if __name__ == "__main__":
    class Args:
        temperature = 0.07
        lambda_0 = 0.5
        graph_in_dim = 512

    texts = [
        "a short English description.",
        "another brief sentence for testing.",
        "a clinical note describing patient status.",
        "a succinct report for contrastive learning.",
    ]

    clip_text_fn = "bioMedCLIP"

    args = Args()
    loss_fn = MMAlignCLIPLoss(args, in_dim=args.graph_in_dim, clip_text_fn=clip_text_fn).to("cuda")
    img_embd = torch.randn(len(texts), args.graph_in_dim).to('cuda')
    loss = loss_fn(img_embd, texts)
    print("text encoding dim:", loss_fn.text_encoding_dim)
    print("clip loss:", float(loss))
