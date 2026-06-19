import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Sequence

class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss (softmax version).

    FL = - alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        gamma: focusing parameter.
        alpha: class weights. Can be:
               - None
               - float scalar (global multiplier)
               - sequence/tensor of shape [C] (per-class weights)
        ignore_index: target value to ignore (e.g., 255 in segmentation). If None, no ignore.
        reduction: 'mean' | 'sum' | 'none'
        eps: numerical stability (rarely needed since we use log_softmax).
    """
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
        ignore_index: Optional[int] = None,
        reduction: str = "mean",
        eps: float = 1e-8,
    ):
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be one of ['mean','sum','none'], got {reduction}")
        self.gamma = float(gamma)
        self.ignore_index = ignore_index
        self.reduction = reduction
        self.eps = float(eps)

        if isinstance(alpha, (list, tuple)):
            alpha = torch.tensor(alpha, dtype=torch.float32)
        self.alpha = alpha  # None / float / Tensor

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: shape [N, C, ...]
            target: shape [N, ...] with int64 class indices in [0, C-1]
        """
        if logits.dim() < 2:
            raise ValueError(f"logits must have shape [N, C, ...], got {logits.shape}")
        n, c = logits.shape[0], logits.shape[1]

        if target.dtype != torch.long:
            target = target.long()

        # Flatten spatial dimensions: [N, C, d1, d2, ...] -> [N, C, S] -> [N*S, C]
        if logits.dim() > 2:
            logits_2d = logits.reshape(n, c, -1).permute(0, 2, 1).reshape(-1, c)
            target_1d = target.reshape(n, -1).reshape(-1)
        else:
            logits_2d = logits
            target_1d = target

        # ignore_index mask
        if self.ignore_index is not None:
            valid = target_1d != self.ignore_index
            if valid.any():
                logits_2d = logits_2d[valid]
                target_1d = target_1d[valid]
            else:
                return logits.sum() * 0.0

        # log_softmax
        log_probs = F.log_softmax(logits_2d, dim=1)           # [M, C]
        log_pt = log_probs.gather(1, target_1d.unsqueeze(1))  # [M, 1]
        log_pt = log_pt.squeeze(1)                            # [M]
        pt = log_pt.exp()                                     # [M]

        focal_factor = (1.0 - pt).clamp(min=0.0, max=1.0).pow(self.gamma)
        loss = -focal_factor * log_pt                          # [M]

        # alpha weighting
        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                alpha_t = self.alpha.to(device=logits.device, dtype=logits.dtype)
                if alpha_t.numel() != c:
                    raise ValueError(f"alpha tensor must have shape [C]={c}, got {alpha_t.numel()}")
                loss = loss * alpha_t.gather(0, target_1d)
            else:

                loss = loss * float(self.alpha)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss



def focal_loss_multiclass(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    alpha: Optional[Union[float, Sequence[float], torch.Tensor]] = None,
    ignore_index: Optional[int] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    return FocalLoss(gamma=gamma, alpha=alpha, ignore_index=ignore_index, reduction=reduction)(logits, target)
