from __future__ import annotations

from typing import Any, Dict, List

from torch.optim import AdamW
from transformers import Trainer

from swift.plugin.optimizer import optimizers_map


def _parse_positive_float(value: Any, field_name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a float, got: {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be > 0, got: {parsed}")
    return parsed


def _parse_projector_lr_factor(optim_args: Any) -> float:
    if isinstance(optim_args, dict):
        if "projector_lr_factor" not in optim_args:
            raise ValueError("optim_args must contain projector_lr_factor when optimizer=projector_lr.")
        return _parse_positive_float(optim_args["projector_lr_factor"], "projector_lr_factor")

    text = str(optim_args).strip()
    prefix = "projector_lr_factor="
    if not text.startswith(prefix):
        raise ValueError(
            "optim_args must be exactly 'projector_lr_factor=<float>' when optimizer=projector_lr, "
            f"got: {optim_args!r}"
        )
    raw = text[len(prefix):].strip()
    if not raw:
        raise ValueError("projector_lr_factor value is empty in optim_args.")
    return _parse_positive_float(raw, "projector_lr_factor")


def create_projector_lr_optimizer(args, model, dataset):
    base_lr = _parse_positive_float(getattr(args, "learning_rate", None), "learning_rate")
    projector_lr_factor = _parse_projector_lr_factor(getattr(args, "optim_args", None))
    projector_lr = base_lr * projector_lr_factor

    weight_decay = float(getattr(args, "weight_decay", 0.0) or 0.0)
    adam_beta1 = _parse_positive_float(getattr(args, "adam_beta1", None), "adam_beta1")
    adam_beta2 = _parse_positive_float(getattr(args, "adam_beta2", None), "adam_beta2")
    adam_epsilon = _parse_positive_float(getattr(args, "adam_epsilon", None), "adam_epsilon")

    try:
        decay_parameter_names = set(Trainer.get_decay_parameter_names(None, model))
    except Exception as exc:
        raise RuntimeError("Failed to get decay parameter names from Trainer.") from exc

    projector_decay: List[Any] = []
    projector_no_decay: List[Any] = []
    others_decay: List[Any] = []
    others_no_decay: List[Any] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_projector = (
            "mm_projector" in name
            or "pmn_projector" in name
            or "mm_encoder.dpm.router" in name
            or "mm_encoder.pmn.router" in name
        )
        use_decay = name in decay_parameter_names
        if is_projector and use_decay:
            projector_decay.append(param)
        elif is_projector:
            projector_no_decay.append(param)
        elif use_decay:
            others_decay.append(param)
        else:
            others_no_decay.append(param)

    optimizer_grouped_parameters: List[Dict[str, Any]] = []
    if projector_decay:
        optimizer_grouped_parameters.append(
            {
                "params": projector_decay,
                "weight_decay": weight_decay,
                "lr": projector_lr,
                "lr_role": "projector",
                "lr_factor": projector_lr_factor,
            }
        )
    if projector_no_decay:
        optimizer_grouped_parameters.append(
            {
                "params": projector_no_decay,
                "weight_decay": 0.0,
                "lr": projector_lr,
                "lr_role": "projector",
                "lr_factor": projector_lr_factor,
            }
        )
    if others_decay:
        optimizer_grouped_parameters.append(
            {
                "params": others_decay,
                "weight_decay": weight_decay,
                "lr": base_lr,
                "lr_role": "others",
                "lr_factor": 1.0,
            }
        )
    if others_no_decay:
        optimizer_grouped_parameters.append(
            {
                "params": others_no_decay,
                "weight_decay": 0.0,
                "lr": base_lr,
                "lr_role": "others",
                "lr_factor": 1.0,
            }
        )

    if not optimizer_grouped_parameters:
        raise ValueError("No trainable parameters found when building projector_lr optimizer.")

    # Keep non-projector groups first so trainer's default learning_rate reflects global(base) LR.
    ordered_groups: List[Dict[str, Any]] = []
    ordered_groups.extend([g for g in optimizer_grouped_parameters if g.get("lr_role") == "others"])
    ordered_groups.extend([g for g in optimizer_grouped_parameters if g.get("lr_role") == "projector"])

    optimizer = AdamW(
        ordered_groups,
        lr=base_lr,
        betas=(adam_beta1, adam_beta2),
        eps=adam_epsilon,
    )
    return optimizer, None


optimizers_map["projector_lr"] = create_projector_lr_optimizer
