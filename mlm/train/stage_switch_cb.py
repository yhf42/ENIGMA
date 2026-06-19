from __future__ import annotations

import math
import os
import re
from typing import List, Optional, Tuple

from transformers import TrainerCallback


def _as_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _as_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_trainables(value: Optional[str]) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        items: List[str] = []
        for v in value:
            items.extend(_parse_trainables(str(v)) or [])
        return items or None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() == "all":
        return ["projector", "lora", "cls_head", "llm_base", "encoder"]
    tokens = [t for t in re.split(r"[,\s/|]+", text) if t]
    mapping = {
        "projector": "projector",
        "aligner": "projector",
        "lora": "lora",
        "cls_head": "cls_head",
        "llm": "llm_base",
        "llm_base": "llm_base",
        "base": "llm_base",
        "encoder": "encoder",
    }
    out: List[str] = []
    for token in tokens:
        key = token.strip().lower()
        if key not in mapping:
            raise ValueError(f"Unsupported trainable name: {token}")
        name = mapping[key]
        if name not in out:
            out.append(name)
    return out


def _apply_mlp_warmup() -> dict:
    """Parse stage config from environment variables."""
    stage1_steps = _as_int(os.environ.get("MM_STAGE1_STEPS"))
    stage2_steps = _as_int(os.environ.get("MM_STAGE2_STEPS"))
    stage1_trainables = _parse_trainables(
        os.environ.get("MM_STAGE1_TRAINABLES") or os.environ.get("MM_STAGE1_TRAINABLE")
    )
    stage2_trainables = _parse_trainables(
        os.environ.get("MM_STAGE2_TRAINABLES") or os.environ.get("MM_STAGE2_TRAINABLE")
    )
    return {
        "stage1_steps": stage1_steps,
        "stage2_steps": stage2_steps,
        "stage1_trainables": stage1_trainables,
        "stage2_trainables": stage2_trainables,
    }


def _split_params(
    model,
) -> Tuple[
    List[Tuple[str, object]],
    List[Tuple[str, object]],
    List[Tuple[str, object]],
    List[Tuple[str, object]],
    List[Tuple[str, object]],
]:
    projector: List[Tuple[str, object]] = []
    lora: List[Tuple[str, object]] = []
    cls_head: List[Tuple[str, object]] = []
    llm_base: List[Tuple[str, object]] = []
    encoder: List[Tuple[str, object]] = []

    for name, param in model.named_parameters():
        if "lora_" in name:
            lora.append((name, param))
        elif "cls_head" in name or "mmcls_projector" in name or "time_gap_proj" in name:
            cls_head.append((name, param))
        elif (
            "mm_projector" in name
            or "pmn_projector" in name
            or "mm_encoder.dpm.router" in name
            or "mm_encoder.pmn.router" in name
        ):
            projector.append((name, param))
        elif "mm_encoder" in name:
            encoder.append((name, param))
        elif "language_model" in name:
            llm_base.append((name, param))
        else:
            llm_base.append((name, param))

    print(f"[_split_params] projector: {len(projector)} params")
    print(f"[_split_params] lora: {len(lora)} params")
    print(f"[_split_params] cls_head: {len(cls_head)} params")
    print(f"[_split_params] llm_base: {len(llm_base)} params")
    print(f"[_split_params] encoder: {len(encoder)} params")
    if lora:
        print(f"[_split_params] sample lora names: {[n for n, _ in lora[:3]]}")
    return projector, lora, cls_head, llm_base, encoder


def _set_requires_grad(params: List[Tuple[str, object]], flag: bool) -> int:
    changed = 0
    for _, param in params:
        if param.requires_grad != flag:
            param.requires_grad_(flag)
            if param.grad is not None:
                param.grad = None
            changed += 1
    return changed


def _unwrap_model(model):
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "base_model"):
        model = model.base_model
    if hasattr(model, "model"):
        model = model.model
    return model


class StageSwitchCallback(TrainerCallback):
    def __init__(
        self,
        stage1_steps: Optional[int] = None,
        stage2_steps: Optional[int] = None,
        total_steps: Optional[int] = None,
        stage1_epochs: Optional[float] = None,
        total_epochs: Optional[float] = None,
        stage1_trainables: Optional[List[str]] = None,
        stage2_trainables: Optional[List[str]] = None,
    ) -> None:
        self.stage1_steps = stage1_steps
        self.stage2_steps = stage2_steps
        self.total_steps = total_steps
        self.stage1_epochs = stage1_epochs if stage1_epochs is not None else 0.0
        self.total_epochs = total_epochs if total_epochs is not None else 0.0
        self.stage1_trainables = stage1_trainables
        self.stage2_trainables = stage2_trainables
        self.in_stage2 = False
        self.trainer = None
        self._printed_stage2_end = False

    @classmethod
    def from_env(cls) -> "StageSwitchCallback":
        warmup = _apply_mlp_warmup()
        stage1_steps = warmup.get("stage1_steps")
        stage2_steps = warmup.get("stage2_steps")
        stage1_trainables = warmup.get("stage1_trainables")
        stage2_trainables = warmup.get("stage2_trainables")
        total_steps = _as_int(os.environ.get("MM_TOTAL_STEPS"))
        stage1_epochs = _as_float(os.environ.get("MM_STAGE1_EPOCHS"))
        total_epochs = _as_float(os.environ.get("MM_TOTAL_EPOCHS"))
        return cls(
            stage1_steps=stage1_steps,
            stage2_steps=stage2_steps,
            total_steps=total_steps,
            stage1_epochs=stage1_epochs,
            total_epochs=total_epochs,
            stage1_trainables=stage1_trainables,
            stage2_trainables=stage2_trainables,
        )

    def on_init_end(self, args, state, control, **kwargs):
        self.trainer = kwargs.get("trainer")
        model = kwargs.get("model")
        if model is None and self.trainer is not None:
            model = self.trainer.model
        if model is None:
            return control
        trainables = self._union_trainables()
        if trainables is not None:
            self._apply_trainables(model, trainables)
        return control

    def on_train_begin(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None and self.trainer is not None:
            model = self.trainer.model
        self._resolve_stage_steps(args, state)
        if self.stage1_steps is None:
            self.stage1_steps = 0
        total_steps = self.total_steps or state.max_steps
        print(
            f"[StageSwitch] stage1_steps={self.stage1_steps} total_steps={total_steps} "
            f"stage1_epochs={self.stage1_epochs} total_epochs={self.total_epochs}"
        )

        if model is None:
            return control

        if self.stage1_steps is not None and self.stage1_steps <= 0:
            self._switch_to_stage2(model, state)
            self.in_stage2 = True
        else:
            self._switch_to_stage1(model, state)
            self.in_stage2 = False
        return control

    def on_step_begin(self, args, state, control, **kwargs):
        if self.in_stage2:
            if self.stage2_steps is not None and not self._printed_stage2_end:
                stage2_end = (self.stage1_steps or 0) + self.stage2_steps
                if state.global_step >= stage2_end:
                    print(f"[StageSwitch] stage2_steps reached at step={state.global_step}; staying in stage2.")
                    self._printed_stage2_end = True
            return control
        if self.stage1_steps is None:
            return control
        if state.global_step >= self.stage1_steps:
            model = kwargs.get("model")
            if model is None and self.trainer is not None:
                model = self.trainer.model
            if model is not None:
                self._switch_to_stage2(model, state)
                self.in_stage2 = True
        return control

    def _resolve_stage_steps(self, args, state) -> None:
        if self.stage1_steps is not None:
            return
        if not self.total_epochs:
            self.total_epochs = float(getattr(args, "num_train_epochs", 0) or 0)
        if self.total_steps is None and state.max_steps is not None:
            self.total_steps = int(state.max_steps)
        if self.stage1_epochs and self.total_epochs and self.total_steps:
            ratio = float(self.stage1_epochs) / float(self.total_epochs)
            self.stage1_steps = int(math.floor(self.total_steps * ratio))
            return
        if self.trainer is not None:
            train_dataloader = self.trainer.get_train_dataloader()
            if hasattr(train_dataloader, "__len__"):
                per_device = int(getattr(args, "per_device_train_batch_size", 1) or 1)
                grad_accum = int(getattr(args, "gradient_accumulation_steps", 1) or 1)
                batches = len(train_dataloader)
                steps_per_epoch = int(math.ceil(batches / max(grad_accum, 1)))
                self.stage1_steps = int(self.stage1_epochs * steps_per_epoch)
                if self.total_epochs:
                    self.total_steps = int(self.total_epochs * steps_per_epoch)

    def _apply_requires_grad(
        self,
        model,
        projector: bool,
        lora: bool,
        cls_head: bool,
        llm_base: bool,
        encoder: bool,
    ) -> None:
        projector_params, lora_params, cls_head_params, llm_params, encoder_params = _split_params(model)
        _set_requires_grad(projector_params, projector)
        _set_requires_grad(lora_params, lora)
        _set_requires_grad(cls_head_params, cls_head)
        _set_requires_grad(llm_params, llm_base)
        _set_requires_grad(encoder_params, encoder)

    def _union_trainables(self) -> Optional[List[str]]:
        union = []
        for names in (self.stage1_trainables, self.stage2_trainables):
            if not names:
                continue
            for name in names:
                if name not in union:
                    union.append(name)
        return union or None

    def _apply_trainables(self, model, trainables: List[str]) -> None:
        flags = {
            "projector": False,
            "lora": False,
            "cls_head": False,
            "llm_base": False,
            "encoder": False,
        }
        for name in trainables:
            if name not in flags:
                raise ValueError(f"Unsupported trainable name: {name}")
            flags[name] = True
        self._apply_requires_grad(
            model,
            projector=flags["projector"],
            lora=flags["lora"],
            cls_head=flags["cls_head"],
            llm_base=flags["llm_base"],
            encoder=flags["encoder"],
        )
        self._set_projector_flag(model, flags["projector"])
        self._set_cls_loss_flag(model, flags["cls_head"])

        total_trainable = sum(1 for _, p in model.named_parameters() if p.requires_grad)
        total_params = sum(1 for _ in model.named_parameters())
        print(f"[_apply_trainables] trainables={trainables} -> {total_trainable}/{total_params} params require_grad=True")

    def _switch_to_stage1(self, model, state) -> None:
        if self.stage1_trainables is None:
            return
        self._apply_trainables(model, self.stage1_trainables)
        print(
            f"[StageSwitch] step={state.global_step} epoch={state.epoch} "
            f"stage1 trainables={self.stage1_trainables}"
        )

    def _switch_to_stage2(self, model, state) -> None:
        if self.stage2_trainables is None:
            return
        self._apply_trainables(model, self.stage2_trainables)
        print(
            f"[StageSwitch] step={state.global_step} epoch={state.epoch} "
            f"stage2 trainables={self.stage2_trainables}"
        )

    def _set_projector_flag(self, model, flag: bool) -> None:
        mm_model = _unwrap_model(model)
        if hasattr(mm_model, "set_projector_requires_grad"):
            mm_model.set_projector_requires_grad(flag)

    def _set_cls_loss_flag(self, model, flag: bool) -> None:
        mm_model = _unwrap_model(model)
        if hasattr(mm_model, "set_cls_loss_enabled"):
            mm_model.set_cls_loss_enabled(flag)
            print(f"[StageSwitch] cls_loss_enabled={flag}")
