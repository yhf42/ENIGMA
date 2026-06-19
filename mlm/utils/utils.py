from __future__ import annotations

import json
import math
import os
import re
import shlex
import subprocess
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _cfg_get(cfg, key: str, default=None):
    """Return nested config value by key with a default fallback."""
    from omegaconf import OmegaConf

    return OmegaConf.select(cfg, key, default=default)


def _add_arg(cmd: List[str], flag: str, value: Optional[Any]) -> None:
    """Append a CLI flag and value if the value is not empty."""
    if value is None:
        return
    if isinstance(value, str) and value.strip() == "":
        return
    cmd.extend([flag, str(value)])


def _add_list_arg(cmd: List[str], flag: str, value: Optional[Any]) -> None:
    """Append a CLI flag with a comma-joined list or scalar value."""
    if value is None:
        return
    try:
        from omegaconf import ListConfig
    except Exception:
        ListConfig = ()
    if isinstance(value, ListConfig):
        value = list(value)
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return
        cmd.extend([flag, ",".join(map(str, value))])
    else:
        s = str(value).strip()
        if s:
            cmd.extend([flag, s])


def _parse_positive_float(value: Optional[Any], field_name: str) -> Optional[float]:
    """Parse a config value as positive float, returning None when unset."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a float, got: {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be > 0, got: {parsed}")
    return parsed


def _to_extra_args_list(extra_args: Optional[Any]) -> List[str]:
    """Normalize extra args into a flat list of CLI arguments."""
    if extra_args is None:
        return []
    try:
        from omegaconf import ListConfig
    except Exception:
        ListConfig = ()
    if isinstance(extra_args, ListConfig):
        extra_args = list(extra_args)
    if isinstance(extra_args, (list, tuple)):
        return [str(x) for x in extra_args]
    s = str(extra_args).strip()
    if not s:
        return []
    return shlex.split(s)


def parse_dataset_split(tokens: List[str]) -> str:
    """Parse dataset split (train/validation/test) from a list of tokens."""
    for token in tokens:
        t = token.lower()
        if t in {"validation", "valid", "val"}:
            return "validation"
        if t in {"test", "testing"}:
            return "test"
        if t in {"train", "training"}:
            return "train"
    return "train"


def _resolve_train_dataset_path(cfg, orig_cwd: Path) -> Optional[Path]:
    """Resolve data.qa_train to an absolute local path when available."""
    qa_train = _cfg_get(cfg, "data.qa_train")
    if not qa_train:
        return None
    candidate = Path(str(qa_train))
    if not candidate.is_absolute():
        candidate = (orig_cwd / candidate)
    if candidate.exists():
        return candidate.resolve()
    return None


def _count_non_empty_lines(path: Path) -> int:
    """Count non-empty lines in a text file."""
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _get_world_size() -> int:
    """Read world size from env with a safe fallback to 1."""
    value = os.environ.get("WORLD_SIZE") or os.environ.get("LOCAL_WORLD_SIZE") or "1"
    try:
        return max(int(value), 1)
    except ValueError:
        return 1


def _compute_steps_per_epoch(num_samples: int, per_device_bs: int, grad_accum: int, world_size: int) -> int:
    """Compute optimizer steps per epoch for distributed training."""
    if num_samples <= 0:
        return 0
    total_batch = max(per_device_bs, 1) * max(world_size, 1)
    batches = int(math.ceil(num_samples / total_batch))
    return int(math.ceil(batches / max(grad_accum, 1)))


def _compute_stage_steps(
    cfg,
    orig_cwd: Path,
    stage1_epochs: float,
    total_epochs: float,
) -> Tuple[Optional[int], Optional[int]]:
    """Compute stage-1 and total steps from config and dataset size."""
    max_steps = _cfg_get(cfg, "train.max_steps", None)
    if max_steps:
        total_steps = int(max_steps)
        stage1_steps = int(math.floor(total_steps * (stage1_epochs / total_epochs))) if total_epochs else 0
        return stage1_steps, total_steps

    dataset_path = _resolve_train_dataset_path(cfg, orig_cwd)
    if dataset_path is None:
        return None, None

    per_device_bs = int(_cfg_get(cfg, "train.per_device_train_batch_size", 1) or 1)
    grad_accum = int(_cfg_get(cfg, "train.gradient_accumulation_steps", 1) or 1)
    num_samples = _count_non_empty_lines(dataset_path)
    steps_per_epoch = _compute_steps_per_epoch(num_samples, per_device_bs, grad_accum, _get_world_size())
    if steps_per_epoch <= 0:
        return None, None

    stage1_steps = int(stage1_epochs * steps_per_epoch)
    total_steps = int(total_epochs * steps_per_epoch)
    return stage1_steps, total_steps


def _merge_train_defaults(cfg, stage_train) -> None:
    """Merge missing training keys from a stage config into the main config."""
    from omegaconf import OmegaConf

    for key, value in stage_train.items():
        if key == "num_train_epochs":
            continue
        cur = OmegaConf.select(cfg, f"train.{key}", default=None)
        if cur is None:
            OmegaConf.update(cfg, f"train.{key}", value, merge=True)


def _compose_unified_cfg(cfg):
    """Compose a unified config by merging stage-specific overrides."""
    from omegaconf import OmegaConf

    base_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    stage1 = OmegaConf.select(cfg, "train_stage1", default=None)
    stage2 = OmegaConf.select(cfg, "train_stage2", default=None)

    stage1_mm = OmegaConf.select(stage1, "mm", default=None) if stage1 is not None else None
    if stage1_mm is not None:
        base_cfg.mm = OmegaConf.merge(base_cfg.mm, stage1_mm)

    stage2_model = OmegaConf.select(stage2, "model", default=None) if stage2 is not None else None
    if stage2_model is not None:
        base_cfg.model = OmegaConf.merge(base_cfg.model, stage2_model)

    stage2_train = OmegaConf.select(stage2, "train", default=None) if stage2 is not None else None
    stage1_train = OmegaConf.select(stage1, "train", default=None) if stage1 is not None else None
    if stage2_train is not None:
        _merge_train_defaults(base_cfg, stage2_train)
    if stage1_train is not None:
        _merge_train_defaults(base_cfg, stage1_train)

    return base_cfg


def _resolve_paths(cfg, orig_cwd: Path):
    """Resolve dataset/output paths relative to the original working directory."""
    qa_train = _cfg_get(cfg, "data.qa_train")
    if qa_train:
        cfg.data.qa_train = _resolve_path(str(qa_train), orig_cwd)

    qa_val = _cfg_get(cfg, "data.qa_val")
    if qa_val:
        cfg.data.qa_val = _resolve_path(str(qa_val), orig_cwd)

    qa_test = _cfg_get(cfg, "data.qa_test")
    if qa_test:
        cfg.data.qa_test = _resolve_path(str(qa_test), orig_cwd)

    test_jsonl = _cfg_get(cfg, "data.test_jsonl")
    if test_jsonl:
        cfg.data.test_jsonl = _resolve_path(str(test_jsonl), orig_cwd)

    data_image_path = _cfg_get(cfg, "data.data_image_path")
    if data_image_path:
        cfg.data.data_image_path = _resolve_path(str(data_image_path), orig_cwd)

    data_tabular_path = _cfg_get(cfg, "data.data_tabular_path")
    if data_tabular_path:
        cfg.data.data_tabular_path = _resolve_path(str(data_tabular_path), orig_cwd)

    project_out = _cfg_get(cfg, "project.output_dir")
    if project_out and not Path(str(project_out)).is_absolute():
        cfg.project.output_dir = str((orig_cwd / str(project_out)).resolve())
    return cfg


def _looks_like_model_dir(path: Path) -> bool:
    """Return True if the directory contains a usable HF-style model checkpoint."""
    def _has_config_and_weights(p: Path) -> bool:
        if not (p / "config.json").is_file():
            return False
        if (p / "pytorch_model.bin").is_file():
            return True
        if (p / "pytorch_model.bin.index.json").is_file():
            return True
        if (p / "model.safetensors").is_file():
            return True
        if (p / "model.safetensors.index.json").is_file():
            return True
        if any(p.glob("model-*.safetensors")):
            return True
        if any(p.glob("pytorch_model-*.bin")):
            return True
        return False

    if _has_config_and_weights(path):
        return True
    snapshots = path / "snapshots"
    if snapshots.is_dir():
        for snap in snapshots.iterdir():
            if snap.is_dir() and _has_config_and_weights(snap):
                return True
    return False


def _resolve_model_checkpoint(cfg, orig_cwd: Path) -> bool:
    """Resolve model.name_or_path to a local checkpoint if available."""
    model_value = _cfg_get(cfg, "model.name_or_path", None)
    if not model_value:
        return False
    model_str = str(model_value)

    # 1) If user already points to an existing local path, use it directly.
    model_path = Path(model_str)
    if model_path.is_absolute() or (orig_cwd / model_path).exists():
        if not model_path.is_absolute():
            model_path = (orig_cwd / model_path).resolve()
        if model_path.exists():
            cfg.model.name_or_path = str(model_path)
            return True

    # 2) If modelscope cache already has this repo, switch to local cache path.
    cache_root = None
    extra_env = _cfg_get(cfg, "env", None)
    if hasattr(extra_env, "get"):
        cache_root = extra_env.get("MODELSCOPE_CACHE")
    if not cache_root:
        cache_root = os.environ.get("MODELSCOPE_CACHE")
    if not cache_root:
        cache_root = str(orig_cwd / "ckpts" / "llm")

    cache_root_path = Path(str(cache_root))
    if not cache_root_path.is_absolute():
        cache_root_path = (orig_cwd / cache_root_path).resolve()

    if "/" not in model_str:
        return False
    org, name = model_str.split("/", 1)
    base_dir = cache_root_path / "models" / org
    if not base_dir.exists():
        return False

    candidates = [base_dir / name]
    alt_name = name.replace(".", "___")
    if alt_name != name:
        candidates.append(base_dir / alt_name)

    for candidate in candidates:
        if candidate.exists() and _looks_like_model_dir(candidate):
            cfg.model.name_or_path = str(candidate)
            return True

    return False


def build_swift_sft_cmd(cfg) -> List[str]:
    """Build the swift sft CLI command list from a Hydra config."""
    cmd: List[str] = ["swift", "sft"]

    _add_arg(cmd, "--model", _cfg_get(cfg, "model.name_or_path"))
    _add_arg(cmd, "--dataset", "mmgrats_qa:train")
    _add_arg(cmd, "--train_type", _cfg_get(cfg, "model.train_type"))
    _add_arg(cmd, "--model_type", _cfg_get(cfg, "model.model_type"))
    _add_arg(cmd, "--template", _cfg_get(cfg, "model.template"))

    _add_arg(cmd, "--lora_rank", _cfg_get(cfg, "model.lora_rank"))
    _add_arg(cmd, "--lora_alpha", _cfg_get(cfg, "model.lora_alpha"))
    _add_arg(cmd, "--lora_dropout", _cfg_get(cfg, "model.lora_dropout", None))
    _add_list_arg(cmd, "--target_modules", _cfg_get(cfg, "model.target_modules"))

    _add_arg(cmd, "--num_train_epochs", _cfg_get(cfg, "train.num_train_epochs"))
    _add_arg(cmd, "--per_device_train_batch_size", _cfg_get(cfg, "train.per_device_train_batch_size"))
    _add_arg(cmd, "--gradient_accumulation_steps", _cfg_get(cfg, "train.gradient_accumulation_steps"))
    _add_arg(cmd, "--learning_rate", _cfg_get(cfg, "train.learning_rate"))
    projector_lr_factor = _parse_positive_float(_cfg_get(cfg, "train.projector_lr_factor", None), "train.projector_lr_factor")
    if projector_lr_factor is not None and projector_lr_factor != 1.0:
        _add_arg(cmd, "--optimizer", "projector_lr")
        _add_arg(cmd, "--optim_args", f"projector_lr_factor={projector_lr_factor}")
    _add_arg(cmd, "--weight_decay", _cfg_get(cfg, "train.weight_decay", None))
    _add_arg(cmd, "--warmup_ratio", _cfg_get(cfg, "train.warmup_ratio", None))
    _add_arg(cmd, "--lr_scheduler_type", _cfg_get(cfg, "train.lr_scheduler_type", None))
    _add_arg(cmd, "--lr_scheduler_kwargs", _cfg_get(cfg, "train.lr_scheduler_kwargs", None))
    _add_arg(cmd, "--torch_dtype", _cfg_get(cfg, "train.torch_dtype"))
    _add_arg(cmd, "--max_steps", _cfg_get(cfg, "train.max_steps", None))
    _add_arg(cmd, "--dataset_shuffle", _cfg_get(cfg, "train.dataset_shuffle", None))
    _add_arg(cmd, "--val_dataset_shuffle", _cfg_get(cfg, "train.val_dataset_shuffle", None))

    out = _resolve_output_root(cfg)
    _add_arg(cmd, "--output_dir", str(out))

    _add_arg(cmd, "--val_dataset", "mmgrats_qa:validation")
    eval_iters = _cfg_get(cfg, "train.eval_iters", None)
    try:
        eval_iters_int = int(eval_iters) if eval_iters is not None else None
    except (TypeError, ValueError):
        eval_iters_int = None
    if eval_iters_int is not None and eval_iters_int > 0:
        _add_arg(cmd, "--eval_iters", eval_iters_int)
    _add_arg(cmd, "--per_device_eval_batch_size", _cfg_get(cfg, "train.per_device_eval_batch_size", 4))

    task_type = str(_cfg_get(cfg, "mm.task_type", "sft") or "sft").strip().lower()
    if task_type != "cls":
        # Keep metric args optional for compatibility across swift versions.
        _add_arg(cmd, "--metric", "acc")
        _add_arg(cmd, "--acc_strategy", "token")

    val_check_steps = _cfg_get(cfg, "train.val_check_steps", None)
    save_strategy = _cfg_get(cfg, "train.save_strategy", None)
    save_steps = _cfg_get(cfg, "train.save_steps", None)
    if val_check_steps:
        _add_arg(cmd, "--eval_strategy", "steps")
        _add_arg(cmd, "--eval_steps", val_check_steps)
        if save_strategy is None:
            _add_arg(cmd, "--save_strategy", "steps")
            _add_arg(cmd, "--save_steps", val_check_steps)
            save_strategy = "steps"
        elif str(save_strategy).lower() == "steps":
            _add_arg(cmd, "--save_strategy", "steps")
            _add_arg(cmd, "--save_steps", save_steps or val_check_steps)
    if save_strategy is not None and str(save_strategy).lower() != "steps":
        _add_arg(cmd, "--save_strategy", save_strategy)
    if save_steps is not None and str(save_strategy).lower() == "steps":
        _add_arg(cmd, "--save_steps", save_steps)
    _add_arg(cmd, "--save_total_limit", _cfg_get(cfg, "train.save_total_limit", None))
    create_ckpt_symlink = _cfg_get(cfg, "train.create_checkpoint_symlink", None)
    if create_ckpt_symlink is not None:
        _add_arg(cmd, "--create_checkpoint_symlink", str(bool(create_ckpt_symlink)))

    # freeze strategy (explicit bools for multimodal defaults)
    freeze_vit = _cfg_get(cfg, "mm.freeze_encoder", None)
    freeze_llm = _cfg_get(cfg, "mm.freeze_llm", None)
    freeze_aligner = _cfg_get(cfg, "mm.freeze_aligner", None)
    if freeze_vit is not None:
        _add_arg(cmd, "--freeze_vit", str(freeze_vit))
    if freeze_llm is not None:
        _add_arg(cmd, "--freeze_llm", str(freeze_llm))
    if freeze_aligner is not None:
        _add_arg(cmd, "--freeze_aligner", str(freeze_aligner))

    external_plugins = _cfg_get(cfg, "swift.external_plugins", None)
    try:
        from omegaconf import ListConfig
    except Exception:
        ListConfig = ()
    if isinstance(external_plugins, ListConfig):
        external_plugins = list(external_plugins)
    # For sft task_type, replace callback_cls.py with callback.py
    if task_type == "sft" and isinstance(external_plugins, (list, tuple)):
        external_plugins = [
            "plugin/callback.py" if str(p).strip() == "plugin/callback_cls.py" else str(p)
            for p in external_plugins
        ]
    if isinstance(external_plugins, (list, tuple)) and external_plugins:
        # argparse for List[str] expects one flag followed by multiple values.
        cmd.append("--external_plugins")
        cmd.extend([str(p) for p in external_plugins])
    else:
        _add_arg(cmd, "--external_plugins", external_plugins)

    extra_args = _to_extra_args_list(_cfg_get(cfg, "swift.extra_args", None))
    if bool(_cfg_get(cfg, "wandb.enable", False)):
        has_report = False
        has_run_name = False
        for arg in extra_args:
            if arg == "--report_to" or arg.startswith("--report_to="):
                has_report = True
            if arg == "--run_name" or arg.startswith("--run_name="):
                has_run_name = True
        if not has_report:
            extra_args = ["--report_to", "wandb", *extra_args]
        if not has_run_name:
            exp_name = _cfg_get(cfg, "project.exp_name", "sft_mm")
            extra_args = ["--run_name", str(exp_name), *extra_args]
        # Add logging_group if group is configured
        group = _cfg_get(cfg, "wandb.group", None)
        if group:
            os.environ.setdefault("WANDB_RUN_GROUP", str(group))
    if extra_args:
        cmd.extend(extra_args)

    return cmd


def build_swift_infer_cmd(cfg) -> List[str]:
    """Build the swift infer CLI command list from a Hydra config."""
    cmd: List[str] = ["swift", "infer"]

    _add_arg(cmd, "--model", _cfg_get(cfg, "model.name_or_path"))
    _add_arg(cmd, "--model_type", _cfg_get(cfg, "model.model_type", None))
    _add_arg(cmd, "--template", _cfg_get(cfg, "model.template", None))

    adapters = _cfg_get(cfg, "infer.adapters", None)
    if adapters is not None:
        _add_list_arg(cmd, "--adapters", adapters)
        _add_arg(cmd, "--train_type", _cfg_get(cfg, "model.train_type", None))

    _add_arg(cmd, "--val_dataset", "mmgrats_qa:validation")

    result_path = _cfg_get(cfg, "infer.result_path", None)
    if result_path is None:
        output_dir = _cfg_get(cfg, "project.output_dir", "outputs")
        result_path = str(Path(str(output_dir)) / "infer_result.jsonl")
    _add_arg(cmd, "--result_path", result_path)

    _add_arg(cmd, "--max_new_tokens", _cfg_get(cfg, "infer.max_new_tokens", None))
    _add_arg(cmd, "--max_batch_size", _cfg_get(cfg, "infer.max_batch_size", 16))
    _add_arg(cmd, "--temperature", _cfg_get(cfg, "infer.temperature", None))
    _add_arg(cmd, "--top_p", _cfg_get(cfg, "infer.top_p", None))
    _add_arg(cmd, "--top_k", _cfg_get(cfg, "infer.top_k", None))
    _add_arg(cmd, "--repetition_penalty", _cfg_get(cfg, "infer.repetition_penalty", None))
    _add_list_arg(cmd, "--stop_words", _cfg_get(cfg, "infer.stop_words", None))

    external_plugins = _cfg_get(cfg, "swift.external_plugins", None)
    try:
        from omegaconf import ListConfig
    except Exception:
        ListConfig = ()
    if isinstance(external_plugins, ListConfig):
        external_plugins = list(external_plugins)
    if isinstance(external_plugins, (list, tuple)) and external_plugins:
        # argparse for List[str] expects one flag followed by multiple values.
        cmd.append("--external_plugins")
        cmd.extend([str(p) for p in external_plugins])
    else:
        _add_arg(cmd, "--external_plugins", external_plugins)

    extra_args = _to_extra_args_list(_cfg_get(cfg, "swift.extra_args", None))
    if extra_args:
        cmd.extend(extra_args)

    return cmd


def build_env(
    cfg,
    include_stage_keys: bool = False,
    use_local_model: bool = False,
    run_mode: Optional[str] = None,
) -> Dict[str, str]:
    """Build environment variables for swift runs, with optional stage keys."""
    import hydra

    env = os.environ.copy()

    if bool(_cfg_get(cfg, "wandb.enable", False)):
        project = _cfg_get(cfg, "wandb.project", "")
        name = _cfg_get(cfg, "wandb.name", "")
        if not name:
            name = _cfg_get(cfg, "project.exp_name", "")
        entity = _cfg_get(cfg, "wandb.entity", "")
        group = _cfg_get(cfg, "wandb.group", "")
        if project:
            env["WANDB_PROJECT"] = str(project)
        if name:
            env["WANDB_NAME"] = str(name)
        if entity:
            env["WANDB_ENTITY"] = str(entity)
        if group:
            env["WANDB_RUN_GROUP"] = str(group)  # wandb uses WANDB_RUN_GROUP for grouping
        # Set WANDB_DIR to exp output root; it will be moved to run dir after training
        exp_output_root = _resolve_output_root(cfg)
        env["WANDB_DIR"] = str(exp_output_root)

    extra_env = _cfg_get(cfg, "env", None)
    try:
        from omegaconf import DictConfig, OmegaConf
    except Exception:
        DictConfig = ()
        OmegaConf = None
    if isinstance(extra_env, DictConfig) and OmegaConf is not None:
        extra_env = OmegaConf.to_container(extra_env, resolve=True)
    if isinstance(extra_env, dict):
        for k, v in extra_env.items():
            if v is None:
                continue
            env[str(k)] = str(v)

    if run_mode:
        env["MM_RUN_MODE"] = str(run_mode)

    task_type = str(_cfg_get(cfg, "mm.task_type", "sft") or "sft").strip().lower()
    instruction_pattern = str(_cfg_get(cfg, "data.instruction_pattern", "") or "")
    if task_type == "sft" and "json_out" not in instruction_pattern:
        raise ValueError(
            f"mm.task_type=sft requires data.instruction_pattern to contain 'json_out', "
            f"got: {instruction_pattern!r}"
        )

    mm_keys = {
        "MM_ENCODER_CKPT": _cfg_get(cfg, "mm.encoder_ckpt"),
        "MM_DATA_IMAGE_PATH": _cfg_get(cfg, "data.data_image_path"),
        "MM_DATA_TABULAR_PATH": _cfg_get(cfg, "data.data_tabular_path"),
        "MM_ENC_OUTPUT_FN": _cfg_get(cfg, "mm.enc_output_fn"),
        "MM_ENC_TIME_POS_ENC": _cfg_get(cfg, "mm.enc_time_pos_enc"),
        "MM_USE_ENCODER_CLS_TOKEN": _cfg_get(cfg, "mm.use_encoder_cls_token"),
        "MM_BASE_MODEL_TYPE": _cfg_get(cfg, "mm.base_model_type"),
        "MM_USE_VARIABLES_NAME": _cfg_get(cfg, "mm.use_variables_name"),
        "MM_TASK_TYPE": _cfg_get(cfg, "mm.task_type"),
        "MM_CLS_NUM_LAYERS": _cfg_get(cfg, "mm.cls_num_layers"),
        "MM_CLS_HIDDEN_DIM": _cfg_get(cfg, "mm.cls_hidden_dim"),
        "MM_CLS_NUM_CLASSES": _cfg_get(cfg, "mm.cls_num_classes"),
        "MM_CLS_TIME_GAP_ENC": _cfg_get(cfg, "mm.cls_time_gap_enc"),
        "MM_LM_LOSS_WEIGHT": _cfg_get(cfg, "mm.lm_loss_weight"),
        "MM_CLS_LOSS_WEIGHT": _cfg_get(cfg, "mm.cls_loss_weight"),
        "MM_COMPUTE_CLS_LOSS_FN": _cfg_get(cfg, "mm.compute_cls_loss_fn"),
        "MM_CACHE_SIZE": _cfg_get(cfg, "mm.cache_size"),
        "MM_CACHE_MMAP": _cfg_get(cfg, "mm.cache_mmap"),
        "MM_QA_TRAIN": _cfg_get(cfg, "data.qa_train"),
        "MM_QA_VAL": _cfg_get(cfg, "data.qa_val"),
        "MM_QA_TEST": _cfg_get(cfg, "data.qa_test"),
        "MM_INSTRUCTION_PATTERN": _cfg_get(cfg, "data.instruction_pattern"),
        "MM_INSTRUCTION_PATH": _cfg_get(cfg, "data.instruction_path"),
        "MM_APPLY_PREPARE_FN": _cfg_get(cfg, "data.apply_prepare_fn"),
        "MM_EVAL_TWO_STAGE": _cfg_get(cfg, "callback.eval_two_stage"),
        "MM_TRAIN_IMG_TAB_AUG": _cfg_get(cfg, "train.img_tab_aug"),
        "MM_PMN_USE_TEXT_MEMORY": _cfg_get(cfg, "mm.pmn_use_text_memory"),
    }
    for k, v in mm_keys.items():
        if v is None:
            continue
        env[k] = str(v)

    if include_stage_keys:
        stage_keys = {
            "MM_STAGE1_STEPS": _cfg_get(cfg, "stage.steps_stage_1", None),
            "MM_STAGE1_TRAINABLE": _cfg_get(cfg, "stage.trainable_stage_1", None),
            "MM_STAGE2_STEPS": _cfg_get(cfg, "stage.steps_stage_2", None),
            "MM_STAGE2_TRAINABLE": _cfg_get(cfg, "stage.trainable_stage_2", None),
            "MM_TOTAL_STEPS": _cfg_get(cfg, "train.total_steps", None),
            "MM_STAGE1_EPOCHS": _cfg_get(cfg, "train.stage1_epochs", None),
            "MM_TOTAL_EPOCHS": _cfg_get(cfg, "train.total_epochs", None),
        }
        try:
            from omegaconf import ListConfig
        except Exception:
            ListConfig = ()
        for k, v in stage_keys.items():
            if v is None:
                continue
            if isinstance(v, ListConfig):
                v = list(v)
            if isinstance(v, (list, tuple)):
                v = ",".join(map(str, v))
            env[str(k)] = str(v)

    project_root = Path(hydra.utils.get_original_cwd())
    env.setdefault("MODELSCOPE_CACHE", str(project_root / "ckpts" / "llm"))
    if use_local_model:
        env.setdefault("MODELSCOPE_OFFLINE", "1")
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
    pythonpath = env.get("PYTHONPATH", "")
    if pythonpath:
        env["PYTHONPATH"] = f"{project_root}:{pythonpath}"
    else:
        env["PYTHONPATH"] = str(project_root)
    # Ensure eval JSONL points to a concrete file when provided.
    eval_jsonl = _cfg_get(cfg, "callback.val_jsonl", None)
    if eval_jsonl:
        env["MM_EVAL_VAL_JSONL"] = _resolve_path(str(eval_jsonl), project_root)
    return env


def _resolve_path(path_value: Optional[str], orig_cwd: Path) -> Optional[str]:
    """Resolve a path relative to the original working directory."""
    if not path_value:
        return path_value
    path = Path(str(path_value))
    if not path.is_absolute():
        return str((orig_cwd / path).resolve())
    return str(path)


def _assert_training_split_paths(cfg) -> None:
    qa_val = _cfg_get(cfg, "data.qa_val", None)
    eval_val = _cfg_get(cfg, "callback.val_jsonl", None)
    for key, value in (("data.qa_val", qa_val), ("callback.val_jsonl", eval_val)):
        if not value:
            continue
        name = Path(str(value)).name.lower()
        if name.startswith("test_"):
            raise ValueError(f"{key} must not point to a test JSONL during training: {value}")


def _resolve_output_root(cfg) -> Path:
    """Resolve experiment output root (output_dir[/wandb.group]/exp_name)."""
    output_dir = _cfg_get(cfg, "project.output_dir")
    if output_dir is None:
        raise ValueError("cfg.project.output_dir is required")
    exp_name = _cfg_get(cfg, "project.exp_name", "sft_mm")
    group = _cfg_get(cfg, "wandb.group", None)
    out = Path(str(output_dir))
    if group:
        out = out / str(group)
    return out / str(exp_name)


def _resolve_dataset_or_path(value: Optional[str], orig_cwd: Path) -> Optional[str]:
    """Resolve dataset path if it exists locally; otherwise return the value."""
    if not value:
        return value
    path = Path(str(value))
    if path.is_absolute() and path.exists():
        return str(path)
    if (orig_cwd / path).exists():
        return str((orig_cwd / path).resolve())
    return str(value)


def _parse_adapters(adapters: Optional[Any]) -> Optional[str]:
    """Parse adapters config into a single adapter path string."""
    if adapters is None:
        return None
    if isinstance(adapters, (list, tuple)):
        return str(adapters[0]) if adapters else None
    return str(adapters)


def _load_questions(test_jsonl: str) -> Tuple[List[str], List[str]]:
    """Load question strings and names from a JSONL file."""
    names: List[str] = []
    questions: List[str] = []
    with Path(test_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            name = data.get("name") or data.get("Name") or ""
            messages = data.get("messages") or []
            question = data.get("question") or ""
            if messages:
                for msg in reversed(messages):
                    if msg.get("role") == "user":
                        question = msg.get("content", "")
                        break
            names.append(name)
            questions.append(question)
    return names, questions


def _load_responses(result_path: str) -> List[str]:
    """Load model responses from a JSONL file."""
    responses: List[str] = []
    with Path(result_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            responses.append(data.get("response", ""))
    return responses


def collection_results(
    questions: List[str],
    responses: List[str],
    output_path: str,
    names: Optional[List[str]] = None,
    text_gts: Optional[List[str]] = None,
    label_gts: Optional[List[int]] = None,
) -> None:
    """Write collected QA results to a CSV file."""
    import pandas as pd

    if names is None:
        names = [""] * len(questions)
    if text_gts is None:
        text_gts = [""] * len(questions)
    if label_gts is None:
        label_gts = [""] * len(questions)

    count = min(len(names), len(questions), len(responses))
    df = pd.DataFrame(
        {
            "Name": names[:count],
            "Question": questions[:count],
            "Response": responses[:count],
            "text_gt": text_gts[:count],
            "label_gt": label_gts[:count],
        }
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[OK] wrote {output_path} ({len(df)} rows)")


def collection_resutls(questions: List[str], responses: List[str], output_path: str) -> None:
    """Compatibility alias for collection_results (kept for typo in callers)."""
    collection_results(questions, responses, output_path)


def _parse_bool(value: str) -> bool:
    """Parse common truthy/falsey strings into a boolean."""
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _extract_override(overrides: List[str], key: str) -> Optional[str]:
    """Extract a key=value override from a list of CLI overrides."""
    prefix = f"{key}="
    for item in overrides:
        if item.startswith(prefix):
            return item.split("=", 1)[1]
    return None


def _has_override(overrides: List[str], key: str) -> bool:
    """Check whether a key has been overridden in CLI overrides."""
    return _extract_override(overrides, key) is not None


def _find_latest_checkpoint(root: Path) -> Optional[Path]:
    """Find the most recently modified checkpoint directory under root."""
    if not root.exists():
        return None
    candidates = [
        p
        for p in root.rglob("checkpoint-*")
        if p.is_dir()
        and p.name not in {"checkpoint-last", "checkpoint-best_val_loss", "ckpt-best.val.auc"}
        and not p.name.startswith("checkpoint-best_")
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _find_latest_run_dir(root: Path) -> Optional[Path]:
    """Find the most recently modified run directory under root."""
    if not root.exists():
        return None
    candidates = [p for p in root.iterdir() if p.is_dir()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _run(cmd: List[str], cwd: Path) -> None:
    """Print and execute a subprocess command in the given working dir."""
    print("[CMD]", " ".join(shlex.quote(x) for x in cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _run_stage(cfg, orig_cwd: Path, use_local_model: bool = False) -> None:
    """Run a single SFT stage with the resolved config and environment."""
    _assert_training_split_paths(cfg)
    cmd = build_swift_sft_cmd(cfg)
    env = build_env(cfg, include_stage_keys=True, use_local_model=use_local_model, run_mode="train")

    from omegaconf import OmegaConf

    print("[Hydra] original cwd:", orig_cwd)
    print("[Config]\n", OmegaConf.to_yaml(cfg))
    print("[CMD]\n", " ".join(shlex.quote(x) for x in cmd))

    subprocess.run(cmd, cwd=str(orig_cwd), env=env, check=True)


def _finalize_checkpoint(output_root: Path) -> Optional[Path]:
    """Finalize run checkpoints to keep checkpoint-last and ckpt-best.val.auc."""
    latest_run = _find_latest_run_dir(output_root)
    if latest_run is None:
        return None

    ckpt_last = latest_run / "checkpoint-last"

    if not ckpt_last.exists():
        latest_ckpt = _find_latest_checkpoint(latest_run)
        if latest_ckpt is None:
            raise ValueError(f"No checkpoint-last and no checkpoint-<step> found in: {latest_run}")
        shutil.move(str(latest_ckpt), str(ckpt_last))

    keep_best = latest_run / "ckpt-best.val.auc"
    if not keep_best.exists():
        keep_best = None

    for p in latest_run.iterdir():
        if p == ckpt_last:
            continue
        if keep_best is not None and p == keep_best:
            continue
        if p.is_dir() and p.name.startswith("checkpoint-best_"):
            shutil.rmtree(p)
            continue
        if p.is_dir() and p.name.startswith("best_"):
            shutil.rmtree(p)
            continue
        if p.name == "checkpoint_last":
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            continue
        if re.fullmatch(r"checkpoint-\d+", p.name):
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            continue
        if p.name == "checkpoint-best_val_loss":
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()

    # Move wandb directory from output_root to latest_run if exists
    wandb_src = output_root / "wandb"
    if wandb_src.exists() and wandb_src.is_dir():
        wandb_dst = latest_run / "wandb"
        if wandb_dst.exists():
            shutil.rmtree(wandb_dst)
        shutil.move(str(wandb_src), str(wandb_dst))
        print(f"[finalize] Moved wandb directory to {wandb_dst}")

    return ckpt_last
