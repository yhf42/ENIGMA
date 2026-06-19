from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from swift.llm import TemplateMeta
from torch.utils.data import DataLoader
from tqdm import tqdm

from mlm.data.mm_dataset import MMQADataset
from mlm.template.mmgrats_pmn_template import (
    _filter_gt_response,
    _load_instruction_task,
    _parse_instruction_pattern,
)
from mlm.utils.utils import (
    _cfg_get,
    _parse_adapters,
    _resolve_model_checkpoint,
    _resolve_path,
    _resolve_paths,
    build_env,
)
from tools.metrics import classification_metrics, classification_metrics_4class, nlg_metrics, save_metrics


def _to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    return obj


def _extract_last_user_question(messages: List[Dict[str, str]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return str(msg.get("content", ""))
    return ""


def _strip_trailing_assistant(messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
    if not messages:
        return []
    cleaned = list(messages)
    while cleaned and cleaned[-1].get("role") == "assistant":
        cleaned.pop()
    return cleaned


def _build_stage2_messages(messages: List[Dict[str, str]], response: str) -> List[Dict[str, str]]:
    stage2_messages = _strip_trailing_assistant(messages)
    stage2_messages.append({"role": "assistant", "content": response})
    return stage2_messages


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _build_mmgrats_template(tokenizer, model_type: str = "mmgrats_qwen_pmn_cls"):
    if "pmn" in model_type:
        from mlm.template.mmgrats_pmn_template import MMGraTSPMNTemplate
        template_cls = MMGraTSPMNTemplate
        template_type = "mmgrats_pmn_cls"
    else:
        from mlm.template.mmgrats_pmn_template import MMGraTSPMNTemplate
        template_cls = MMGraTSPMNTemplate
        template_type = "mmgrats_pmn_cls"

    template_meta = TemplateMeta(
        template_type=template_type,
        prefix=[""],
        prompt=[""],
        chat_sep=None,
        suffix=[""],
        template_cls=template_cls,
    )
    return template_cls(
        processor=tokenizer,
        template_meta=template_meta,
    )


def _build_collate_fn(template: MMGraTSPMNTemplate):
    def _collate(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = template.data_collator(samples)
        batch["names"] = [str(s.get("name", "")) for s in samples]
        batch["raw_messages"] = [s["messages"] for s in samples]
        return batch

    return _collate


def _extract_last_labels(mm_inputs: Dict[str, Any], device: torch.device) -> torch.Tensor:
    labels = mm_inputs["label"]
    if not torch.is_tensor(labels):
        labels = torch.tensor(labels)
    labels = labels.to(device)
    if labels.dim() > 1:
        labels = labels[:, -1]
    return labels.long()


def _parse_instruction_pattern_tokens(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        raw_tokens = [str(v).strip() for v in value]
    else:
        text = str(value).strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        raw_tokens = [t.strip().strip("'\"") for t in text.split(",") if t.strip()]
    out: List[str] = []
    for token in raw_tokens:
        if not token:
            continue
        if token.lower() == "json_out":
            out.append("json_out")
        else:
            out.append(token.upper())
    return out


def _extract_last_assistant_text(messages: List[Dict[str, Any]]) -> str:
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            return str(msg.get("content", ""))
    return ""


def _load_nlg_references(
    test_jsonl: str,
    instruction_pattern: Any,
    instruction_path: Optional[str],
) -> List[str]:
    refs: List[str] = []
    pattern = _parse_instruction_pattern(instruction_pattern)
    instruction_task = _load_instruction_task(instruction_path)
    strict_json = ("json_out" in pattern)
    path = Path(str(test_jsonl))
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            messages = sample.get("messages")
            if not isinstance(messages, list):
                question = sample.get("question") or sample.get("Question") or ""
                answer = sample.get("answer") or sample.get("Answer") or ""
                messages = [{"role": "user", "content": question}]
                if answer:
                    messages.append({"role": "assistant", "content": answer})
            if pattern:
                messages = _filter_gt_response(
                    messages,
                    pattern,
                    instruction_task,
                    strict_json=strict_json,
                )
            refs.append(_extract_last_assistant_text(messages))
    return refs


def _label_to_onehot(label: int, num_classes: int = 3) -> List[float]:
    if label < 0 or label >= num_classes:
        raise ValueError(f"label index out of range: label={label}, num_classes={num_classes}")
    out = [0.0] * num_classes
    out[label] = 1.0
    return out


def _extract_sft_dx_pred_label(response: str) -> int:
    mapping = {"NC": 0, "MCI": 1, "AD": 2}
    try:
        match = re.search(
            r"""["']predicted_dx_visit_4["']\s*:\s*["']?\s*\b(NC|MCI|AD)\b\s*["']?""",
            str(response),
            flags=re.IGNORECASE,
        )
        if match is None:
            return 3
        dx_value = str(match.group(1)).strip().upper()
    except Exception:
        return 3
    return mapping.get(dx_value, 3)



def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _contains_text(value: Any, token: str) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return token in value
    if isinstance(value, (list, tuple, set)):
        return any(token in str(v) for v in value)
    return token in str(value)


def _prefer_outer_model(adapter_meta: Dict[str, Any]) -> bool:
    # LoRA trained on wrapper model uses names like language_model.* in target_modules.
    if _contains_text(adapter_meta.get("target_modules"), "language_model"):
        return True
    if _contains_text(adapter_meta.get("modules_to_save"), "language_model"):
        return True
    return False


def _normalize_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    if not state:
        return state
    keys = list(state.keys())
    if all(str(k).startswith("model.") for k in keys):
        return {str(k)[len("model."):]: v for k, v in state.items()}
    if all(str(k).startswith("base_model.model.") for k in keys):
        return {str(k)[len("base_model.model."):]: v for k, v in state.items()}
    return state


def _normalize_mm_adapter_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(state, dict) and "state_dict" in state:
        maybe_state = state["state_dict"]
        if isinstance(maybe_state, dict):
            state = maybe_state
    if not isinstance(state, dict):
        raise ValueError("mm_adapter.bin must be a state-dict style mapping.")
    if not state:
        raise ValueError("mm_adapter.bin is empty.")
    keys = list(state.keys())
    if all(str(k).startswith("mm_projector.") for k in keys):
        return {str(k)[len("mm_projector."):]: v for k, v in state.items()}
    return state


def _strip_mm_projector_keys(state: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(state, dict):
        return state
    out = {}
    for k, v in state.items():
        key = str(k)
        if key.startswith("mm_projector."):
            continue
        out[key] = v
    return out


def _normalize_classifier_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    if not state:
        return state
    keys = list(state.keys())
    if all(str(k).startswith("cls_head.") for k in keys):
        return {str(k)[len("cls_head."):]: v for k, v in state.items()}
    return state


def _normalize_mmcls_projector_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    if not state:
        return state
    keys = list(state.keys())
    if all(str(k).startswith("mmcls_projector.") for k in keys):
        return {str(k)[len("mmcls_projector."):]: v for k, v in state.items()}
    return state


def _normalize_time_gap_proj_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    if not state:
        return state
    keys = list(state.keys())
    if all(str(k).startswith("time_gap_proj.") for k in keys):
        return {str(k)[len("time_gap_proj."):]: v for k, v in state.items()}
    return state


def _normalize_pmn_projector_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    if not state:
        return state
    keys = list(state.keys())
    if all(str(k).startswith("pmn_projector.") for k in keys):
        return {str(k)[len("pmn_projector."):]: v for k, v in state.items()}
    return state


def _normalize_pmn_router_state_dict(state: Dict[str, Any]) -> Dict[str, Any]:
    if not state:
        return state
    keys = list(state.keys())
    if all(str(k).startswith("router.") for k in keys):
        return {str(k)[len("router."):]: v for k, v in state.items()}
    return state


def _get_dpm_router(mm_encoder):
    dpm = getattr(mm_encoder, "dpm", None)
    if dpm is not None and hasattr(dpm, "router"):
        return dpm.router
    pmn = getattr(mm_encoder, "pmn", None)
    if pmn is not None and hasattr(pmn, "router"):
        return pmn.router
    return None


def _unwrap_model(model):
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "base_model"):
        model = model.base_model
    if hasattr(model, "model"):
        model = model.model
    return model


def _load_mm_adapter_bin(mm_model, adapter_path: Path) -> bool:
    mm_adapter_state = adapter_path / "mm_adapter.bin"
    if not mm_adapter_state.exists():
        return False
    state = torch.load(str(mm_adapter_state), map_location="cpu")
    state = _normalize_mm_adapter_state_dict(state)
    base_model = _unwrap_model(mm_model)
    mm_projector = getattr(base_model, "mm_projector", None)
    if mm_projector is None:
        raise ValueError("mm_adapter.bin exists but model.mm_projector is missing.")
    missing, unexpected = mm_projector.load_state_dict(state, strict=True)
    print(
        f"[mlm.test] loaded mm_adapter.bin "
        f"(missing={len(missing)}, unexpected={len(unexpected)})"
    )
    return True


def _load_adapters(mm_model, adapters: Optional[str], expect_cls: bool = False):
    if not adapters:
        return mm_model
    adapter_path = Path(str(adapters))
    if not adapter_path.exists():
        raise ValueError(f"infer.adapters does not exist: {adapter_path}")

    adapter_cfg = adapter_path / "adapter_config.json"
    if adapter_cfg.exists():
        from peft import PeftModel

        adapter_meta = _read_json(adapter_cfg)
        prefer_outer = _prefer_outer_model(adapter_meta)

        language_model = getattr(mm_model, "language_model", None)
        if prefer_outer:
            load_targets = [("mm_model", mm_model), ("language_model", language_model)]
        else:
            load_targets = [("language_model", language_model), ("mm_model", mm_model)]

        loaded = False
        errors: List[str] = []
        for target_name, target_model in load_targets:
            if target_model is None:
                continue
            try:
                peft_model = PeftModel.from_pretrained(
                    target_model,
                    str(adapter_path),
                    is_trainable=False,
                )
                if target_name == "mm_model":
                    mm_model = peft_model
                else:
                    mm_model.language_model = peft_model
                print(f"[mlm.test] loaded LoRA adapter from {adapter_path} on {target_name}")
                loaded = True
                break
            except Exception as e:
                errors.append(f"{target_name}: {e}")

        if not loaded:
            detail = "; ".join(errors) if errors else "unknown error"
            raise ValueError(f"Failed to load LoRA adapter at {adapter_path}. Tried targets: {detail}")

    mm_adapter_loaded = _load_mm_adapter_bin(mm_model, adapter_path)

    non_lora_state = adapter_path / "non_lora_trainables.bin"
    non_lora_loaded = False
    if non_lora_state.exists():
        state = torch.load(str(non_lora_state), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict):
            state = _normalize_state_dict(state)
            if mm_adapter_loaded:
                # Prefer dedicated mm_adapter.bin for projector, keep non_lora for other legacy modules.
                state = _strip_mm_projector_keys(state)
            if state:
                load_target = mm_model
                if hasattr(mm_model, "base_model") and hasattr(mm_model.base_model, "model"):
                    load_target = mm_model.base_model.model
                missing, unexpected = load_target.load_state_dict(state, strict=False)
                non_lora_loaded = True
                print(
                    f"[mlm.test] loaded non_lora_trainables.bin "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})"
                )

    base_model = _unwrap_model(mm_model)
    cls_head = getattr(base_model, "cls_head", None)
    classifier_state = adapter_path / "llm_classifier.bin"
    mmcls_projector_state = adapter_path / "llm_mmcls_projector.bin"
    time_gap_proj_state = adapter_path / "time_gap_proj.bin"
    time_gap_proj = getattr(base_model, "time_gap_proj", None)
    if expect_cls and cls_head is None:
        raise ValueError(
            "cls task requires model.cls_head, but current model has no cls_head. "
            "Please check mm.task_type=cls."
        )
    if expect_cls and not classifier_state.exists():
        raise ValueError(
            f"Missing required llm_classifier.bin under {adapter_path} for cls task; "
            "cannot restore cls_head."
        )
    if expect_cls and not mmcls_projector_state.exists():
        raise ValueError(
            f"Missing required llm_mmcls_projector.bin under {adapter_path} for cls task; "
            "cannot restore mmcls_projector."
        )
    if expect_cls and time_gap_proj is not None and not time_gap_proj_state.exists():
        raise ValueError(
            f"Missing required time_gap_proj.bin under {adapter_path} for cls task with cls_time_gap_enc=true; "
            "cannot restore time_gap_proj."
        )
    if classifier_state.exists():
        state = torch.load(str(classifier_state), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError(f"Invalid llm_classifier.bin format at {classifier_state}")
        if len(state) == 0:
            raise ValueError(f"llm_classifier.bin is empty at {classifier_state}")
        state = _normalize_classifier_state_dict(state)
        base_model = _unwrap_model(mm_model)
        cls_head = getattr(base_model, "cls_head", None)
        if cls_head is None:
            raise ValueError("llm_classifier.bin exists but model.cls_head is missing.")
        missing, unexpected = cls_head.load_state_dict(state, strict=True)
        print(
            f"[mlm.test] loaded llm_classifier.bin "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    if mmcls_projector_state.exists():
        state = torch.load(str(mmcls_projector_state), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError(f"Invalid llm_mmcls_projector.bin format at {mmcls_projector_state}")
        if len(state) == 0:
            raise ValueError(f"llm_mmcls_projector.bin is empty at {mmcls_projector_state}")
        state = _normalize_mmcls_projector_state_dict(state)
        base_model = _unwrap_model(mm_model)
        mmcls_projector = getattr(base_model, "mmcls_projector", None)
        if mmcls_projector is None:
            raise ValueError("llm_mmcls_projector.bin exists but model.mmcls_projector is missing.")
        missing, unexpected = mmcls_projector.load_state_dict(state, strict=True)
        print(
            f"[mlm.test] loaded llm_mmcls_projector.bin "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    if time_gap_proj_state.exists():
        state = torch.load(str(time_gap_proj_state), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError(f"Invalid time_gap_proj.bin format at {time_gap_proj_state}")
        if len(state) == 0:
            raise ValueError(f"time_gap_proj.bin is empty at {time_gap_proj_state}")
        state = _normalize_time_gap_proj_state_dict(state)
        base_model = _unwrap_model(mm_model)
        time_gap_proj = getattr(base_model, "time_gap_proj", None)
        if time_gap_proj is None:
            raise ValueError("time_gap_proj.bin exists but model.time_gap_proj is missing.")
        missing, unexpected = time_gap_proj.load_state_dict(state, strict=True)
        print(
            f"[mlm.test] loaded time_gap_proj.bin "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    pmn_projector_state = adapter_path / "pmn_projector.bin"
    if pmn_projector_state.exists():
        state = torch.load(str(pmn_projector_state), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = _normalize_pmn_projector_state_dict(state)
        base_model = _unwrap_model(mm_model)
        pmn_projector = getattr(base_model, "pmn_projector", None)
        if pmn_projector is None:
            raise ValueError("pmn_projector.bin exists but model.pmn_projector is missing.")
        missing, unexpected = pmn_projector.load_state_dict(state, strict=True)
        print(
            f"[mlm.test] loaded pmn_projector.bin "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    pmn_router_state = adapter_path / "pmn_router.bin"
    if pmn_router_state.exists():
        state = torch.load(str(pmn_router_state), map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = _normalize_pmn_router_state_dict(state)
        base_model = _unwrap_model(mm_model)
        mm_encoder = getattr(base_model, "mm_encoder", None)
        pmn_router = _get_dpm_router(mm_encoder) if mm_encoder is not None else None
        if pmn_router is None:
            raise ValueError("pmn_router.bin exists but model.mm_encoder dpm/pmn router is missing.")
        missing, unexpected = pmn_router.load_state_dict(state, strict=True)
        print(
            f"[mlm.test] loaded pmn_router.bin "
            f"(missing={len(missing)}, unexpected={len(unexpected)})"
        )
    if not mm_adapter_loaded and not non_lora_loaded:
        print(
            f"[mlm.test] warning: no mm_adapter.bin and non_lora_trainables.bin under {adapter_path}; "
            "mm_projector cannot be restored from this checkpoint."
        )
    return mm_model


def _resolve_result_path(cfg, adapters: Optional[str], orig_cwd: Path) -> str:
    result_path = _cfg_get(cfg, "infer.result_path", None)
    if result_path is None:
        if adapters:
            result_path = str(Path(adapters).parent / "infer_result.jsonl")
        else:
            output_dir = _cfg_get(cfg, "project.output_dir", "outputs")
            result_path = str(Path(str(output_dir)) / "infer_result.jsonl")
    return _resolve_path(str(result_path), orig_cwd)


def _resolve_metrics_path(cfg, adapters: Optional[str], orig_cwd: Path) -> str:
    metrics_path = _cfg_get(cfg, "test.metrics_output_path", None)
    if metrics_path is None:
        if adapters:
            metrics_path = str(Path(adapters).parent / "test_metrics.csv")
        else:
            output_dir = _cfg_get(cfg, "project.output_dir", "outputs")
            metrics_path = str(Path(str(output_dir)) / "test_metrics.csv")
    return _resolve_path(str(metrics_path), orig_cwd)


def _build_generate_kwargs(cfg) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "max_new_tokens": int(_cfg_get(cfg, "infer.max_new_tokens", 512) or 512),
    }
    temperature = _cfg_get(cfg, "infer.temperature", None)
    top_p = _cfg_get(cfg, "infer.top_p", None)
    top_k = _cfg_get(cfg, "infer.top_k", None)
    repetition_penalty = _cfg_get(cfg, "infer.repetition_penalty", None)

    do_sample = False
    if temperature is not None:
        temperature = float(temperature)
        if temperature > 0:
            kwargs["temperature"] = temperature
            do_sample = True
    if top_p is not None:
        top_p = float(top_p)
        if top_p > 0:
            kwargs["top_p"] = top_p
            do_sample = True
    if top_k is not None:
        top_k = int(top_k)
        if top_k > 0:
            kwargs["top_k"] = top_k
            do_sample = True
    if repetition_penalty is not None:
        kwargs["repetition_penalty"] = float(repetition_penalty)
    if do_sample:
        kwargs["do_sample"] = True
    return kwargs


def _decode_generate_output(
    template: MMGraTSPMNTemplate,
    output,
    prompt_lens: List[int],
    *,
    strip_prompt: bool = False,
) -> List[str]:
    sequences = output
    if isinstance(output, dict):
        sequences = output.get("sequences")
    elif hasattr(output, "sequences"):
        sequences = output.sequences
    if sequences is None:
        raise ValueError("generate output does not contain sequences")
    if not torch.is_tensor(sequences):
        sequences = torch.tensor(sequences)
    if sequences.dim() == 1:
        sequences = sequences.unsqueeze(0)
    if sequences.shape[0] != len(prompt_lens):
        raise ValueError(
            f"generate output batch size mismatch: sequences={sequences.shape[0]} prompt_lens={len(prompt_lens)}"
        )

    responses: List[str] = []
    for i in range(sequences.shape[0]):
        seq = sequences[i]
        seq_len = int(seq.shape[0])
        start = int(prompt_lens[i]) if strip_prompt else 0
        if start < 0:
            start = 0
        if start >= seq_len:
            start = 0
        gen_ids = seq[start:].detach().cpu().tolist()
        with template.generate_context():
            text = template.decode(gen_ids, skip_special_tokens=True).strip()
        responses.append(text)
    return responses


def _decode_generated_sequences(
    template: MMGraTSPMNTemplate,
    sequences: torch.Tensor,
    sequence_mask: Optional[torch.Tensor] = None,
) -> List[str]:
    if not torch.is_tensor(sequences):
        sequences = torch.tensor(sequences)
    if sequences.dim() == 1:
        sequences = sequences.unsqueeze(0)
    if sequences.dim() != 2:
        raise ValueError(f"Expected sequences shape (B,L), got {tuple(sequences.shape)}")

    responses: List[str] = []
    for i in range(sequences.shape[0]):
        seq = sequences[i]
        if sequence_mask is not None:
            if sequence_mask.dim() != 2 or sequence_mask.shape[0] != sequences.shape[0]:
                raise ValueError(
                    f"generated sequence mask shape mismatch: sequences={tuple(sequences.shape)} "
                    f"mask={tuple(sequence_mask.shape)}"
                )
            length = int(sequence_mask[i].long().sum().item())
            length = max(length, 1)
            seq = seq[:length]
        with template.generate_context():
            text = template.decode(seq.detach().cpu().tolist(), skip_special_tokens=True).strip()
        responses.append(text)
    return responses


def _save_infer_rows(path: str, rows: List[Dict[str, Any]]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _log_metrics_to_wandb(metrics: Dict[str, Any]) -> None:
    try:
        import wandb
    except Exception:
        return
    if wandb.run is None:
        return
    payload: Dict[str, float] = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float, np.integer, np.floating)):
            val = float(v)
            if not np.isnan(val):
                payload[f"test/{k}"] = val
    if payload:
        wandb.log(payload)


@hydra.main(config_path="../configs", config_name="mlm_qwen3_cls", version_base=None)
def main(cfg: DictConfig):
    orig_cwd = Path(hydra.utils.get_original_cwd())
    cfg = _resolve_paths(cfg, orig_cwd)

    test_jsonl = _cfg_get(cfg, "data.test_jsonl", None) or _cfg_get(cfg, "data.qa_test", None)
    if not test_jsonl:
        raise ValueError("data.test_jsonl (or data.qa_test) is required")
    test_jsonl = _resolve_path(str(test_jsonl), orig_cwd)
    if not Path(test_jsonl).exists():
        raise ValueError(f"data.test_jsonl does not exist: {test_jsonl}")
    cfg.data.test_jsonl = str(test_jsonl)
    cfg.data.qa_test = str(test_jsonl)
    limit_test_batches = float(_cfg_get(cfg, "test.limit_test_batches", 1.0) or 1.0)
    if not (0.0 < limit_test_batches <= 1.0):
        raise ValueError(f"test.limit_test_batches must be in (0,1], got {limit_test_batches}")
    dataset_split_raw = str(_cfg_get(cfg, "test.dataset_split", "test") or "test").strip().lower()
    split_alias = {"val": "validation", "valid": "validation"}
    dataset_split = split_alias.get(dataset_split_raw, dataset_split_raw)
    if dataset_split not in {"train", "validation", "test"}:
        raise ValueError(f"test.dataset_split must be one of train/validation/test, got {dataset_split!r}")

    use_local_model = _resolve_model_checkpoint(cfg, orig_cwd)
    env = build_env(cfg, use_local_model=use_local_model, run_mode="test")
    os.environ.update({k: str(v) for k, v in env.items()})

    adapters = _parse_adapters(_cfg_get(cfg, "infer.adapters", None))
    result_path = _resolve_result_path(cfg, adapters, orig_cwd)
    metrics_path = _resolve_metrics_path(cfg, adapters, orig_cwd)

    print("[Hydra] original cwd:", orig_cwd)
    print("[Config]\n", OmegaConf.to_yaml(cfg))

    model_type = str(_cfg_get(cfg, "model.model_type", "mmgrats_qwen_pmn_cls"))
    if "pmn" in model_type:
        from mlm.modeling.mmgrats_pmn_model import build_mmgrats_model_tokenizer
    else:
        from mlm.modeling.mmgrats_pmn_model import build_mmgrats_model_tokenizer
    mm_model, tokenizer = build_mmgrats_model_tokenizer(str(_cfg_get(cfg, "model.name_or_path")))
    base_model = _unwrap_model(mm_model)
    task_type = str(getattr(base_model, "task_type", "")).strip().lower()
    if task_type not in {"cls", "sft"}:
        raise ValueError(f"mlm.test only supports task_type in ['cls', 'sft'], got {task_type!r}")
    if task_type == "sft":
        sft_instruction_tokens = _parse_instruction_pattern_tokens(_cfg_get(cfg, "data.instruction_pattern", None))
        if "json_out" not in sft_instruction_tokens:
            raise ValueError(
                "task_type=sft requires data.instruction_pattern to contain 'json_out', "
                f"got: {sft_instruction_tokens}"
            )
    mm_model = _load_adapters(mm_model, adapters, expect_cls=(task_type == "cls"))
    template = _build_mmgrats_template(tokenizer, model_type=model_type)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mm_model = mm_model.to(device)
    mm_model.eval()

    dataset = MMQADataset(
        qa_jsonl=str(test_jsonl),
        data_image_path=str(_cfg_get(cfg, "data.data_image_path")),
        data_tabular_path=str(_cfg_get(cfg, "data.data_tabular_path")),
        split=dataset_split,
        use_variables_name=_cfg_get(cfg, "mm.use_variables_name"),
        drop_assistant=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(_cfg_get(cfg, "infer.max_batch_size", 4) or 4),
        shuffle=False,
        num_workers=8,
        collate_fn=_build_collate_fn(template),
    )

    infer_rows: List[Dict[str, Any]] = []
    y_true_parts: List[torch.Tensor] = []
    y_prob_parts: List[torch.Tensor] = []
    sft_cls_y_true: List[int] = []
    sft_cls_y_prob: List[List[float]] = []
    nlg_predictions: List[str] = []
    nlg_references: List[str] = []
    generate_kwargs = _build_generate_kwargs(cfg)
    reference_texts = _load_nlg_references(
        str(test_jsonl),
        instruction_pattern=_cfg_get(cfg, "data.instruction_pattern", None),
        instruction_path=_cfg_get(cfg, "data.instruction_path", None),
    )
    sample_offset = 0
    two_stage_cls = bool(task_type == "cls" and _as_bool(_cfg_get(cfg, "infer.two_stage_cls", True), default=True))
    if task_type == "cls":
        print(f"[mlm.test] cls two-stage inference: {two_stage_cls}")
    else:
        print("[mlm.test] sft inference mode (json_out required)")
    total_test_batches = len(dataloader) if hasattr(dataloader, "__len__") else None
    max_test_batches = None
    if total_test_batches is not None:
        max_test_batches = max(
            1,
            min(
                int(total_test_batches),
                int(np.ceil(float(total_test_batches) * float(limit_test_batches))),
            ),
        )
    used_test_batches = 0
    if total_test_batches is not None:
        print(
            "[mlm.test] evaluating "
            f"{max_test_batches}/{int(total_test_batches)} batches "
            f"(ratio={limit_test_batches:.4f}, split={dataset_split})"
        )
    else:
        print(
            "[mlm.test] evaluating dataloader with unknown total batches "
            f"(ratio={limit_test_batches:.4f}, split={dataset_split})"
        )

    with torch.no_grad():
        for batch_idx, batch in enumerate(
            tqdm(dataloader, total=max_test_batches if max_test_batches is not None else None)
        ):
            if max_test_batches is not None and batch_idx >= max_test_batches:
                break
            used_test_batches += 1
            names = batch.pop("names")
            raw_messages = batch.pop("raw_messages")
            batch = _to_device(batch, device)
            model_for_two_stage = _unwrap_model(mm_model)
            if task_type == "cls" and two_stage_cls:
                if not hasattr(model_for_two_stage, "two_stage_cls_forward"):
                    raise ValueError(
                        "two-stage cls inference requires model.two_stage_cls_forward, "
                        f"but got model type: {type(model_for_two_stage)}"
                    )
                outputs = model_for_two_stage.two_stage_cls_forward(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    mm_inputs=batch["mm_inputs"],
                    **generate_kwargs,
                )
                generated_sequences = outputs.get("generated_sequences")
                if generated_sequences is None:
                    raise ValueError("two_stage_cls_forward output missing generated_sequences")
                generated_mask = outputs.get("generated_attention_mask")
                responses = _decode_generated_sequences(
                    template,
                    generated_sequences,
                    sequence_mask=generated_mask,
                )
            else:
                generated = mm_model.generate(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    mm_inputs=batch["mm_inputs"],
                    **generate_kwargs,
                )
                prompt_lens = batch["attention_mask"].long().sum(dim=1).tolist()
                # MMgratsModel.generate feeds `inputs_embeds` into the base LLM, so returned
                # `sequences` already represent generated ids (without prompt token ids).
                # Stripping by prompt length here would truncate the response prefix.
                responses = _decode_generate_output(
                    template,
                    generated,
                    prompt_lens,
                    strip_prompt=False,
                )

            if len(responses) != len(names):
                raise ValueError(
                    f"generated responses count mismatch: responses={len(responses)} names={len(names)}"
                )
            if sample_offset + len(responses) > len(reference_texts):
                raise ValueError(
                    "reference count mismatch for NLG metrics: "
                    f"offset={sample_offset}, batch={len(responses)}, refs={len(reference_texts)}"
                )

            if task_type == "cls":
                if not two_stage_cls:
                    outputs = mm_model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        mm_inputs=batch["mm_inputs"],
                    )

                cls_probs = outputs.get("cls_probs")
                if cls_probs is None:
                    cls_logits = outputs.get("cls_logits")
                    if cls_logits is None:
                        cls_logits = outputs.get("logits")
                    if cls_logits is None:
                        raise ValueError("Model forward did not return cls_probs/cls_logits")
                    cls_probs = torch.softmax(cls_logits, dim=-1)
                cls_labels = _extract_last_labels(batch["mm_inputs"], device)

                y_true_parts.append(cls_labels.detach().long().cpu())
                y_prob_parts.append(cls_probs.detach().float().cpu())

                for i, response in enumerate(responses):
                    question = _extract_last_user_question(raw_messages[i]) if i < len(raw_messages) else ""
                    cls_prob_i: Optional[List[float]] = None
                    cls_pred_i: Optional[int] = None
                    if i < cls_probs.shape[0]:
                        prob_tensor = cls_probs[i].detach().float().cpu()
                        cls_prob_i = prob_tensor.tolist()
                        cls_pred_i = int(torch.argmax(prob_tensor).item())
                    infer_rows.append(
                        {
                            "name": names[i],
                            "question": question,
                            "response": response,
                            "cls_pred": cls_pred_i,
                            "cls_prob": cls_prob_i,
                            "two_stage_cls": two_stage_cls,
                        }
                    )
                    nlg_predictions.append(response)
                    nlg_references.append(reference_texts[sample_offset + i])
            else:
                batch_cls_labels = _extract_last_labels(batch["mm_inputs"], device)
                for i, response in enumerate(responses):
                    question = _extract_last_user_question(raw_messages[i]) if i < len(raw_messages) else ""
                    pred_label = _extract_sft_dx_pred_label(response)
                    if i >= int(batch_cls_labels.shape[0]):
                        raise ValueError("Missing ground-truth cls labels for sft DX metrics computation.")
                    cls_pred_i = int(pred_label)
                    cls_prob_i = _label_to_onehot(pred_label, num_classes=4)
                    gt_label = int(batch_cls_labels[i].detach().long().cpu().item())
                    sft_cls_y_true.append(gt_label)
                    sft_cls_y_prob.append(cls_prob_i)
                    infer_rows.append(
                        {
                            "name": names[i],
                            "question": question,
                            "response": response,
                            "cls_pred": cls_pred_i,
                            "cls_prob": cls_prob_i,
                        }
                    )
                    nlg_predictions.append(response)
                    nlg_references.append(reference_texts[sample_offset + i])

            sample_offset += len(responses)

    if not infer_rows:
        raise ValueError("No samples evaluated on test split")

    _save_infer_rows(result_path, infer_rows)

    if task_type == "cls":
        if not y_true_parts:
            raise ValueError("No cls samples evaluated on test split")
        y_true = torch.cat(y_true_parts, dim=0).numpy()
        y_prob = torch.cat(y_prob_parts, dim=0).numpy()
        metrics = classification_metrics(y_true, y_prob)
        metrics["num_samples"] = int(y_true.shape[0])
    else:
        if not sft_cls_y_true:
            raise ValueError("No cls samples parsed from sft outputs (json_out required).")
        y_true = np.asarray(sft_cls_y_true, dtype=np.int64)
        y_prob = np.asarray(sft_cls_y_prob, dtype=np.float32)
        cls_metrics = classification_metrics_4class(y_true, y_prob, nan_class_id=3)
        metrics = {
            "task_type": "sft",
            "num_samples": int(len(infer_rows)),
        }
        metrics.update(cls_metrics)
        metrics["num_cls_samples"] = int(y_true.shape[0])

    if not nlg_predictions:
        raise ValueError("No predictions collected for NLG metrics.")
    if len(nlg_predictions) != len(nlg_references):
        raise ValueError(
            f"NLG predictions/references size mismatch: preds={len(nlg_predictions)} refs={len(nlg_references)}"
        )
    nlg = nlg_metrics(nlg_predictions, nlg_references)
    metrics.update(nlg)
    metrics["num_nlg_samples"] = int(len(nlg_predictions))
    metrics["num_test_batches_used"] = int(used_test_batches)
    if total_test_batches is not None:
        metrics["num_test_batches_total"] = int(total_test_batches)

    metrics_path_obj = Path(metrics_path)
    metrics_path_obj.parent.mkdir(parents=True, exist_ok=True)
    save_metrics(str(metrics_path_obj), metrics)
    print(f"[OK] wrote {result_path}")
    print(f"[OK] wrote {metrics_path}")
    if task_type == "cls":
        print(
            "[Test] cls metrics: "
            f"accuracy={metrics.get('accuracy', float('nan')):.4f}, "
            f"f1_macro={metrics.get('f1_macro', float('nan')):.4f}"
        )
    else:
        print(
            "[Test] sft metrics: "
            f"roc_auc_ovr_macro={metrics.get('roc_auc_ovr_macro', float('nan')):.4f}, "
            f"f1_macro={metrics.get('f1_macro', float('nan')):.4f}, "
            f"num_samples={metrics.get('num_samples', 0)}"
        )
    _log_metrics_to_wandb(metrics)


if __name__ == "__main__":
    main()
