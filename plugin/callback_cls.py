from __future__ import annotations

from contextlib import contextmanager
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from transformers import TrainerCallback
from transformers.trainer import PREFIX_CHECKPOINT_DIR

from swift.plugin.callback import extra_callbacks as swift_extra_callbacks
from swift.llm import to_device

from tools.metrics import classification_metrics

BEST_VAL_AUC_NAME = "ckpt-best.val.auc"
BEST_VAL_AUC_METRIC = "val_auc"


def _is_world_process_zero(trainer, state=None) -> bool:
    if trainer is not None and hasattr(trainer, "is_world_process_zero"):
        return bool(trainer.is_world_process_zero())
    if state is not None and hasattr(state, "is_world_process_zero"):
        return bool(getattr(state, "is_world_process_zero"))
    return True


def _get_model_device(model) -> torch.device:
    device = getattr(model, "device", None)
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device("cpu")


def _output_get(outputs: Any, key: str):
    if outputs is None:
        return None
    if isinstance(outputs, dict):
        return outputs.get(key)
    if hasattr(outputs, key):
        return getattr(outputs, key)
    if isinstance(outputs, (tuple, list)):
        if key in {"cls_logits", "logits"}:
            if len(outputs) > 1 and torch.is_tensor(outputs[1]):
                return outputs[1]
            if len(outputs) > 0 and torch.is_tensor(outputs[0]):
                return outputs[0]
        if key in {"loss", "lm_loss", "total_loss"} and len(outputs) > 0 and torch.is_tensor(outputs[0]):
            return outputs[0]
    return None


def _extract_labels_from_mm_inputs(mm_inputs: Any) -> Optional[torch.Tensor]:
    if not isinstance(mm_inputs, dict):
        return None
    labels = mm_inputs.get("label")
    if labels is None:
        return None
    if not torch.is_tensor(labels):
        try:
            labels = torch.as_tensor(labels)
        except Exception:
            return None
    if labels.dim() == 0:
        labels = labels.unsqueeze(0)
    if labels.dim() > 1:
        labels = labels[:, -1]
    return labels.long()


def _tensor_to_float(value: Optional[torch.Tensor]) -> Optional[float]:
    if value is None:
        return None
    if torch.is_tensor(value):
        return float(value.detach().float().cpu().item())
    try:
        return float(value)
    except Exception:
        return None


def _is_finite_number(value: Optional[float]) -> bool:
    if value is None:
        return False
    return not np.isnan(float(value))


def _append_if_finite(target: List[float], value: Optional[float]) -> None:
    if _is_finite_number(value):
        target.append(float(value))


def _to_label_tensor(value: Any) -> Optional[torch.Tensor]:
    if value is None:
        return None
    if not torch.is_tensor(value):
        try:
            value = torch.as_tensor(value)
        except Exception:
            return None
    if value.dim() == 0:
        value = value.unsqueeze(0)
    return value.long()


def _extract_last_assistant_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            return str(msg.get("content", ""))
    return ""


def _parse_jsonl_line(line: str) -> Optional[Dict[str, Any]]:
    text = str(line).strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass

    # Fallback for malformed prefixed lines like "prefix:{...}".
    brace_idx = text.find("{")
    if brace_idx < 0:
        return None
    try:
        obj = json.loads(text[brace_idx:])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _load_gt_response_text_by_name(jsonl_path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with Path(str(jsonl_path)).open("r", encoding="utf-8") as f:
        for line in f:
            sample = _parse_jsonl_line(line)
            if sample is None:
                continue
            name = str(sample.get("name", "")).strip()
            if not name:
                continue
            gt_text = _extract_last_assistant_text(sample.get("messages"))
            if gt_text:
                out[name] = gt_text
    return out


def _encode_text_to_token_ids(tokenizer, text: str) -> List[int]:
    if tokenizer is None or text is None:
        return []
    encoded = tokenizer(str(text), add_special_tokens=False)
    if isinstance(encoded, dict):
        ids = encoded.get("input_ids")
    else:
        ids = getattr(encoded, "input_ids", encoded)
    if ids is None:
        return []
    if torch.is_tensor(ids):
        ids = ids.detach().cpu().tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    if not isinstance(ids, list):
        return []
    return [int(x) for x in ids]


def _strip_special_token_ids(token_ids: List[int], special_token_ids: Optional[Set[int]]) -> List[int]:
    if not special_token_ids:
        return [int(t) for t in token_ids]
    return [int(t) for t in token_ids if int(t) not in special_token_ids]


def _compute_token_match_stats(pred_ids: List[int], gt_ids: List[int]) -> Tuple[int, int, int]:
    if not gt_ids:
        return 0, 0, 0
    n = min(len(pred_ids), len(gt_ids))
    hit = sum(int(pred_ids[i] == gt_ids[i]) for i in range(n))
    exact = int(pred_ids == gt_ids)
    return hit, len(gt_ids), exact


def _restore_model_mode(model, was_training: bool) -> None:
    if was_training:
        model.train()


@contextmanager
def _temporary_run_mode(mode: str):
    old = os.environ.get("MM_RUN_MODE")
    os.environ["MM_RUN_MODE"] = str(mode)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("MM_RUN_MODE", None)
        else:
            os.environ["MM_RUN_MODE"] = old


def _collect_cls_from_eval(
    model,
    eval_dataloader,
) -> Dict[str, Any]:
    y_true: List[torch.Tensor] = []
    y_prob: List[torch.Tensor] = []
    lm_losses: List[float] = []
    cls_losses: List[float] = []
    total_losses: List[float] = []

    device = _get_model_device(model)
    was_training = bool(getattr(model, "training", False))
    model.eval()
    total_batches = len(eval_dataloader) if hasattr(eval_dataloader, "__len__") else None
    used_batches = 0
    try:
        with _temporary_run_mode("validation"), torch.no_grad():
            for batch in eval_dataloader:
                used_batches += 1
                batch = to_device(batch, device)
                outputs = model(**batch)

                cls_probs = _output_get(outputs, "cls_probs")
                cls_logits = _output_get(outputs, "cls_logits")
                if cls_logits is None:
                    cls_logits = _output_get(outputs, "logits")
                cls_labels = _to_label_tensor(_output_get(outputs, "cls_labels"))
                lm_loss = _tensor_to_float(_output_get(outputs, "lm_loss"))
                cls_loss = _tensor_to_float(_output_get(outputs, "cls_loss"))
                total_loss = _tensor_to_float(_output_get(outputs, "total_loss"))
                if total_loss is None:
                    total_loss = _tensor_to_float(_output_get(outputs, "loss"))

                if cls_probs is None and cls_logits is not None:
                    cls_probs = torch.softmax(cls_logits, dim=-1)
                if cls_probs is None:
                    continue

                if cls_labels is None:
                    cls_labels = _extract_labels_from_mm_inputs(batch.get("mm_inputs"))
                if cls_labels is None:
                    continue

                y_prob.append(cls_probs.detach().float().cpu())
                y_true.append(cls_labels.detach().long().cpu())
                _append_if_finite(lm_losses, lm_loss)
                _append_if_finite(cls_losses, cls_loss)
                _append_if_finite(total_losses, total_loss)
    finally:
        _restore_model_mode(model, was_training)

    return {
        "y_true": y_true,
        "y_prob": y_prob,
        "lm_losses": lm_losses,
        "cls_losses": cls_losses,
        "total_losses": total_losses,
        "llm_token_hit": 0,
        "llm_token_total": 0,
        "llm_exact_hit": 0,
        "llm_eval_samples": 0,
        "eval_batches_used": int(used_batches),
        "eval_batches_total": int(total_batches) if total_batches is not None else None,
    }


def _collect_teacher_forced_diag(
    model,
    eval_dataset,
    template,
    batch_size: int,
    max_batches: int = 2,
) -> Dict[str, Any]:
    if eval_dataset is None:
        return {
            "token_acc": np.nan,
            "token_correct": 0,
            "token_total": 0,
            "diag_eval_samples": 0,
            "diag_batches_used": 0,
            "diag_batches_limit": int(max_batches),
            "diag_lm_logits_missing_batches": 0,
        }
    if template is None:
        return {
            "token_acc": np.nan,
            "token_correct": 0,
            "token_total": 0,
            "diag_eval_samples": 0,
            "diag_batches_used": 0,
            "diag_batches_limit": int(max_batches),
            "diag_lm_logits_missing_batches": 0,
        }
    if not hasattr(eval_dataset, "__len__") or not hasattr(eval_dataset, "__getitem__"):
        return {
            "token_acc": np.nan,
            "token_correct": 0,
            "token_total": 0,
            "diag_eval_samples": 0,
            "diag_batches_used": 0,
            "diag_batches_limit": int(max_batches),
            "diag_lm_logits_missing_batches": 0,
        }

    total = len(eval_dataset)
    if total <= 0:
        return {
            "token_acc": np.nan,
            "token_correct": 0,
            "token_total": 0,
            "diag_eval_samples": 0,
            "diag_batches_used": 0,
            "diag_batches_limit": int(max_batches),
            "diag_lm_logits_missing_batches": 0,
        }

    if not isinstance(batch_size, int) or batch_size <= 0:
        batch_size = 1
    if not isinstance(max_batches, int) or max_batches <= 0:
        max_batches = 2

    device = _get_model_device(model)
    was_training = bool(getattr(model, "training", False))
    model.eval()

    token_correct = 0
    token_total = 0
    diag_eval_samples = 0
    diag_batches_used = 0
    diag_lm_logits_missing_batches = 0

    try:
        with _temporary_run_mode("validation"), torch.no_grad():
            for start in range(0, total, batch_size):
                if diag_batches_used >= max_batches:
                    break
                end = min(start + batch_size, total)
                samples = [eval_dataset[i] for i in range(start, end)]
                stage_features: List[Dict[str, Any]] = []
                for sample in samples:
                    if not isinstance(sample, dict):
                        continue
                    messages = ClassificationEvalCallback._extract_messages_from_sample(sample)
                    if not isinstance(messages, list) or not messages:
                        continue
                    feature = {"messages": messages}
                    mm_item = sample.get("mm_item")
                    if mm_item is not None:
                        feature["mm_item"] = mm_item
                    stage_features.append(feature)

                if not stage_features:
                    continue
                diag_batches_used += 1

                batch = template.data_collator(stage_features)
                batch = to_device(batch, device)
                outputs = model(**batch)

                lm_logits = _output_get(outputs, "lm_logits")
                if lm_logits is None:
                    diag_lm_logits_missing_batches += 1
                    continue
                if not torch.is_tensor(lm_logits):
                    try:
                        lm_logits = torch.as_tensor(lm_logits)
                    except Exception:
                        diag_lm_logits_missing_batches += 1
                        continue
                if lm_logits.dim() != 3:
                    continue

                labels = batch.get("labels")
                if labels is None:
                    continue
                if not torch.is_tensor(labels):
                    try:
                        labels = torch.as_tensor(labels)
                    except Exception:
                        continue
                labels = labels.to(device=lm_logits.device).long()
                if labels.dim() != 2:
                    continue

                seq_len = min(int(lm_logits.shape[1]), int(labels.shape[1]))
                if seq_len <= 1:
                    continue
                pred = lm_logits[:, : seq_len - 1, :].argmax(dim=-1)
                tgt = labels[:, 1:seq_len]
                mask = tgt.ne(-100)
                if not torch.any(mask):
                    continue

                token_total_batch = int(mask.long().sum().item())
                token_correct_batch = int((pred.eq(tgt) & mask).long().sum().item())
                token_total += token_total_batch
                token_correct += token_correct_batch
                diag_eval_samples += int(mask.any(dim=1).long().sum().item())
    finally:
        _restore_model_mode(model, was_training)

    token_acc = np.nan
    if token_total > 0:
        token_acc = float(token_correct) / float(token_total)

    return {
        "token_acc": token_acc,
        "token_correct": int(token_correct),
        "token_total": int(token_total),
        "diag_eval_samples": int(diag_eval_samples),
        "diag_batches_used": int(diag_batches_used),
        "diag_batches_limit": int(max_batches),
        "diag_lm_logits_missing_batches": int(diag_lm_logits_missing_batches),
    }


def _decode_generate_output(
    tokenizer,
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
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        responses.append(text)
    return responses


def _collect_cls_from_eval_two_stage(
    model,
    eval_dataset,
    template,
    max_new_tokens: int,
    batch_size: int,
    gt_token_ids_by_name: Optional[Dict[str, List[int]]] = None,
    special_token_ids: Optional[Set[int]] = None,
) -> Dict[str, Any]:
    if eval_dataset is None:
        raise ValueError("eval_dataset is required for two-stage eval collection.")
    if template is None:
        raise ValueError("template is required for two-stage eval collection.")
    if not hasattr(eval_dataset, "__len__") or not hasattr(eval_dataset, "__getitem__"):
        raise ValueError("eval_dataset must support __len__ and __getitem__ for two-stage eval collection.")

    y_true: List[torch.Tensor] = []
    y_prob: List[torch.Tensor] = []
    lm_losses: List[float] = []
    cls_losses: List[float] = []
    total_losses: List[float] = []
    llm_token_hit = 0
    llm_token_total = 0
    llm_exact_hit = 0
    llm_eval_samples = 0

    total = len(eval_dataset)
    if total <= 0:
        return {
            "y_true": y_true,
            "y_prob": y_prob,
            "lm_losses": lm_losses,
            "cls_losses": cls_losses,
            "total_losses": total_losses,
            "llm_token_hit": llm_token_hit,
            "llm_token_total": llm_token_total,
            "llm_exact_hit": llm_exact_hit,
            "llm_eval_samples": llm_eval_samples,
            "eval_batches_used": 0,
            "eval_batches_total": 0,
        }
    if not isinstance(batch_size, int) or batch_size <= 0:
        batch_size = 1
    total_batches = int(np.ceil(float(total) / float(batch_size)))
    used_batches = 0

    device = _get_model_device(model)
    model_for_two_stage = _unwrap_model(model)
    if not hasattr(model_for_two_stage, "two_stage_cls_forward"):
        raise ValueError(
            "[callback_cls] two-stage eval requires model.two_stage_cls_forward, "
            f"got model type: {type(model_for_two_stage)}"
        )
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with _temporary_run_mode("validation"), torch.no_grad():
            for start in range(0, total, batch_size):
                used_batches += 1
                end = min(start + batch_size, total)
                samples = [eval_dataset[i] for i in range(start, end)]
                stage1_features: List[Dict[str, Any]] = []
                for sample in samples:
                    if not isinstance(sample, dict):
                        raise ValueError(f"eval_dataset[{start}] must be dict for two-stage eval collection.")
                    messages = ClassificationEvalCallback._extract_messages_from_sample(sample)
                    if not isinstance(messages, list):
                        keys = list(sample.keys()) if isinstance(sample, dict) else []
                        raise ValueError(
                            f"eval_dataset[{start}] missing messages for two-stage eval collection. "
                            f"available_keys={keys}"
                        )
                    stripped_messages = ClassificationEvalCallback._strip_assistant_messages(messages)
                    feature = {"messages": stripped_messages}
                    mm_item = sample.get("mm_item")
                    if mm_item is not None:
                        feature["mm_item"] = mm_item
                    stage1_features.append(feature)

                stage1_batch = template.data_collator(stage1_features)
                stage1_batch = to_device(stage1_batch, device)

                outputs = model_for_two_stage.two_stage_cls_forward(
                    input_ids=stage1_batch["input_ids"],
                    attention_mask=stage1_batch["attention_mask"],
                    mm_inputs=stage1_batch.get("mm_inputs"),
                    max_new_tokens=max_new_tokens,
                )
                generated_sequences = _output_get(outputs, "generated_sequences")
                generated_mask = _output_get(outputs, "generated_attention_mask")
                if gt_token_ids_by_name and generated_sequences is not None:
                    if not torch.is_tensor(generated_sequences):
                        generated_sequences = torch.as_tensor(generated_sequences)
                    if generated_sequences.dim() == 1:
                        generated_sequences = generated_sequences.unsqueeze(0)
                    if generated_sequences.dim() != 2:
                        raise ValueError(
                            "generated_sequences must be 2D in two-stage eval, "
                            f"got shape={tuple(generated_sequences.shape)}"
                        )
                    if generated_sequences.shape[0] != len(samples):
                        raise ValueError(
                            "two-stage generated batch size mismatch for llm metrics: "
                            f"generated={generated_sequences.shape[0]} samples={len(samples)}"
                        )

                    if generated_mask is not None and not torch.is_tensor(generated_mask):
                        generated_mask = torch.as_tensor(generated_mask)
                    if torch.is_tensor(generated_mask) and generated_mask.dim() == 1:
                        generated_mask = generated_mask.unsqueeze(0)
                    if torch.is_tensor(generated_mask):
                        if generated_mask.shape[0] != generated_sequences.shape[0]:
                            raise ValueError(
                                "generated_attention_mask batch size mismatch for llm metrics: "
                                f"mask={generated_mask.shape[0]} generated={generated_sequences.shape[0]}"
                            )

                    for i, sample in enumerate(samples):
                        if not isinstance(sample, dict):
                            continue
                        name = str(sample.get("name", "")).strip()
                        if not name:
                            continue
                        gt_ids = gt_token_ids_by_name.get(name)
                        if gt_ids is None:
                            continue

                        pred_ids = generated_sequences[i]
                        if torch.is_tensor(generated_mask):
                            pred_len = int(generated_mask[i].long().sum().item())
                            if pred_len < 0:
                                pred_len = 0
                            pred_ids = pred_ids[:pred_len]
                        pred_ids = pred_ids.detach().cpu().tolist()

                        pred_ids = _strip_special_token_ids(pred_ids, special_token_ids)
                        gt_eval_ids = _strip_special_token_ids(gt_ids, special_token_ids)
                        hit, total_tokens, exact = _compute_token_match_stats(pred_ids, gt_eval_ids)
                        if total_tokens <= 0:
                            continue
                        llm_token_hit += int(hit)
                        llm_token_total += int(total_tokens)
                        llm_exact_hit += int(exact)
                        llm_eval_samples += 1

                cls_probs = _output_get(outputs, "cls_probs")
                cls_logits = _output_get(outputs, "cls_logits")
                if cls_logits is None:
                    cls_logits = _output_get(outputs, "logits")
                cls_labels = _to_label_tensor(_output_get(outputs, "cls_labels"))
                lm_loss = _tensor_to_float(_output_get(outputs, "lm_loss"))
                cls_loss = _tensor_to_float(_output_get(outputs, "cls_loss"))
                total_loss = _tensor_to_float(_output_get(outputs, "total_loss"))
                if total_loss is None:
                    total_loss = _tensor_to_float(_output_get(outputs, "loss"))

                if cls_probs is None and cls_logits is not None:
                    cls_probs = torch.softmax(cls_logits, dim=-1)
                if cls_probs is None:
                    continue

                if cls_labels is None:
                    cls_labels = _extract_labels_from_mm_inputs(stage1_batch.get("mm_inputs"))
                if cls_labels is None:
                    continue

                y_prob.append(cls_probs.detach().float().cpu())
                y_true.append(cls_labels.detach().long().cpu())
                _append_if_finite(lm_losses, lm_loss)
                _append_if_finite(cls_losses, cls_loss)
                _append_if_finite(total_losses, total_loss)
    finally:
        _restore_model_mode(model, was_training)

    return {
        "y_true": y_true,
        "y_prob": y_prob,
        "lm_losses": lm_losses,
        "cls_losses": cls_losses,
        "total_losses": total_losses,
        "llm_token_hit": llm_token_hit,
        "llm_token_total": llm_token_total,
        "llm_exact_hit": llm_exact_hit,
        "llm_eval_samples": llm_eval_samples,
        "eval_batches_used": int(used_batches),
        "eval_batches_total": int(total_batches),
    }


def _unwrap_model(model):
    if hasattr(model, "module"):
        model = model.module
    if hasattr(model, "base_model"):
        model = model.base_model
    if hasattr(model, "model"):
        model = model.model
    return model


def _clear_dir(path: Path) -> None:
    if not path.exists():
        return
    for p in path.iterdir():
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()


def _parse_best_cls_from_name(name: str) -> Optional[Tuple[str, float, str]]:
    if name == BEST_VAL_AUC_NAME:
        return BEST_VAL_AUC_METRIC, float("-inf"), "stable"
    if name.startswith("checkpoint-best_"):
        name_type = "checkpoint"
        raw = name[len("checkpoint-best_"):]
    elif name.startswith("best_"):
        name_type = "stable"
        raw = name[len("best_"):]
    else:
        return None
    if "-" not in raw:
        return None
    metric, score_raw = raw.rsplit("-", 1)
    if not metric:
        return None
    try:
        score = float(score_raw)
    except ValueError:
        return None
    return metric, score, name_type


def _is_best_cls_ckpt_name(name: str) -> bool:
    parsed = _parse_best_cls_from_name(name)
    return parsed is not None and parsed[2] == "checkpoint"


def _is_best_cls_stable_name(name: str) -> bool:
    parsed = _parse_best_cls_from_name(name)
    return parsed is not None and parsed[2] == "stable"


def _is_protected_checkpoint_name(name: str) -> bool:
    return name in {"checkpoint-last", BEST_VAL_AUC_NAME} or _is_best_cls_ckpt_name(name)


def _find_existing_best_cls(
    output_dir: Path,
    prefer_metric: str = BEST_VAL_AUC_METRIC,
    fallback_metrics: Tuple[str, ...] = ("f1_macro",),
) -> Optional[Tuple[str, float]]:
    if not output_dir.exists():
        return None
    if (output_dir / BEST_VAL_AUC_NAME).is_dir():
        return BEST_VAL_AUC_METRIC, float("-inf")
    best_by_metric: Dict[str, float] = {}
    for p in output_dir.iterdir():
        if not p.is_dir():
            continue
        parsed = _parse_best_cls_from_name(p.name)
        if parsed is None:
            continue
        metric, score, _ = parsed
        prev = best_by_metric.get(metric)
        if prev is None or score > prev:
            best_by_metric[metric] = float(score)
    for metric_name in (prefer_metric, *fallback_metrics):
        score = best_by_metric.get(metric_name)
        if score is not None:
            return metric_name, float(score)
    return None


def _save_classifier_bin(model, ckpt_dir: Path) -> None:
    mm_model = _unwrap_model(model)
    cls_head = getattr(mm_model, "cls_head", None)
    if cls_head is None:
        raise ValueError("Failed to save llm_classifier.bin: cls_head is missing in model.")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(cls_head.state_dict(), str(ckpt_dir / "llm_classifier.bin"))


def _save_mm_adapter_bin(model, ckpt_dir: Path) -> None:
    mm_model = _unwrap_model(model)
    mm_projector = getattr(mm_model, "mm_projector", None)
    if mm_projector is None:
        raise ValueError("Failed to save mm_adapter.bin: mm_projector is missing in model.")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(mm_projector.state_dict(), str(ckpt_dir / "mm_adapter.bin"))


def _save_mmcls_projector_bin(model, ckpt_dir: Path) -> None:
    mm_model = _unwrap_model(model)
    mmcls_projector = getattr(mm_model, "mmcls_projector", None)
    if mmcls_projector is None:
        raise ValueError("Failed to save llm_mmcls_projector.bin: mmcls_projector is missing in model.")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(mmcls_projector.state_dict(), str(ckpt_dir / "llm_mmcls_projector.bin"))


def _save_time_gap_proj_bin(model, ckpt_dir: Path) -> bool:
    mm_model = _unwrap_model(model)
    time_gap_proj = getattr(mm_model, "time_gap_proj", None)
    if time_gap_proj is None:
        return False
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(time_gap_proj.state_dict(), str(ckpt_dir / "time_gap_proj.bin"))
    return True


def _save_pmn_projector_bin(model, ckpt_dir: Path) -> bool:
    mm_model = _unwrap_model(model)
    pmn_projector = getattr(mm_model, "pmn_projector", None)
    if pmn_projector is None:
        return False
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(pmn_projector.state_dict(), str(ckpt_dir / "pmn_projector.bin"))
    return True


def _save_pmn_router_bin(model, ckpt_dir: Path) -> bool:
    mm_model = _unwrap_model(model)
    mm_encoder = getattr(mm_model, "mm_encoder", None)
    if mm_encoder is None:
        return False
    pmn = getattr(mm_encoder, "dpm", None) or getattr(mm_encoder, "pmn", None)
    if pmn is None or not hasattr(pmn, "router"):
        return False
    router = getattr(pmn, "router", None)
    if router is None:
        return False
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(router.state_dict(), str(ckpt_dir / "pmn_router.bin"))
    return True


def _log_wandb(payload: Dict[str, float], step: Optional[int] = None) -> None:
    if not payload:
        return
    try:
        import wandb
    except Exception:
        return
    run = getattr(wandb, "run", None)
    if run is None:
        return
    if step is None:
        wandb.log(payload)
        return

    step_val = int(step)
    current_step = getattr(run, "step", None)
    if isinstance(current_step, (int, np.integer)) and step_val < int(current_step):
        # on_evaluate runs after Trainer has already logged eval metrics at this global_step.
        # Logging with the stale step may be dropped by wandb; fall back to current step logging.
        wandb.log(payload)
        return
    wandb.log(payload, step=step_val)


class WandBGroupCallback(TrainerCallback):
    def __init__(self):
        self._group_set = False

    def on_init_end(self, args, state, control, **kwargs):
        if self._group_set:
            return control
        group = os.environ.get("WANDB_RUN_GROUP")
        if not group:
            return control
        try:
            import wandb
        except ImportError:
            return control
        if wandb.run is not None:
            try:
                object.__setattr__(wandb.run, "group", group)
                self._group_set = True
            except Exception:
                pass
        return control


class ClassificationEvalCallback(TrainerCallback):
    def __init__(self):
        self.trainer = None
        self.num_samples = int(os.environ.get("MM_EVAL_NUM_SAMPLES", "3"))
        self.max_new_tokens = int(os.environ.get("MM_EVAL_MAX_NEW_TOKENS", "512"))
        self.eval_two_stage = str(os.environ.get("MM_EVAL_TWO_STAGE", "true")).strip().lower() in {"1", "true", "yes"}
        self.diag_max_batches = 2
        self._best_cls_metric: Optional[str] = None
        self._best_cls_score: Optional[float] = None
        self._pending_best_step: Optional[int] = None
        self._pending_best_cls_metric: Optional[str] = None
        self._pending_best_cls_score: Optional[float] = None
        self._patched_rotation_guard_trainer_id: Optional[int] = None
        self._two_stage_dataset_cache = None
        self._two_stage_dataset_cache_key: Optional[tuple] = None
        self._teacher_forced_diag_dataset_cache = None
        self._teacher_forced_diag_dataset_cache_key: Optional[tuple] = None

    def _resolve_trainer(self, kwargs: Dict[str, Any]):
        trainer = kwargs.get("trainer") or self.trainer
        if trainer is not None and self.trainer is None:
            self.trainer = trainer
        return trainer

    def _ensure_checkpoint_rotation_guard(self, trainer) -> None:
        if trainer is None:
            return
        trainer_id = int(id(trainer))
        if self._patched_rotation_guard_trainer_id == trainer_id:
            return
        patched_any = False

        sorted_fn = getattr(trainer, "_sorted_checkpoints", None)
        if callable(sorted_fn) and not bool(getattr(sorted_fn, "_mmcls_rotation_guard", False)):
            # Keep trainer checkpoint rotation from deleting checkpoint-last / checkpoint-best_*.
            def _sorted_checkpoints(*inner_args, **inner_kwargs):
                checkpoints = sorted_fn(*inner_args, **inner_kwargs)
                if not checkpoints:
                    return checkpoints
                return [p for p in checkpoints if not _is_protected_checkpoint_name(Path(p).name)]

            _sorted_checkpoints._mmcls_rotation_guard = True
            trainer._sorted_checkpoints = _sorted_checkpoints
            patched_any = True

        rotate_fn = getattr(trainer, "_rotate_checkpoints", None)
        if callable(rotate_fn) and not bool(getattr(rotate_fn, "_mmcls_rotation_guard", False)):
            # Some Trainer versions rotate checkpoints via _rotate_checkpoints directly.
            # Temporarily patch _sorted_checkpoints during rotation as a second guard.
            def _rotate_checkpoints(*inner_args, **inner_kwargs):
                current_sorted = getattr(trainer, "_sorted_checkpoints", None)
                if callable(current_sorted):
                    saved_sorted = current_sorted

                    def _sorted_guarded(*a, **k):
                        checkpoints = saved_sorted(*a, **k)
                        if not checkpoints:
                            return checkpoints
                        return [p for p in checkpoints if not _is_protected_checkpoint_name(Path(p).name)]

                    _sorted_guarded._mmcls_rotation_guard = True
                    trainer._sorted_checkpoints = _sorted_guarded
                    try:
                        return rotate_fn(*inner_args, **inner_kwargs)
                    finally:
                        trainer._sorted_checkpoints = saved_sorted
                return rotate_fn(*inner_args, **inner_kwargs)

            _rotate_checkpoints._mmcls_rotation_guard = True
            trainer._rotate_checkpoints = _rotate_checkpoints
            patched_any = True

        if patched_any:
            self._patched_rotation_guard_trainer_id = trainer_id
            print("[callback_cls] patched trainer checkpoint rotation guard")
            return

        print(
            "[callback_cls] checkpoint rotation guard not patched "
            f"(trainer has _sorted_checkpoints={callable(getattr(trainer, '_sorted_checkpoints', None))}, "
            f"_rotate_checkpoints={callable(getattr(trainer, '_rotate_checkpoints', None))})"
        )

    @staticmethod
    def _resolve_eval_dataset(trainer, eval_dataloader, kwargs) -> Any:
        eval_dataset = kwargs.get("eval_dataset")
        if eval_dataset is None and trainer is not None:
            eval_dataset = getattr(trainer, "eval_dataset", None)
        if eval_dataset is None and eval_dataloader is not None:
            eval_dataset = getattr(eval_dataloader, "dataset", None)
        if trainer is not None and eval_dataset is not None and getattr(trainer, "eval_dataset", None) is None:
            trainer.eval_dataset = eval_dataset
        return eval_dataset

    @staticmethod
    def _extract_messages_from_sample(sample: Any) -> Optional[List[dict]]:
        if not isinstance(sample, dict):
            return None
        for key in ("messages", "raw_messages"):
            value = sample.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except Exception:
                    continue
                if isinstance(parsed, list):
                    return parsed
        return None

    def _dataset_has_messages(self, eval_dataset) -> bool:
        if eval_dataset is None or not hasattr(eval_dataset, "__len__") or not hasattr(eval_dataset, "__getitem__"):
            return False
        total = len(eval_dataset)
        if total <= 0:
            return True
        try:
            sample = eval_dataset[0]
        except Exception:
            return False
        messages = self._extract_messages_from_sample(sample)
        return isinstance(messages, list)

    def _build_two_stage_eval_dataset_from_env(self):
        qa_val = os.environ.get("MM_EVAL_VAL_JSONL") or os.environ.get("MM_QA_VAL")
        data_image_path = os.environ.get("MM_DATA_IMAGE_PATH")
        data_tabular_path = os.environ.get("MM_DATA_TABULAR_PATH")
        use_variables_name = os.environ.get("MM_USE_VARIABLES_NAME")

        if not qa_val or not data_image_path or not data_tabular_path:
            return None
        qa_val_path = Path(str(qa_val))
        key = (
            str(qa_val_path),
            str(data_image_path),
            str(data_tabular_path),
            str(use_variables_name),
        )
        if self._two_stage_dataset_cache is not None and self._two_stage_dataset_cache_key == key:
            return self._two_stage_dataset_cache
        if not qa_val_path.exists():
            return None
        try:
            from mlm.data.mm_dataset import MMQADataset
        except Exception:
            return None
        try:
            dataset = MMQADataset(
                qa_jsonl=str(qa_val_path),
                data_image_path=str(data_image_path),
                data_tabular_path=str(data_tabular_path),
                split="validation",
                use_variables_name=use_variables_name,
                drop_assistant=True,
            )
        except Exception as e:
            print(f"[callback_cls] failed to build two-stage eval dataset from env: {type(e).__name__}: {e}")
            return None
        self._two_stage_dataset_cache = dataset
        self._two_stage_dataset_cache_key = key
        print(
            "[callback_cls] built two-stage eval dataset from env "
            f"(qa={qa_val_path}, size={len(dataset)})"
        )
        return dataset

    def _ensure_two_stage_eval_dataset(self, eval_dataset):
        if self._dataset_has_messages(eval_dataset):
            return eval_dataset
        rebuilt = self._build_two_stage_eval_dataset_from_env()
        if rebuilt is not None and self._dataset_has_messages(rebuilt):
            return rebuilt
        return eval_dataset

    def _build_teacher_forced_diag_dataset_from_env(self):
        qa_val = os.environ.get("MM_EVAL_VAL_JSONL") or os.environ.get("MM_QA_VAL")
        data_image_path = os.environ.get("MM_DATA_IMAGE_PATH")
        data_tabular_path = os.environ.get("MM_DATA_TABULAR_PATH")
        use_variables_name = os.environ.get("MM_USE_VARIABLES_NAME")

        if not qa_val or not data_image_path or not data_tabular_path:
            return None
        qa_val_path = Path(str(qa_val))
        key = (
            str(qa_val_path),
            str(data_image_path),
            str(data_tabular_path),
            str(use_variables_name),
            "teacher_forced_diag",
            "split_test",
            "drop_assistant_false",
        )
        if (
            self._teacher_forced_diag_dataset_cache is not None
            and self._teacher_forced_diag_dataset_cache_key == key
        ):
            return self._teacher_forced_diag_dataset_cache
        if not qa_val_path.exists():
            return None
        try:
            from mlm.data.mm_dataset import MMQADataset
        except Exception:
            return None
        try:
            dataset = MMQADataset(
                qa_jsonl=str(qa_val_path),
                data_image_path=str(data_image_path),
                data_tabular_path=str(data_tabular_path),
                split="validation",
                use_variables_name=use_variables_name,
                drop_assistant=False,
            )
        except Exception as e:
            print(
                "[callback_cls] failed to build teacher-forced diagnostic dataset from env: "
                f"{type(e).__name__}: {e}"
            )
            return None
        self._teacher_forced_diag_dataset_cache = dataset
        self._teacher_forced_diag_dataset_cache_key = key
        print(
            "[callback_cls] built teacher-forced diagnostic dataset from env "
            f"(qa={qa_val_path}, size={len(dataset)}, drop_assistant=False)"
        )
        return dataset

    @staticmethod
    def _resolve_tokenizer_for_template(trainer, model):
        candidates = []
        if trainer is not None:
            candidates.extend(
                [
                    getattr(trainer, "tokenizer", None),
                    getattr(trainer, "processing_class", None),
                ]
            )
        if model is not None:
            unwrapped = _unwrap_model(model)
            candidates.extend(
                [
                    getattr(model, "tokenizer", None),
                    getattr(unwrapped, "tokenizer", None),
                ]
            )
        for tok in candidates:
            if tok is None:
                continue
            if hasattr(tok, "apply_chat_template") and hasattr(tok, "decode"):
                return tok
        return None

    def _resolve_or_build_template(self, trainer, model):
        if trainer is not None:
            template = getattr(trainer, "template", None)
            if template is not None:
                return template

        tokenizer = self._resolve_tokenizer_for_template(trainer, model)
        if tokenizer is None:
            return None
        try:
            from swift.llm import TemplateMeta
            from mlm.template.mmgrats_pmn_template import MMGraTSPMNTemplate
        except Exception:
            return None

        template_meta = TemplateMeta(
            template_type="mmgrats_pmn_cls",
            prefix=[""],
            prompt=[""],
            chat_sep=None,
            suffix=[""],
            template_cls=MMGraTSPMNTemplate,
        )
        template = MMGraTSPMNTemplate(
            processor=tokenizer,
            template_meta=template_meta,
        )
        if trainer is not None:
            trainer.template = template
        return template

    @staticmethod
    def _strip_assistant_messages(messages: List[dict]) -> List[dict]:
        if not messages:
            return messages
        cleaned = list(messages)
        while cleaned and cleaned[-1].get("role") == "assistant":
            cleaned.pop()
        return cleaned

    @staticmethod
    def _extract_last_user_question(messages: List[dict]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return str(msg.get("content", ""))
        return ""

    def _load_samples_from_eval_dataset(
        self,
        eval_dataset,
        limit: int,
    ) -> List[tuple[str, str, List[dict], Optional[dict]]]:
        if not hasattr(eval_dataset, "__len__") or not hasattr(eval_dataset, "__getitem__"):
            raise ValueError("eval_dataset must support __len__ and __getitem__ for decode sampling.")
        total = len(eval_dataset)
        if total <= 0 or limit <= 0:
            return []

        samples: List[tuple[str, str, List[dict], Optional[dict]]] = []
        for i in range(min(limit, total)):
            sample = eval_dataset[i]
            if not isinstance(sample, dict):
                raise ValueError(f"eval_dataset[{i}] must be dict, got: {type(sample)}")
            messages = self._extract_messages_from_sample(sample)
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"eval_dataset[{i}] missing messages for decode sampling.")
            messages = self._strip_assistant_messages(messages)
            if not messages:
                raise ValueError(f"eval_dataset[{i}] has empty messages after stripping assistant.")
            name = str(sample.get("name", ""))
            question = self._extract_last_user_question(messages)
            mm_item = sample.get("mm_item")
            samples.append((name, question, messages, mm_item))
        return samples

    def _infer_one(self, messages: List[dict], mm_item: Optional[dict]) -> str:
        if self.trainer is None:
            raise ValueError("trainer is required for decode sampling.")
        model = getattr(self.trainer, "model", None)
        template = self._resolve_or_build_template(self.trainer, model)
        if template is None or model is None:
            raise ValueError("trainer.template and trainer.model are required for decode sampling.")

        inputs = {"messages": messages}
        if mm_item is not None:
            inputs["mm_item"] = mm_item
        batch = template.data_collator([inputs]) if hasattr(template, "data_collator") else inputs
        batch = to_device(batch, model.device)

        with torch.inference_mode(), template.generate_context():
            if hasattr(template, "_post_encode"):
                batch = template._post_encode(model, batch)
            outputs = template.generate(model, max_new_tokens=self.max_new_tokens, **batch)

        if isinstance(outputs, dict):
            seqs = outputs.get("sequences")
        else:
            seqs = getattr(outputs, "sequences", outputs)
        if seqs is None:
            raise ValueError("template.generate must return sequences for decode sampling.")
        if torch.is_tensor(seqs) and seqs.dim() == 1:
            seqs = seqs.unsqueeze(0)
        if not torch.is_tensor(seqs):
            seqs = torch.tensor(seqs)
        seq = seqs[0]

        prompt_len = 0
        if "input_ids" in batch and torch.is_tensor(batch["input_ids"]):
            prompt_len = int(batch["input_ids"].shape[1])
        gen_ids = template.get_generate_ids(seq, prompt_len)
        if torch.is_tensor(gen_ids):
            gen_ids = gen_ids.tolist()
        return template.decode(gen_ids, skip_special_tokens=True)

    def _log_eval_decode_samples(self) -> None:
        if self.trainer is None:
            return
        eval_dataset = getattr(self.trainer, "eval_dataset", None)
        if eval_dataset is None:
            print("[callback_cls] eval_dataset is missing, skip decode samples.")
            return
        samples = self._load_samples_from_eval_dataset(eval_dataset, self.num_samples)
        if not samples:
            print("[callback_cls] no decode samples collected on eval split.")
            return
        print(f"[callback_cls] decode {len(samples)} validation samples:")
        for i, (name, question, messages, mm_item) in enumerate(samples):
            response = self._infer_one(messages, mm_item)
            print(f"[callback_cls][sample_{i}] name: {name}")
            print(f"[callback_cls][sample_{i}] question: {question}")
            print(f"[callback_cls][sample_{i}] response: {response}")

    def on_init_end(self, args, state, control, **kwargs):
        trainer = self._resolve_trainer(kwargs)
        print(
            f"[callback_cls] ClassificationEvalCallback initialized: "
            f"num_samples={self.num_samples}, max_new_tokens={self.max_new_tokens}, "
            f"eval_two_stage={self.eval_two_stage}"
        )
        self._ensure_checkpoint_rotation_guard(trainer)

        output_dir = Path(args.output_dir)
        existing_best = _find_existing_best_cls(output_dir)
        if existing_best is not None:
            self._best_cls_metric = str(existing_best[0])
            self._best_cls_score = float(existing_best[1])
            print(
                f"[callback_cls] loaded existing best {self._best_cls_metric}="
                f"{self._best_cls_score:.6f}"
            )
        return control

    @staticmethod
    def _to_metric_log(metrics: Dict[str, object]) -> Dict[str, float]:
        log_dict: Dict[str, float] = {}
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.integer, np.floating)):
                val = float(v)
                if not np.isnan(val):
                    log_dict[f"eval_cls/{k}"] = val
        return log_dict

    @staticmethod
    def _to_diag_metric_log(metrics: Dict[str, object]) -> Dict[str, float]:
        log_dict: Dict[str, float] = {}
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.integer, np.floating)):
                val = float(v)
                if not np.isnan(val):
                    log_dict[f"eval_diag/{k}"] = val
        return log_dict

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        trainer = self._resolve_trainer(kwargs)
        self._ensure_checkpoint_rotation_guard(trainer)
        if not _is_world_process_zero(trainer, state):
            return control

        model = kwargs.get("model") or getattr(trainer, "model", None)
        if model is None:
            return control
        eval_dataloader = kwargs.get("eval_dataloader")
        if eval_dataloader is None and trainer is not None:
            eval_dataloader = trainer.get_eval_dataloader()
        eval_batch_size = None
        if eval_dataloader is not None:
            eval_batch_size = getattr(eval_dataloader, "batch_size", None)
        if not isinstance(eval_batch_size, int) or eval_batch_size <= 0:
            eval_batch_size = int(getattr(args, "per_device_eval_batch_size", 1) or 1)

        if self.eval_two_stage:
            eval_dataset = self._resolve_eval_dataset(trainer, eval_dataloader, kwargs)
            eval_dataset = self._ensure_two_stage_eval_dataset(eval_dataset)
            if trainer is not None and eval_dataset is not None:
                trainer.eval_dataset = eval_dataset
            template = self._resolve_or_build_template(trainer, model)

            if eval_dataset is None or template is None:
                missing = []
                if eval_dataset is None:
                    missing.append("eval_dataset(eval_dataloader.dataset)")
                if template is None:
                    missing.append("template(tokenizer/template_meta)")
                raise ValueError(
                    "[callback_cls] two-stage eval requested but missing required objects: "
                    + "/".join(missing)
                )
            collected = _collect_cls_from_eval_two_stage(
                model=model,
                eval_dataset=eval_dataset,
                template=template,
                max_new_tokens=self.max_new_tokens,
                batch_size=eval_batch_size,
                gt_token_ids_by_name=None,
                special_token_ids=None,
            )
        else:
            if eval_dataloader is None:
                return control
            collected = _collect_cls_from_eval(
                model=model,
                eval_dataloader=eval_dataloader,
            )
            eval_dataset = self._resolve_eval_dataset(trainer, eval_dataloader, kwargs)
            eval_dataset = self._ensure_two_stage_eval_dataset(eval_dataset)
            if trainer is not None and eval_dataset is not None:
                trainer.eval_dataset = eval_dataset
        y_true = collected["y_true"]
        y_prob = collected["y_prob"]
        lm_losses = collected["lm_losses"]
        cls_losses = collected["cls_losses"]
        total_losses = collected["total_losses"]

        if not y_true or not y_prob:
            print("[callback_cls] no cls predictions collected on eval split")
            return control

        y_true_np = torch.cat(y_true, dim=0).numpy()
        y_prob_np = torch.cat(y_prob, dim=0).numpy()
        cls_metrics = classification_metrics(y_true_np, y_prob_np)
        if lm_losses:
            cls_metrics["lm_loss"] = float(np.mean(lm_losses))
        if cls_losses:
            cls_metrics["cls_loss"] = float(np.mean(cls_losses))
        if total_losses:
            cls_metrics["total_loss"] = float(np.mean(total_losses))
        log_dict = self._to_metric_log(cls_metrics)
        if log_dict:
            if trainer is not None:
                trainer.log(log_dict)
            if isinstance(metrics, dict):
                metrics.update(log_dict)
            _log_wandb(log_dict, step=int(state.global_step))
            print(f"[callback_cls] eval cls metrics: {log_dict}")

        try:
            diag_template = self._resolve_or_build_template(trainer, model)
            diag_dataset = self._build_teacher_forced_diag_dataset_from_env()
            if diag_template is None:
                print("[callback_cls] skip teacher-forced diagnostic eval: template unavailable")
            elif diag_dataset is None:
                print("[callback_cls] skip teacher-forced diagnostic eval: dataset unavailable")
            else:
                diag_metrics = _collect_teacher_forced_diag(
                    model=model,
                    eval_dataset=diag_dataset,
                    template=diag_template,
                    batch_size=eval_batch_size,
                    max_batches=self.diag_max_batches,
                )
                diag_log = self._to_diag_metric_log(diag_metrics)
                if diag_log:
                    if trainer is not None:
                        trainer.log(diag_log)
                    if isinstance(metrics, dict):
                        metrics.update(diag_log)
                    _log_wandb(diag_log, step=int(state.global_step))
                    print(f"[callback_cls] eval teacher-forced diag metrics: {diag_log}")
                else:
                    print("[callback_cls] teacher-forced diagnostic eval produced no finite metrics")
        except Exception as e:
            print(
                "[callback_cls] skip teacher-forced diagnostic eval due to error: "
                f"{type(e).__name__}: {e}"
            )

        self._log_eval_decode_samples()

        val_auc = cls_metrics.get("roc_auc_ovr_macro")
        if isinstance(val_auc, (int, float, np.integer, np.floating)):
            val_auc = float(val_auc)
            if not np.isnan(val_auc):
                best_before = self._best_cls_score if self._best_cls_metric == BEST_VAL_AUC_METRIC else None
                if best_before is None or val_auc > best_before:
                    self._best_cls_metric = BEST_VAL_AUC_METRIC
                    self._best_cls_score = val_auc
                    self._pending_best_step = int(state.global_step)
                    self._pending_best_cls_metric = BEST_VAL_AUC_METRIC
                    self._pending_best_cls_score = val_auc
                    print(
                        f"[callback_cls] new best validation AUC={val_auc:.6f} "
                        f"(prev={best_before if best_before is not None else 'None'}) "
                        f"at step={state.global_step}"
                    )
                    control.should_save = True
                else:
                    print(
                        f"[callback_cls] validation AUC={val_auc:.6f} did not improve "
                        f"current_best={best_before if best_before is not None else 'None'}"
                    )
        return control

    def on_save(self, args, state, control, **kwargs):
        trainer = self._resolve_trainer(kwargs)
        self._ensure_checkpoint_rotation_guard(trainer)
        if not _is_world_process_zero(trainer, state):
            return control

        model = kwargs.get("model")
        if model is None and trainer is not None:
            model = getattr(trainer, "model", None)
        if model is None:
            return control

        output_dir = Path(args.output_dir)
        new_ckpt = output_dir / f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}"
        ckpt_last = output_dir / "checkpoint-last"

        if new_ckpt.exists():
            _save_mm_adapter_bin(model, new_ckpt)
            _save_classifier_bin(model, new_ckpt)
            _save_mmcls_projector_bin(model, new_ckpt)
            _save_time_gap_proj_bin(model, new_ckpt)
            _save_pmn_projector_bin(model, new_ckpt)
            _save_pmn_router_bin(model, new_ckpt)

        if (
            self._pending_best_step == int(state.global_step)
            and self._pending_best_cls_metric is not None
            and self._pending_best_cls_score is not None
            and not new_ckpt.exists()
        ):
            raise ValueError(
                "Expected checkpoint directory is missing when updating best checkpoint: "
                f"{new_ckpt}"
            )

        if new_ckpt.exists():
            if ckpt_last.exists():
                _clear_dir(ckpt_last)
                for p in new_ckpt.iterdir():
                    shutil.move(str(p), str(ckpt_last / p.name))
                new_ckpt.rmdir()
            else:
                shutil.move(str(new_ckpt), str(ckpt_last))
            print("[callback_cls] updated checkpoint-last")

        if (
            self._pending_best_step == int(state.global_step)
            and self._pending_best_cls_metric is not None
            and self._pending_best_cls_score is not None
        ):
            if not ckpt_last.exists():
                raise ValueError(
                    "checkpoint-last is missing when updating best checkpoint "
                    f"at step={state.global_step}"
                )
            stable_best_dir = output_dir / BEST_VAL_AUC_NAME
            best_tmp = output_dir / f"{BEST_VAL_AUC_NAME}.tmp"
            if best_tmp.exists():
                shutil.rmtree(best_tmp)
            shutil.copytree(ckpt_last, best_tmp)
            if stable_best_dir.exists():
                shutil.rmtree(stable_best_dir)
            shutil.move(str(best_tmp), str(stable_best_dir))
            for p in output_dir.iterdir():
                if not p.is_dir():
                    continue
                if p.name in {"checkpoint-last", BEST_VAL_AUC_NAME}:
                    continue
                parsed = _parse_best_cls_from_name(p.name)
                if parsed is None:
                    continue
                shutil.rmtree(p)
            print(
                f"[callback_cls] updated {BEST_VAL_AUC_NAME} "
                f"(validation AUC={float(self._pending_best_cls_score):.6f})"
            )
            self._pending_best_step = None
            self._pending_best_cls_metric = None
            self._pending_best_cls_score = None
        return control


class TrainingLossWandbCallback(TrainerCallback):
    def __init__(self):
        self.trainer = None

    def on_init_end(self, args, state, control, **kwargs):
        self.trainer = kwargs.get("trainer")
        print("[callback_cls] TrainingLossWandbCallback initialized")
        return control

    @staticmethod
    def _extract_learning_rates(trainer) -> Optional[Dict[str, float]]:
        if trainer is None:
            return None
        optimizer = getattr(trainer, "optimizer", None)
        if optimizer is None:
            return None
        param_groups = getattr(optimizer, "param_groups", None)
        if not isinstance(param_groups, list) or not param_groups:
            return None

        global_lrs: List[float] = []
        projector_lrs: List[float] = []
        for group in param_groups:
            if "lr" not in group:
                raise ValueError("Optimizer param group missing 'lr'.")
            lr = float(group["lr"])
            lr_factor = float(group.get("lr_factor", 1.0))
            if lr_factor <= 0:
                raise ValueError(f"Optimizer param group has invalid lr_factor={lr_factor}.")
            global_lrs.append(lr / lr_factor)
            if str(group.get("lr_role", "")) == "projector":
                projector_lrs.append(lr)

        global_lr = float(global_lrs[0])
        for v in global_lrs[1:]:
            if not np.isclose(float(v), global_lr, atol=1e-12):
                raise ValueError(
                    f"Inconsistent global learning rates across param groups: {global_lrs}. "
                    "Expected all groups to share the same scheduler-scaled global LR."
                )

        projector_lr = global_lr
        if projector_lrs:
            projector_lr = float(projector_lrs[0])
            for v in projector_lrs[1:]:
                if not np.isclose(float(v), projector_lr, atol=1e-12):
                    raise ValueError(f"Inconsistent projector learning rates across projector groups: {projector_lrs}")

        return {
            "learning_rate": global_lr,
            "projector_learning_rate": projector_lr,
        }

    def on_log(self, args, state, control, logs=None, **kwargs):
        trainer = self.trainer
        if not _is_world_process_zero(trainer):
            return control

        if logs is None:
            return control

        model = kwargs.get("model")
        if model is None and trainer is not None:
            model = getattr(trainer, "model", None)

        payload: Dict[str, float] = {}
        lr_payload = self._extract_learning_rates(trainer)
        if lr_payload is not None:
            payload.update(lr_payload)

        if model is not None:
            model = _unwrap_model(model)
        loss_dict = getattr(model, "latest_loss_dict", None) if model is not None else None
        if isinstance(loss_dict, dict):
            for k in ("lm_loss", "cls_loss", "total_loss"):
                v = loss_dict.get(k)
                if v is None:
                    continue
                val = float(v)
                if np.isnan(val):
                    continue
                payload[f"train/{k}"] = val
        if not payload:
            return control

        logs.update(payload)
        _log_wandb(payload, step=int(state.global_step))
        return control


swift_extra_callbacks.append(WandBGroupCallback())
swift_extra_callbacks.append(ClassificationEvalCallback())
swift_extra_callbacks.append(TrainingLossWandbCallback())
