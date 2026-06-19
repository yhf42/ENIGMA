import json
import argparse
import ast
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import os
import re
from difflib import SequenceMatcher
from typing import Any, Optional, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    average_precision_score,
)
from sklearn.preprocessing import label_binarize


def _specificity_macro_from_confusion_matrix(cm: np.ndarray) -> float:
    """Compute macro-averaged specificity from a multiclass confusion matrix."""
    tp = np.diag(cm)
    fp = np.sum(cm, axis=0) - tp
    fn = np.sum(cm, axis=1) - tp
    tn = np.sum(cm) - (tp + fp + fn)
    denom = tn + fp
    specificity_per_class = np.divide(
        tn,
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom != 0,
    )
    return float(np.mean(specificity_per_class))

def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    num_classes = int(y_prob.shape[1])
    class_labels = np.arange(num_classes)
    y_pred = np.argmax(y_prob, axis=1)
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "sensitivity_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "sensitivity_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "specificity_macro": _specificity_macro_from_confusion_matrix(cm),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_micro": f1_score(y_true, y_pred, average="micro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        # Keep log_loss well-defined even when a split/epoch misses some classes.
        "log_loss": log_loss(y_true, y_prob, labels=class_labels),
        "confusion_matrix": cm.tolist(),
    }

    classes = np.unique(y_true)
    y_true_bin = label_binarize(y_true, classes=classes)
    if y_true_bin.shape[1] == y_prob.shape[1]:
        metrics["roc_auc_ovr_macro"] = roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
        metrics["average_precision_macro"] = average_precision_score(y_true_bin, y_prob, average="macro")
    else:
        metrics["roc_auc_ovr_macro"] = np.nan
        metrics["average_precision_macro"] = np.nan

    return metrics

def classification_metrics_4class(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    nan_class_id: int = 3,
) -> Dict[str, Any]:
    """Compute metrics on a fixed 4-class label space [0, 1, 2, nan_class_id]."""
    nan_class_id = int(nan_class_id)
    if nan_class_id in {0, 1, 2}:
        raise ValueError(f"nan_class_id must not overlap with 0/1/2, got {nan_class_id}")
    if y_prob.ndim != 2 or y_prob.shape[1] != 4:
        raise ValueError(f"y_prob must have shape (N, 4), got {tuple(y_prob.shape)}")

    labels = [0, 1, 2, nan_class_id]
    y_pred = np.argmax(y_prob, axis=1)
    try:
        ll = log_loss(y_true, y_prob, labels=labels)
    except Exception:
        ll = np.nan
    cm =  confusion_matrix(y_true, y_pred, labels=labels)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "sensitivity_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "sensitivity_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "specificity_macro": _specificity_macro_from_confusion_matrix(cm),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_micro": f1_score(y_true, y_pred, average="micro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "log_loss": ll,
        "confusion_matrix": cm.tolist(),
    }

    y_true_bin = label_binarize(y_true, classes=labels)
    if y_true_bin.ndim == 1:
        y_true_bin = y_true_bin[:, None]
    if y_true_bin.shape[1] == y_prob.shape[1]:
        try:
            metrics["roc_auc_ovr_macro"] = roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr")
        except Exception:
            metrics["roc_auc_ovr_macro"] = np.nan
        try:
            metrics["average_precision_macro"] = average_precision_score(y_true_bin, y_prob, average="macro")
        except Exception:
            metrics["average_precision_macro"] = np.nan
    else:
        metrics["roc_auc_ovr_macro"] = np.nan
        metrics["average_precision_macro"] = np.nan

    return metrics


def classification_metrics_noprob(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    num_classes = int(y_pred.shape[1])
    class_labels = np.arange(num_classes)
    cm = confusion_matrix(y_true, y_pred, labels=class_labels)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "sensitivity_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "sensitivity_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "specificity_macro": _specificity_macro_from_confusion_matrix(cm),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_micro": f1_score(y_true, y_pred, average="micro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "log_loss": np.nan,
        "confusion_matrix": cm.tolist(),
        "roc_auc_ovr_macro": np.nan,
        "average_precision_macro": np.nan,
    }
    return metrics


def save_metrics(path: str, metrics: Dict[str, Any]) -> None:
    df_row = {}
    for k, v in metrics.items():
        df_row[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
    df = pd.DataFrame([df_row])
    df.to_csv(path, index=False)


def _cider_score_single_ref(predictions: List[str], references: List[str]) -> float:
    """
    CIDEr (Vedantam et al., 2015):
    - Measures similarity between generated and reference sentences with
      TF-IDF-weighted n-gram representations.
    - Originally designed for one candidate with multiple consensus references,
      but it can also be computed with a single reference here.
    - Uses the existing COCO caption implementation from pycocoevalcap.
    """
    from pycocoevalcap.cider.cider import Cider

    gts = {i: [str(references[i])] for i in range(len(predictions))}
    res = {i: [str(predictions[i])] for i in range(len(predictions))}
    score, _ = Cider().compute_score(gts, res)
    return float(score)


def _to_content(items: List[str]) -> List[str]:
    """
    Convert a list of JSON strings into a list of plain-text contents.

    For each element:
    1) Parse JSON.
    2) Read all values by key order.
    3) Convert values to text and concatenate as one string.

    Returns a list with the same length as input.
    """
    outputs: List[str] = []
    for item in items:
        text = ""
        try:
            payload = json.loads(str(item))
            if isinstance(payload, dict):
                parts: List[str] = []
                for value in payload.values():
                    if value is None:
                        continue
                    if isinstance(value, str):
                        value_text = value.strip()
                    elif isinstance(value, (dict, list)):
                        value_text = json.dumps(value, ensure_ascii=False)
                    else:
                        value_text = str(value)
                    if value_text:
                        parts.append(value_text)
                text = " ".join(parts).strip()
            else:
                text = str(payload).strip()
        except Exception:
            text = str(item).strip()
        outputs.append(text)
    return outputs


def _compose_r234_text(text: str) -> str:
    """
    Extract R2/R3/R4 fields from a JSON response string and return a canonical
    JSON string, equivalent to eval_nlg_metrics_single._compose_r234.
    Returns empty string if text is not valid JSON or any required field is missing.
    """
    try:
        obj = json.loads(text)
    except Exception:
        return ""
    if not isinstance(obj, dict):
        return ""
    r2 = str(obj.get("recent_longitudinal_change") or "").strip()
    r3 = str(obj.get("long_term_longitudinal_change") or "").strip()
    r4 = str(obj.get("risk_assessment_and_predicted_progression") or "").strip()
    # Compatibility aliases (same as eval_nlg_metrics_single)
    # if not r2:
    #     r2 = str(obj.get("recent_longitudinal_analysis") or "").strip()
    # if not r3:
    #     r3 = str(obj.get("long_term_longitudinal_analysis") or "").strip()
    # if not r3:
    #     r3 = str(obj.get("recent_longitudinal_analysis") or "").strip()
    # if not (r2 and r3 and r4):
    #     return ""
    payload = {
        "recent_longitudinal_change": r2,
        "long_term_longitudinal_change": r3,
        "risk_assessment_and_predicted_progression": r4,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


# def _nlg_worker_rouge(
#     predictions: List[str],
#     references: List[str],
#     lang: str = "en",
# ) -> Dict[str, float]:
#     _ = lang
#     out: Dict[str, float] = {"rougeL": float("nan")}
#     try:
#         import evaluate  # type: ignore
#
#         rouge_fn = evaluate.load("rouge")
#         rouge_result = rouge_fn.compute(
#             predictions=predictions,
#             references=references,
#         )
#         if "rougeL" in rouge_result:
#             out["rougeL"] = float(rouge_result["rougeL"])
#         if "rouge1" in rouge_result:
#             out["rouge1"] = float(rouge_result["rouge1"])
#         if "rouge2" in rouge_result:
#             out["rouge2"] = float(rouge_result["rouge2"])
#     except Exception:
#         pass
#     print(
#         f"[nlg_metrics.worker:rouge] "
#         f"rougeL={out.get('rougeL')} rouge1={out.get('rouge1', float('nan'))} "
#         f"rouge2={out.get('rouge2', float('nan'))}",
#         flush=True,
#     )
#     return out
def _nlg_worker_rouge(
    predictions: List[str],
    references: List[str],
    lang: str = "en",
) -> Dict[str, float]:
    _ = lang
    out: Dict[str, float] = {"rouge1": float("nan"), "rouge2": float("nan"),"rougeL": float("nan"),
    }
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        sums = {

            "rouge1": 0.0,
            "rouge2": 0.0,
            "rougeL": 0.0,
        }
        n = max(len(predictions), 1)
        for hyp, ref in zip(predictions, references):
            s = scorer.score(ref, hyp)
            sums["rouge1"] += s["rouge1"].fmeasure
            sums["rouge2"] += s["rouge2"].fmeasure
            sums["rougeL"] += s["rougeL"].fmeasure
        out = {k: float(v / n) for k, v in sums.items()}
    except Exception:
        pass
    print(
        f"[nlg_metrics.worker:rouge] "
        f"rougeL={out.get('rougeL')} rouge1_f1={out.get('rouge1', float('nan'))} "
        f"rouge2={out.get('rouge2', float('nan'))}",
        flush=True,
    )
    return out

def _nlg_worker_meteor(
    predictions: List[str],
    references: List[str],
    lang: str = "en",
) -> Dict[str, float]:
    _ = lang
    out: Dict[str, float] = {"meteor": float("nan")}
    # Backend A: evaluate (if available)
    try:
        import evaluate  # type: ignore

        meteor_metric = evaluate.load("meteor")
        v = meteor_metric.compute(predictions=predictions, references=references)
        if isinstance(v.get("meteor"), (int, float)):
            out["meteor"] = float(v["meteor"])
            print(f"[nlg_metrics.worker:meteor] meteor={out.get('meteor')}", flush=True)
            return out
    except Exception:
        pass
    print(f"[nlg_metrics.worker:meteor] meteor={out.get('meteor')}", flush=True)
    return out


# def _nlg_worker_bleu(
#     predictions: List[str],
#     references: List[str],
#     lang: str = "en",
# ) -> Dict[str, float]:
#     _ = lang
#     out: Dict[str, float] = {
#         "bleu": float("nan"),
#     }
#     try:
#         # import evaluate  # type: ignore
#         #
#         # bleu_fn = evaluate.load("bleu")
#         # # BLEU expects list-of-references per sample.
#         # bleu_result = bleu_fn.compute(
#         #     predictions=predictions,
#         #     references=[[str(r)] for r in references],
#         # )
#         out["bleu"] = float(bleu_result["bleu"])
#     except Exception:
#         pass
#     print(f"[nlg_metrics.worker:bleu] bleu={out.get('bleu')}", flush=True)
#     return out

def _nlg_worker_bleu(
    predictions: List[str],
    references: List[str],
    lang: str = "en",
) -> Dict[str, float]:
    _ = lang
    out: Dict[str, float] = {
        "bleu": float("nan"),
    }
    try:
        import sacrebleu
        bleu = sacrebleu.corpus_bleu(predictions, [references]).score
        out["bleu"] = float(bleu)
    except Exception:
        pass
    print(f"[nlg_metrics.worker:bleu] bleu={out.get('bleu')}", flush=True)
    return out

# def _nlg_worker_chrf(
#     predictions: List[str],
#     references: List[str],
#     lang: str = "en",
# ) -> Dict[str, float]:
#     _ = lang
#     out: Dict[str, float] = {
#         "chrf": float("nan"),
#     }
#     try:
#         import evaluate  # type: ignore
#
#         chrf_fn = evaluate.load("chrf")
#         chrf_result = chrf_fn.compute(
#             predictions=predictions,
#             references=[[str(r)] for r in references],
#         )
#
#         out["chrf"] = float(chrf_result["score"])
#     except Exception:
#         pass
#     print(f"[nlg_metrics.worker:chrf] chrf={out.get('chrf')}", flush=True)
#     return out
def _nlg_worker_chrf(
    predictions: List[str],
    references: List[str],
    lang: str = "en",
) -> Dict[str, float]:
    _ = lang
    out: Dict[str, float] = {
        "chrf": float("nan"),
    }
    try:
        import sacrebleu
        chrf = sacrebleu.corpus_chrf(predictions, [references]).score
        out["chrf"] = float(chrf)
    except Exception:
        pass
    print(f"[nlg_metrics.worker:chrf] chrf={out.get('chrf')}", flush=True)
    return out

# def _nlg_worker_ter(
#     predictions: List[str],
#     references: List[str],
#     lang: str = "en",
# ) -> Dict[str, float]:
#     _ = lang
#     out: Dict[str, float] = {
#         "ter": float("nan"),
#     }
#     try:
#         import evaluate  # type: ignore
#
#         ter_fn = evaluate.load("ter")
#         ter_result = ter_fn.compute(
#             predictions=predictions,
#             references=[[str(r)] for r in references],
#         )
#         out["ter"] = float(ter_result["score"])
#     except Exception:
#         pass
#     print(f"[nlg_metrics.worker:ter] ter={out.get('ter')}", flush=True)
#     return out

def _nlg_worker_ter(
    predictions: List[str],
    references: List[str],
    lang: str = "en",
) -> Dict[str, float]:
    _ = lang
    out: Dict[str, float] = {
        "ter": float("nan"),
    }
    try:
        import sacrebleu # type: ignore

        ter = sacrebleu.corpus_ter(predictions, [references]).score
        out["ter"] = float(ter)
    except Exception:
        pass
    print(f"[nlg_metrics.worker:ter] ter={out.get('ter')}", flush=True)
    return out


# def _nlg_worker_cider(
#     predictions: List[str],
#     references: List[str],
#     lang: str = "en",
# ) -> Dict[str, float]:
#     _ = lang
#     out: Dict[str, float] = {"cider": float("nan")}
#     try:
#         out["cider"] = _cider_score_single_ref(predictions, references)
#     except Exception:
#         pass
#     print(f"[nlg_metrics.worker:cider] cider={out.get('cider')}", flush=True)
#     return out


def _nlg_worker_bertscore(
    predictions: List[str],
    references: List[str],
    lang: str = "en",
    model_type: str = "bert-base-uncased",
    batch_size: int = 64,
) -> Dict[str, float]:
    _ = lang
    out: Dict[str, float] = {"bertscore": float("nan")}
    total = len(predictions)
    if total == 0:
        print(f"[nlg_metrics.worker:bertscore] bertscore={out.get('bertscore')}", flush=True)
        return out
    try:
        from bert_score import score as bert_score
    except Exception as e:
        print(f"[nlg_metrics.worker:bertscore] bert_score import failed: {e}", flush=True)
        print(f"[nlg_metrics.worker:bertscore] bertscore={out.get('bertscore')}", flush=True)
        return out
    p_sum = r_sum = f_sum = 0.0
    n = 0
    try:
        for i in range(0, total, batch_size):
            sub_preds = predictions[i: i + batch_size]
            sub_refs = references[i: i + batch_size]
            p, r, f1 = bert_score(
                sub_preds,
                sub_refs,
                lang="en",
                model_type=model_type,
                rescale_with_baseline=False,
                verbose=False,
            )
            p_sum += float(p.sum().item())
            r_sum += float(r.sum().item())
            f_sum += float(f1.sum().item())
            n += len(sub_preds)
    except Exception as e:
        print(f"[nlg_metrics.worker:bertscore] BERTScore runtime failed with model '{model_type}': {type(e).__name__}: {e}", flush=True)
        print("[nlg_metrics.worker:bertscore] Continuing without BERTScore. Install/fix transformers+bert-score in your active env.", flush=True)
        print(f"[nlg_metrics.worker:bertscore] bertscore={out.get('bertscore')}", flush=True)
        return out
    if n > 0:
        out = {"bertscore": f_sum / n}
    print(f"[nlg_metrics.worker:bertscore] bertscore={out.get('bertscore')}", flush=True)
    return out


def nlg_metrics(
    predictions: List[str],
    references: List[str],
    lang: str = "en",
) -> Dict[str, float]:
    """
    Compute common NLG metrics for the single-reference setting.

    - BLEU (Papineni et al., 2002):
      Literal overlap based on n-gram precision, commonly used for machine
      translation and text generation. SacreBLEU generally returns 0-100.

    - ROUGE-L (Lin, 2004):
      Longest-common-subsequence overlap, often used for summarization and
      biased toward recall. This function reports ROUGE-L F1 as one scalar.

    - METEOR (Banerjee and Lavie, 2005):
      More flexible unigram matching that can account for morphology and
      synonyms, making it more semantic than exact overlap.

    - CIDEr (Vedantam et al., 2015):
      TF-IDF-weighted n-gram similarity to human caption consensus; this is the
      single-reference variant.

    - BERTScore (Zhang et al., 2020):
      Semantic similarity using pretrained model embeddings with token-level
      alignment. This function returns mean F1 as one scalar.

    Additional metrics:
    - chrF: character-level matching from sacrebleu, generally 0-100.
    - TER: edit-distance-style translation error rate from sacrebleu; lower is better.
    """
    if len(predictions) != len(references):
        raise ValueError(f"predictions/references length mismatch: {len(predictions)} vs {len(references)}")

    # predictions = _to_content(predictions)
    # references = _to_content(references)
    metrics: Dict[str, float] = {
        "rouge1": float("nan"),
        "rouge2": float("nan"),
        "rougeL": float("nan"),
        "meteor": float("nan"),
        "bleu": float("nan"),
        # "cider": float("nan"),
        "bertscore": float("nan"),
        "chrf": float("nan"),
        # "ter": float("nan"),
    }

    # -------- ROUGE / METEOR / BLEU / CHRF / TER / CIDEr / BERTScore (process parallel) --------
    worker_fns = [
        _nlg_worker_rouge,
        _nlg_worker_meteor,
        _nlg_worker_bleu,
        _nlg_worker_chrf,
        # _nlg_worker_ter,
        # _nlg_worker_cider,
        _nlg_worker_bertscore,
    ]
    cpu_count = os.cpu_count() or 1
    default_workers = min(len(worker_fns), cpu_count)
    env_workers = os.environ.get("NLG_METRICS_WORKERS", "").strip()
    if env_workers:
        try:
            max_workers = max(1, min(len(worker_fns), int(env_workers)))
        except Exception:
            max_workers = default_workers
    else:
        max_workers = default_workers

    if max_workers <= 1:
        for fn in worker_fns:
            try:
                metrics.update(fn(predictions, references, lang))
            except Exception:
                pass
    else:
        parallel_failed = False
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures = [
                    executor.submit(fn, predictions, references, lang)
                    for fn in worker_fns
                ]
                for future in as_completed(futures):
                    try:
                        result = future.result()
                        if isinstance(result, dict):
                            metrics.update(result)
                    except Exception:
                        pass
        except Exception:
            parallel_failed = True

        if parallel_failed:
            for fn in worker_fns:
                try:
                    metrics.update(fn(predictions, references, lang))
                except Exception:
                    pass

    return metrics

def _extract_last_assistant_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            return str(msg.get("content", ""))
    return ""


def _parse_instruction_pattern_cli(value: str) -> List[str]:
    from mm_llm_cls.template.mmgrats_template import _parse_instruction_pattern

    return _parse_instruction_pattern(value)


def _load_gt_text_by_name(
    qa_results_path: str,
    instruction_pattern: str,
    instruction_path: str,
) -> Dict[str, str]:
    from mm_llm_cls.template.mmgrats_template import _filter_gt_response, _load_instruction_task

    pattern = _parse_instruction_pattern_cli(instruction_pattern)
    instruction_task = _load_instruction_task(instruction_path)
    strict_json = any(str(x).strip().lower() == "json_out" for x in pattern)

    out: Dict[str, str] = {}
    with Path(qa_results_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            name = str(sample.get("name", "")).strip()
            messages = sample.get("messages")
            if not name or not isinstance(messages, list):
                continue
            filtered = messages
            if pattern:
                filtered = _filter_gt_response(messages, pattern, instruction_task, strict_json=strict_json)
            out[name] = _extract_last_assistant_text(filtered)
    return out


def _safe_parse_list(value: Any) -> Optional[List[Any]]:
    if isinstance(value, list):
        return value
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = ast.literal_eval(text)
    except Exception:
        return None
    return parsed if isinstance(parsed, list) else None


def _load_gt_label_by_name_from_tab(data_tab_path: str) -> Dict[str, int]:
    df = pd.read_excel(data_tab_path)
    required = {"Name", "Label"}
    if not required.issubset(df.columns):
        raise ValueError(f"data_tab_path must contain columns {sorted(required)}, got {list(df.columns)}")

    out: Dict[str, int] = {}
    for _, row in df.iterrows():
        name = str(row["Name"]).strip()
        if not name:
            continue
        labels = _safe_parse_list(row.get("Label"))
        if labels is None or not labels:
            continue
        last = labels[-1]
        try:
            out[name] = int(last)
        except Exception:
            continue
    return out


def _extract_dx_label(text: str) -> int:
    mapping = {"NC": 0, "MCI": 1, "AD": 2}
    raw = str(text)
    m = re.search(
        r"""["']predicted_dx_visit_4["']\s*:\s*["']?\s*\b(NC|MCI|AD)\b\s*["']?""",
        raw,
        flags=re.IGNORECASE,
    )
    if m:
        return mapping.get(str(m.group(1)).upper(), 3)
    m = re.search(r"\b(NC|MCI|AD)\b", raw.strip().split("\n")[-1], flags=re.IGNORECASE)
    if m:
        return mapping.get(str(m.group(1)).upper(), 3)
    return 3


def _text_similarity_metrics(predictions: List[str], references: List[str]) -> Dict[str, float]:
    if len(predictions) != len(references):
        raise ValueError("predictions/references length mismatch")
    if not predictions:
        return {
            "text_sim_seqmatch_mean": np.nan,
            "text_sim_seqmatch_median": np.nan,
            "text_exact_match_rate": np.nan,
        }
    ratios = [SequenceMatcher(None, str(p), str(r)).ratio() for p, r in zip(predictions, references)]
    exact = [1.0 if str(p).strip() == str(r).strip() else 0.0 for p, r in zip(predictions, references)]
    return {
        "text_sim_seqmatch_mean": float(np.mean(ratios)),
        "text_sim_seqmatch_median": float(np.median(ratios)),
        "text_exact_match_rate": float(np.mean(exact)),
    }


def compute_metrics_from_files(
    infer_results_path: str,
    qa_results_path: str,
    data_tab_path: str,
    instruction_pattern: str = "[R1,R2,R3]",
    instruction_path: str = "data/instruction_task.json",
    output_csv_path: Optional[str] = None,
    lang: str = "en",
    compute_full_nlg: bool = True,
) -> Dict[str, Any]:
    infer_path = Path(infer_results_path)
    if not infer_path.exists():
        raise ValueError(f"infer_results_path does not exist: {infer_path}")
    if not Path(qa_results_path).exists():
        raise ValueError(f"qa_results_path does not exist: {qa_results_path}")
    if not Path(data_tab_path).exists():
        raise ValueError(f"data_tab_path does not exist: {data_tab_path}")

    gt_text_by_name = _load_gt_text_by_name(
        qa_results_path=qa_results_path,
        instruction_pattern=instruction_pattern,
        instruction_path=instruction_path,
    )
    gt_label_by_name = _load_gt_label_by_name_from_tab(data_tab_path)

    predictions: List[str] = []
    references: List[str] = []
    cls_prob_rows: List[List[float]] = []
    cls_y_true: List[int] = []
    cls_y_pred_from_text: List[int] = []

    with infer_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            name = str(row.get("name", "")).strip()
            if not name:
                continue
            pred_text = str(row.get("response", ""))
            gt_text = gt_text_by_name.get(name, "")
            if gt_text:
                predictions.append(pred_text)
                references.append(gt_text)

            if name not in gt_label_by_name:
                continue
            cls_y_true.append(int(gt_label_by_name[name]))
            cls_y_pred_from_text.append(_extract_dx_label(pred_text))
            cls_prob = row.get("cls_prob")
            if isinstance(cls_prob, list) and len(cls_prob) > 0:
                try:
                    cls_prob_rows.append([float(x) for x in cls_prob])
                except Exception:
                    pass

    metrics: Dict[str, Any] = {
        "infer_results_path": str(infer_path),
        "qa_results_path": str(Path(qa_results_path)),
        "data_tab_path": str(Path(data_tab_path)),
        "instruction_pattern": str(instruction_pattern),
        "num_text_samples": int(len(predictions)),
        "num_cls_samples": int(len(cls_y_true)),
    }

    metrics.update(_text_similarity_metrics(predictions, references))
    if compute_full_nlg and predictions:
        # Pre-process for NLG: extract R2/R3/R4 and canonicalize to JSON,
        # equivalent to eval_nlg_metrics_single._compose_r234.
        # Classification branch and _text_similarity_metrics are unaffected.
        nlg_preds_raw = [_compose_r234_text(p) for p in predictions]
        nlg_refs_raw = [_compose_r234_text(r) for r in references]
        nlg_preds = [p for p, r in zip(nlg_preds_raw, nlg_refs_raw) if p and r]
        nlg_refs = [r for p, r in zip(nlg_preds_raw, nlg_refs_raw) if p and r]
        metrics["num_nlg_samples"] = len(nlg_preds)
        if nlg_preds:
            metrics.update(nlg_metrics(nlg_preds, nlg_refs, lang=lang))

    if cls_y_true:
        y_true = np.asarray(cls_y_true, dtype=np.int64)
        prob_ok = bool(cls_prob_rows) and len(cls_prob_rows) == len(cls_y_true)
        if prob_ok:
            y_prob = np.asarray(cls_prob_rows, dtype=np.float32)
            if y_prob.ndim == 2 and y_prob.shape[1] >= 2:
                metrics.update(classification_metrics(y_true, y_prob))
            else:
                y_pred = np.asarray(cls_y_pred_from_text, dtype=np.int64)
                metrics.update(classification_metrics_noprob(y_true, y_pred))
        else:
            y_pred = np.asarray(cls_y_pred_from_text, dtype=np.int64)
            metrics.update(classification_metrics_noprob(y_true, y_pred))

    if output_csv_path is None:
        output_csv_path = str(infer_path.parent / "test_metric_from_files.csv")
    save_metrics(output_csv_path, metrics)
    return metrics


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute post-hoc text similarity and cls metrics from jsonl files.")
    parser.add_argument(
        "--infer_results_path",
        type=str,
        default="/xxx/infer_result.jsonl",
    )
    parser.add_argument(
        "--qa_results_path",
        type=str,
        default="/xxx/test_r234dx_democog.jsonl",
    )
    parser.add_argument(
        "--data_tab_path",
        type=str,
        default="/xxx/combine_clip_addSeg.xlsx",
    )
    parser.add_argument("--instruction_pattern", type=str, default="[json_out,R2,R3,R4]")
    parser.add_argument("--instruction_path", type=str, default="/xxx/instruction_task.json")
    parser.add_argument("--output_csv_path", type=str, default=None)
    parser.add_argument("--lang", type=str, default="en")
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    metrics = compute_metrics_from_files(
        infer_results_path=args.infer_results_path,
        qa_results_path=args.qa_results_path,
        data_tab_path=args.data_tab_path,
        instruction_pattern=args.instruction_pattern,
        instruction_path=args.instruction_path,
        output_csv_path=args.output_csv_path,
        lang=args.lang,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
