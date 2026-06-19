import json
import os
from typing import Any, Dict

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


def classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    num_classes = int(y_prob.shape[1])
    class_labels = np.arange(num_classes)
    y_pred = np.argmax(y_prob, axis=1)
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "f1_micro": f1_score(y_true, y_pred, average="micro"),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "log_loss": log_loss(y_true, y_prob, labels=class_labels),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_labels).tolist(),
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


def save_metrics(path: str, metrics: Dict[str, Any]) -> None:
    df_row = {}
    for k, v in metrics.items():
        df_row[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
    df = pd.DataFrame([df_row])
    df.to_csv(path, index=False)
