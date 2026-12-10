"""Shared evaluation helpers used by evaluate.py and the demo app."""

import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report

from src.config import CLASS_NAMES


def compute_confusion_matrix(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=[0, 1, 2])


def format_confusion_matrix(cm, title: str = "") -> str:
    df = pd.DataFrame(
        cm,
        index=[f"True {c}" for c in CLASS_NAMES],
        columns=[f"Pred {c}" for c in CLASS_NAMES],
    )
    header = f"\n{'=' * 60}\n{title}\n{'=' * 60}\n" if title else ""
    return header + df.to_string()


def per_class_recall(cm):
    """Recall for each class from a confusion matrix, safe against empty classes."""
    recalls = []
    for i in range(len(cm)):
        total = cm[i].sum()
        recalls.append(cm[i, i] / total if total > 0 else 0.0)
    return dict(zip(CLASS_NAMES, recalls))


def severe_recall(cm) -> float:
    return cm[2, 2] / cm[2].sum() if cm[2].sum() > 0 else 0.0


def full_report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES, zero_division=0)
