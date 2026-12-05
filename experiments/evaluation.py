from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class OpenSetMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    unknown_recall: float
    normal_false_positive_rate: float
    confusion: np.ndarray


def evaluate_open_set(
    true_labels: list[str],
    predicted_labels: list[str],
) -> OpenSetMetrics:
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true and predicted labels must have matching lengths")

    labels = sorted(set(true_labels).union(predicted_labels))
    confusion = confusion_matrix(true_labels, predicted_labels, labels=labels)

    if "unknown_anomaly" in true_labels:
        unknown_true = np.array([label == "unknown_anomaly" for label in true_labels])
        unknown_predicted = np.array([
            label == "unknown_anomaly" for label in predicted_labels
        ])
        unknown_recall = recall_score(
            unknown_true,
            unknown_predicted,
            zero_division=0,
        )
    else:
        unknown_recall = 0.0

    if "normal" in true_labels:
        normal_true = np.array([label == "normal" for label in true_labels])
        normal_predicted = np.array([
            label != "normal" for label in predicted_labels
        ])
        normal_false_positive_rate = float(
            np.logical_and(normal_true, normal_predicted).sum()
            / max(normal_true.sum(), 1)
        )
    else:
        normal_false_positive_rate = 0.0

    return OpenSetMetrics(
        accuracy=float(accuracy_score(true_labels, predicted_labels)),
        precision=float(precision_score(
            true_labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )),
        recall=float(recall_score(
            true_labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )),
        f1=float(f1_score(
            true_labels,
            predicted_labels,
            average="macro",
            zero_division=0,
        )),
        unknown_recall=float(unknown_recall),
        normal_false_positive_rate=normal_false_positive_rate,
        confusion=confusion,
    )
