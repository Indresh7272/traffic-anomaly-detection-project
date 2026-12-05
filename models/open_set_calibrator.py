from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from models.anomaly_detector import NormalBehaviorDetector
from models.known_event_classifier import KnownEventClassifier


@dataclass(frozen=True)
class OpenSetThresholds:
    anomaly_threshold: float
    confidence_threshold: float


class OpenSetCalibrator:
    """Calibrate rejection thresholds only on normal and known validation data."""

    def __init__(
        self,
        normal_detector: NormalBehaviorDetector,
        known_classifier: KnownEventClassifier,
        normal_fpr_target: float = 0.05,
    ) -> None:
        if not 0.0 < normal_fpr_target < 1.0:
            raise ValueError("normal_fpr_target must be between 0 and 1")
        self.normal_detector = normal_detector
        self.known_classifier = known_classifier
        self.normal_fpr_target = normal_fpr_target

    def calibrate(
        self,
        normal_validation_features: np.ndarray,
        known_validation_features: np.ndarray,
        known_validation_labels: np.ndarray,
    ) -> OpenSetThresholds:
        normal_features = np.asarray(normal_validation_features, dtype=np.float64)
        known_features = np.asarray(known_validation_features, dtype=np.float64)

        if normal_features.ndim != 2 or known_features.ndim != 2:
            raise ValueError("validation features must be 2D arrays")
        if known_features.shape[0] != np.asarray(known_validation_labels).shape[0]:
            raise ValueError("known validation features and labels must have matching lengths")

        normal_scores = self.normal_detector.anomaly_score(normal_features)
        anomaly_threshold = float(
            np.quantile(normal_scores, 1.0 - self.normal_fpr_target)
        )

        _, known_confidence = self.known_classifier.predict(known_features)
        if known_confidence.size == 0:
            raise ValueError("known validation data cannot be empty")

        confidence_threshold = float(
            np.quantile(known_confidence, 0.05)
        )
        return OpenSetThresholds(
            anomaly_threshold=anomaly_threshold,
            confidence_threshold=confidence_threshold,
        )
