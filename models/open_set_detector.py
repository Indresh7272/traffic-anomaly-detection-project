from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from models.anomaly_detector import NormalBehaviorDetector
from models.known_event_classifier import KnownEventClassifier


class EventDecision(str, Enum):
    NORMAL = "normal"
    KNOWN_ANOMALY = "known_anomaly"
    UNKNOWN_ANOMALY = "unknown_anomaly"


@dataclass(frozen=True)
class HybridDecision:
    decision: EventDecision
    anomaly_score: float
    known_label: str | None
    known_confidence: float


class HybridOpenSetDetector:
    """Combine Isolation Forest abnormality with RF confidence for open-set rejection."""

    def __init__(
        self,
        normal_detector: NormalBehaviorDetector,
        known_classifier: KnownEventClassifier,
        anomaly_threshold: float,
        confidence_threshold: float,
    ) -> None:
        if not np.isfinite(anomaly_threshold):
            raise ValueError("anomaly_threshold must be finite")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")

        self.normal_detector = normal_detector
        self.known_classifier = known_classifier
        self.anomaly_threshold = anomaly_threshold
        self.confidence_threshold = confidence_threshold

    def predict(self, features: np.ndarray) -> list[HybridDecision]:
        features_array = np.asarray(features, dtype=np.float64)
        if features_array.ndim != 2:
            raise ValueError("features must be a 2D array")

        anomaly_scores = self.normal_detector.anomaly_score(features_array)
        known_labels, known_confidence = self.known_classifier.predict(features_array)

        decisions: list[HybridDecision] = []
        for anomaly_score, label, confidence in zip(
            anomaly_scores,
            known_labels,
            known_confidence,
        ):
            if anomaly_score <= self.anomaly_threshold:
                decision = EventDecision.NORMAL
                selected_label = None
            elif confidence >= self.confidence_threshold:
                decision = EventDecision.KNOWN_ANOMALY
                selected_label = label
            else:
                decision = EventDecision.UNKNOWN_ANOMALY
                selected_label = None

            decisions.append(
                HybridDecision(
                    decision=decision,
                    anomaly_score=float(anomaly_score),
                    known_label=selected_label,
                    known_confidence=float(confidence),
                )
            )

        return decisions
