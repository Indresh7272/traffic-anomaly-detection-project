from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.evaluation import evaluate_open_set
from models.anomaly_detector import NormalBehaviorDetector
from models.known_event_classifier import KnownEventClassifier
from models.open_set_calibrator import OpenSetCalibrator
from models.open_set_detector import HybridOpenSetDetector


def main() -> int:
    rng = np.random.default_rng(123)

    normal_train = rng.normal(
        loc=[100.0, 0.0, 0.0],
        scale=[12.0, 50.0, 0.15],
        size=(400, 3),
    )
    cargo_train = rng.normal(
        loc=[65.0, -280.0, 2.7],
        scale=[12.0, 35.0, 0.18],
        size=(120, 3),
    )
    lane_train = rng.normal(
        loc=[175.0, 320.0, 1.35],
        scale=[18.0, 45.0, 0.25],
        size=(120, 3),
    )

    known_features = np.vstack([cargo_train, lane_train])
    known_labels = np.array(
        ["cargo_falling"] * len(cargo_train)
        + ["unsafe_lane_change"] * len(lane_train)
    )

    normal_detector = NormalBehaviorDetector(contamination=0.05, random_state=123)
    normal_detector.fit(normal_train)

    known_classifier = KnownEventClassifier(
        class_names=["cargo_falling", "unsafe_lane_change"],
        random_state=123,
    )
    known_classifier.fit(known_features, known_labels)

    normal_validation = rng.normal(
        loc=[100.0, 0.0, 0.0],
        scale=[12.0, 50.0, 0.15],
        size=(100, 3),
    )
    known_validation = np.vstack([
        rng.normal(
            loc=[65.0, -280.0, 2.7],
            scale=[12.0, 35.0, 0.18],
            size=(50, 3),
        ),
        rng.normal(
            loc=[175.0, 320.0, 1.35],
            scale=[18.0, 45.0, 0.25],
            size=(50, 3),
        ),
    ])
    known_validation_labels = np.array(
        ["cargo_falling"] * 50 + ["unsafe_lane_change"] * 50
    )

    calibrator = OpenSetCalibrator(
        normal_detector,
        known_classifier,
        normal_fpr_target=0.05,
    )
    thresholds = calibrator.calibrate(
        normal_validation,
        known_validation,
        known_validation_labels,
    )

    detector = HybridOpenSetDetector(
        normal_detector=normal_detector,
        known_classifier=known_classifier,
        anomaly_threshold=thresholds.anomaly_threshold,
        confidence_threshold=thresholds.confidence_threshold,
    )

    held_out_collision = rng.normal(
        loc=[420.0, -650.0, -2.8],
        scale=[25.0, 60.0, 0.25],
        size=(100, 3),
    )
    normal_test = rng.normal(
        loc=[100.0, 0.0, 0.0],
        scale=[12.0, 50.0, 0.15],
        size=(100, 3),
    )
    known_test = rng.normal(
        loc=[175.0, 320.0, 1.35],
        scale=[18.0, 45.0, 0.25],
        size=(50, 3),
    )

    held_out_decisions = detector.predict(held_out_collision)
    normal_decisions = detector.predict(normal_test)
    known_decisions = detector.predict(known_test)

    true_labels = (
        ["unknown_anomaly"] * len(held_out_decisions)
        + ["normal"] * len(normal_decisions)
        + ["known_anomaly"] * len(known_decisions)
    )
    predicted_labels = [
        decision.decision.value
        for decision in [*held_out_decisions, *normal_decisions, *known_decisions]
    ]

    metrics = evaluate_open_set(true_labels, predicted_labels)
    print(f"Anomaly threshold: {thresholds.anomaly_threshold:.4f}")
    print(f"Confidence threshold: {thresholds.confidence_threshold:.4f}")
    print(f"Held-out unknown recall: {metrics.unknown_recall:.4f}")
    print(f"Normal false-positive rate: {metrics.normal_false_positive_rate:.4f}")
    print(f"Macro F1: {metrics.f1:.4f}")
    print(f"Confusion labels: unknown_anomaly, normal, known_anomaly")
    print(metrics.confusion)

    if metrics.unknown_recall <= 0.0:
        print("Open-set verification failed: held-out category was not rejected")
        return 1

    print("Held-out open-set verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
