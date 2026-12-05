from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.anomaly_detector import NormalBehaviorDetector
from models.known_event_classifier import KnownEventClassifier
from models.open_set_detector import EventDecision, HybridOpenSetDetector


def main() -> int:
    rng = np.random.default_rng(42)

    normal = rng.normal(loc=[100.0, 0.0, 0.0], scale=[15.0, 80.0, 0.2], size=(300, 3))
    normal = np.clip(normal, a_min=[0.0, -500.0, -3.14], a_max=[500.0, 500.0, 3.14])

    lane_change = rng.normal(loc=[180.0, 350.0, 1.4], scale=[20.0, 50.0, 0.3], size=(100, 3))
    cargo_falling = rng.normal(loc=[60.0, -300.0, 2.8], scale=[12.0, 40.0, 0.2], size=(100, 3))

    known_features = np.vstack([lane_change, cargo_falling])
    known_labels = np.array(
        ["unsafe_lane_change"] * len(lane_change)
        + ["cargo_falling"] * len(cargo_falling)
    )

    normal_detector = NormalBehaviorDetector(contamination=0.05, random_state=42)
    normal_detector.fit(normal)

    classifier = KnownEventClassifier(
        class_names=["cargo_falling", "unsafe_lane_change"],
        random_state=42,
    )
    classifier.fit(known_features, known_labels)

    validation_features = np.vstack([
        rng.normal(loc=[100.0, 0.0, 0.0], scale=[15.0, 80.0, 0.2], size=(30, 3)),
        rng.normal(loc=[180.0, 350.0, 1.4], scale=[20.0, 50.0, 0.3], size=(20, 3)),
        rng.normal(loc=[60.0, -300.0, 2.8], scale=[12.0, 40.0, 0.2], size=(20, 3)),
    ])

    validation_scores = normal_detector.anomaly_score(validation_features)
    anomaly_threshold = float(np.quantile(validation_scores[:30], 0.95))

    detector = HybridOpenSetDetector(
        normal_detector=normal_detector,
        known_classifier=classifier,
        anomaly_threshold=anomaly_threshold,
        confidence_threshold=0.60,
    )

    normal_check = detector.predict(validation_features[:30])
    known_check = detector.predict(validation_features[30:])
    unknown_candidate = rng.normal(
        loc=[400.0, 700.0, -3.0],
        scale=[10.0, 30.0, 0.1],
        size=(20, 3),
    )
    unknown_check = detector.predict(unknown_candidate)

    counts = {
        name: sum(item.decision == name for item in [*normal_check, *known_check, *unknown_check])
        for name in EventDecision
    }

    print(f"Anomaly threshold: {anomaly_threshold:.4f}")
    print(f"Normal candidates classified: {counts[EventDecision.NORMAL]}")
    print(f"Known anomaly candidates classified: {counts[EventDecision.KNOWN_ANOMALY]}")
    print(f"Unknown candidates classified: {counts[EventDecision.UNKNOWN_ANOMALY]}")

    if not detector.predict(normal_check_features := np.array([[100.0, 0.0, 0.0]])):
        print("Hybrid model verification failed")
        return 1

    del normal_check_features
    print("Synthetic hybrid model verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
