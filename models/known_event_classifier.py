from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class KnownEventClassifier:
    """Classify only known anomaly categories supported by training data."""

    def __init__(
        self,
        class_names: list[str],
        n_estimators: int = 300,
        random_state: int = 42,
    ) -> None:
        if len(class_names) != len(set(class_names)):
            raise ValueError("class_names must be unique")
        if not class_names:
            raise ValueError("class_names cannot be empty")

        self.class_names = list(class_names)
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=random_state,
        )
        self._fitted = False

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "KnownEventClassifier":
        features_array = self._validate_features(features)
        labels_array = np.asarray(labels)
        if labels_array.ndim != 1 or labels_array.shape[0] != features_array.shape[0]:
            raise ValueError("labels must be a 1D array matching features")

        encoded = np.array([
            self.class_names.index(str(label))
            for label in labels_array
        ])
        self.model.fit(features_array, encoded)
        self._fitted = True
        return self

    def predict(self, features: np.ndarray) -> tuple[list[str], np.ndarray]:
        if not self._fitted:
            raise RuntimeError("KnownEventClassifier must be fitted before prediction")

        features_array = self._validate_features(features)
        encoded = self.model.predict(features_array)
        probabilities = self.model.predict_proba(features_array)
        names = [self.class_names[index] for index in encoded]

        confidence = np.array([
            probability[index]
            for probability, index in zip(probabilities, encoded)
        ])
        return names, confidence

    @staticmethod
    def _validate_features(features: np.ndarray) -> np.ndarray:
        array = np.asarray(features, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("features must be a non-empty 2D array")
        if not np.isfinite(array).all():
            raise ValueError("features cannot contain NaN or infinite values")
        return array

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"class_names": self.class_names, "model": self.model},
            destination,
        )

    def load(self, path: str | Path) -> "KnownEventClassifier":
        payload = joblib.load(Path(path))
        self.class_names = payload["class_names"]
        self.model = payload["model"]
        self._fitted = True
        return self
