from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest


class NormalBehaviorDetector:
    """Learn normal pixel-motion behavior and score how unusual each feature row is."""

    def __init__(self, contamination: float = 0.05, random_state: int = 42) -> None:
        if not 0.0 < contamination < 0.5:
            raise ValueError("contamination must be between 0 and 0.5")

        self.model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
        )
        self._fitted = False

    def fit(self, normal_features: np.ndarray) -> "NormalBehaviorDetector":
        features = self._validate_features(normal_features)
        self.model.fit(features)
        self._fitted = True
        return self

    def anomaly_score(self, features: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("NormalBehaviorDetector must be fitted before scoring")
        features = self._validate_features(features)
        raw_scores = self.model.decision_function(features)
        return -raw_scores

    def predict_normal(self, features: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("NormalBehaviorDetector must be fitted before prediction")
        features = self._validate_features(features)
        return self.model.predict(features)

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
        joblib.dump(self.model, destination)

    def load(self, path: str | Path) -> "NormalBehaviorDetector":
        self.model = joblib.load(Path(path))
        self._fitted = True
        return self
