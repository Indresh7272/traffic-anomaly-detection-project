from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class TrajectorySample:
    frame_index: int
    timestamp_seconds: float
    centroid_x: float
    centroid_y: float


def centroid_from_bbox(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def trajectory_displacement(samples: Iterable[TrajectorySample]) -> float:
    points = list(samples)
    if len(points) < 2:
        return 0.0
    return float(
        np.hypot(
            points[-1].centroid_x - points[0].centroid_x,
            points[-1].centroid_y - points[0].centroid_y,
        )
    )

