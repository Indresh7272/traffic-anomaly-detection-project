from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class TrajectoryPoint:
    frame_index: int
    timestamp_seconds: float
    centroid_x: float
    centroid_y: float


@dataclass(frozen=True)
class MotionFeatureRow:
    track_id: int
    frame_index: int
    timestamp_seconds: float
    centroid_x: float
    centroid_y: float
    speed_pixels: float
    acceleration_pixels: float
    direction_radians: float
    stopped: bool
    near_vehicle_distance: float | None


class MotionFeatureExtractor:
    """Extract frame-level motion features from tracked object trajectories."""

    def __init__(
        self,
        stopped_speed_threshold: float = 2.0,
        history_frames: int = 30,
    ) -> None:
        if stopped_speed_threshold < 0:
            raise ValueError("stopped_speed_threshold cannot be negative")
        if history_frames < 2:
            raise ValueError("history_frames must be at least 2")

        self.stopped_speed_threshold = stopped_speed_threshold
        self.history_frames = history_frames
        self._trajectories: dict[int, deque[TrajectoryPoint]] = defaultdict(
            lambda: deque(maxlen=history_frames)
        )
        self._speeds: dict[int, deque[float]] = defaultdict(
            lambda: deque(maxlen=history_frames)
        )

    def update(
        self,
        tracked_objects: Iterable[object],
        frame_index: int,
        fps: float,
    ) -> list[MotionFeatureRow]:
        if fps <= 0:
            raise ValueError("fps must be positive")

        objects = list(tracked_objects)
        timestamp_seconds = frame_index / fps
        centroids: dict[int, tuple[float, float]] = {}

        for obj in objects:
            centroid_x = (obj.x1 + obj.x2) / 2.0
            centroid_y = (obj.y1 + obj.y2) / 2.0
            centroids[obj.track_id] = (centroid_x, centroid_y)
            self._trajectories[obj.track_id].append(
                TrajectoryPoint(
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    centroid_x=centroid_x,
                    centroid_y=centroid_y,
                )
            )

        rows: list[MotionFeatureRow] = []
        for obj in objects:
            trajectory = self._trajectories[obj.track_id]
            current = trajectory[-1]

            if len(trajectory) >= 2:
                previous = trajectory[-2]
                elapsed = max(
                    (current.timestamp_seconds - previous.timestamp_seconds),
                    1.0 / fps,
                )
                dx = current.centroid_x - previous.centroid_x
                dy = current.centroid_y - previous.centroid_y
                speed = float(np.hypot(dx, dy) / elapsed)
                direction = float(np.arctan2(dy, dx))
            else:
                dx = dy = 0.0
                speed = 0.0
                direction = 0.0

            previous_speed = (
                self._speeds[obj.track_id][-1]
                if self._speeds[obj.track_id]
                else speed
            )
            acceleration = float(
                (speed - previous_speed) * fps
            )
            self._speeds[obj.track_id].append(speed)

            distances = []
            current_centroid = centroids[obj.track_id]
            for other_id, other_centroid in centroids.items():
                if other_id == obj.track_id:
                    continue
                distances.append(
                    float(np.hypot(
                        current_centroid[0] - other_centroid[0],
                        current_centroid[1] - other_centroid[1],
                    ))
                )

            rows.append(
                MotionFeatureRow(
                    track_id=obj.track_id,
                    frame_index=frame_index,
                    timestamp_seconds=timestamp_seconds,
                    centroid_x=current.centroid_x,
                    centroid_y=current.centroid_y,
                    speed_pixels=speed,
                    acceleration_pixels=acceleration,
                    direction_radians=direction,
                    stopped=speed < self.stopped_speed_threshold,
                    near_vehicle_distance=min(distances) if distances else None,
                )
            )

        return rows

    def get_trajectory(self, track_id: int) -> list[TrajectoryPoint]:
        return list(self._trajectories.get(track_id, []))
