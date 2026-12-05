from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class TrackedObject:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


@dataclass
class _Track:
    track_id: int
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    hits: int = 1
    missed_frames: int = 0
    velocity_x: float = 0.0
    velocity_y: float = 0.0


def _iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])

    intersection_width = max(0.0, right - left)
    intersection_height = max(0.0, bottom - top)
    intersection = intersection_width * intersection_height
    if intersection <= 0.0:
        return 0.0

    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _centroid(
    bbox: tuple[float, float, float, float],
) -> tuple[float, float]:
    return (
        (bbox[0] + bbox[2]) / 2.0,
        (bbox[1] + bbox[3]) / 2.0,
    )


class SORTTracker:
    """Lightweight SORT-style IoU tracker for vehicle detections."""

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 15,
    ) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if max_missed_frames < 1:
            raise ValueError("max_missed_frames must be at least 1")

        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._tracks: list[_Track] = []
        self._next_track_id = 1

    def update(self, detections: Iterable[object]) -> list[TrackedObject]:
        detection_list = list(detections)

        predicted = []
        for track in self._tracks:
            x1, y1, x2, y2 = track.bbox
            predicted.append(
                (
                    x1 + track.velocity_x,
                    y1 + track.velocity_y,
                    x2 + track.velocity_x,
                    y2 + track.velocity_y,
                )
            )

        unmatched_track_indexes = set(range(len(self._tracks)))
        unmatched_detection_indexes = set(range(len(detection_list)))
        matches: list[tuple[int, int]] = []

        candidate_matches = []
        for track_index, track_bbox in enumerate(predicted):
            for detection_index, detection in enumerate(detection_list):
                detection_bbox = (
                    detection.x1,
                    detection.y1,
                    detection.x2,
                    detection.y2,
                )
                score = _iou(track_bbox, detection_bbox)
                if score >= self.iou_threshold:
                    candidate_matches.append((score, track_index, detection_index))

        for _, track_index, detection_index in sorted(
            candidate_matches,
            key=lambda match: match[0],
            reverse=True,
        ):
            if (
                track_index not in unmatched_track_indexes
                or detection_index not in unmatched_detection_indexes
            ):
                continue

            matches.append((track_index, detection_index))
            unmatched_track_indexes.remove(track_index)
            unmatched_detection_indexes.remove(detection_index)

        for track_index, detection_index in matches:
            detection = detection_list[detection_index]
            track = self._tracks[track_index]
            old_centroid = _centroid(track.bbox)
            new_bbox = (
                detection.x1,
                detection.y1,
                detection.x2,
                detection.y2,
            )
            new_centroid = _centroid(new_bbox)
            track.velocity_x = new_centroid[0] - old_centroid[0]
            track.velocity_y = new_centroid[1] - old_centroid[1]
            track.bbox = new_bbox
            track.confidence = detection.confidence
            track.class_id = detection.class_id
            track.class_name = detection.class_name
            track.hits += 1
            track.missed_frames = 0

        for detection_index in unmatched_detection_indexes:
            detection = detection_list[detection_index]
            self._tracks.append(
                _Track(
                    track_id=self._next_track_id,
                    bbox=(detection.x1, detection.y1, detection.x2, detection.y2),
                    confidence=detection.confidence,
                    class_id=detection.class_id,
                    class_name=detection.class_name,
                )
            )
            self._next_track_id += 1

        for track_index in unmatched_track_indexes:
            self._tracks[track_index].missed_frames += 1

        self._tracks = [
            track
            for track in self._tracks
            if track.missed_frames <= self.max_missed_frames
        ]

        tracked_objects = []
        for track in self._tracks:
            if track.hits < 1:
                continue
            x1, y1, x2, y2 = track.bbox
            tracked_objects.append(
                TrackedObject(
                    track_id=track.track_id,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    confidence=track.confidence,
                    class_id=track.class_id,
                    class_name=track.class_name,
                )
            )

        return tracked_objects
