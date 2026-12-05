from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.tracker import SORTTracker


@dataclass(frozen=True)
class TestDetection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


def main() -> int:
    tracker = SORTTracker(iou_threshold=0.3, max_missed_frames=3)

    track_ids = set()
    for frame_index in range(12):
        x1 = 100.0 + frame_index * 8.0
        detections = [
            TestDetection(
                x1=x1,
                y1=120.0,
                x2=x1 + 60.0,
                y2=180.0,
                confidence=0.9,
                class_id=2,
                class_name="car",
            )
        ]
        tracked = tracker.update(detections)
        track_ids.update(item.track_id for item in tracked)
        if frame_index in (0, 11):
            print(
                f"Frame {frame_index}: "
                f"track_ids={[item.track_id for item in tracked]} "
                f"boxes={[round(item.x1, 1) for item in tracked]}"
            )

    if track_ids != {1}:
        print(f"Tracking identity test failed: expected {{1}}, got {track_ids}")
        return 1

    tracked = tracker.update([])
    tracked = tracker.update([])
    tracked = tracker.update([])
    print("Tracking identity test passed: one persistent ID")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
