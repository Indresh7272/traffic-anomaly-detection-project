from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from features.motion_features import MotionFeatureExtractor


@dataclass(frozen=True)
class TestTrackedObject:
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


def main() -> int:
    extractor = MotionFeatureExtractor(
        stopped_speed_threshold=2.0,
        history_frames=30,
    )

    all_rows = []
    for frame_index in range(10):
        x1 = 100.0 + frame_index * 10.0
        objects = [
            TestTrackedObject(
                track_id=1,
                x1=x1,
                y1=100.0,
                x2=x1 + 40.0,
                y2=160.0,
                confidence=0.9,
                class_id=2,
                class_name="car",
            )
        ]
        all_rows.extend(extractor.update(objects, frame_index, fps=10.0))

    final = all_rows[-1]
    trajectory = extractor.get_trajectory(track_id=1)

    print(
        f"Track 1: {len(trajectory)} trajectory points, "
        f"speed={final.speed_pixels:.2f} pixels/s, "
        f"acceleration={final.acceleration_pixels:.2f} pixels/s^2"
    )

    if len(trajectory) != 10:
        print("Feature test failed: trajectory length should be 10")
        return 1
    if abs(final.speed_pixels - 100.0) > 0.01:
        print("Feature test failed: unexpected constant-motion speed")
        return 1

    print("Motion feature verification passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
