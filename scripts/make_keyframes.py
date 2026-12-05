from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


VIDEOS = [
    Path(r"C:\Users\INDRESH\Downloads\Car_changes_lanes_in_traffic_6964314e.mp4"),
    Path(r"C:\Users\INDRESH\Downloads\Motorcycles_colliding_on_urban_road_5ee4fc83.mp4"),
    Path(r"C:\Users\INDRESH\Downloads\Truck_dropping_packages_on_road_a309ca46.mp4"),
]


def main() -> int:
    output_directory = Path("outputs") / "keyframes"
    output_directory.mkdir(parents=True, exist_ok=True)

    for video_path in VIDEOS:
        capture = cv2.VideoCapture(str(video_path))
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if fps else 0.0
        timestamps = np.linspace(0.0, max(duration - 0.1, 0.0), 12)

        frames = []
        for timestamp in timestamps:
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp * 1000.0))
            ok, frame = capture.read()
            if not ok:
                continue
            frame = cv2.resize(frame, (320, 180))
            cv2.putText(
                frame,
                f"{timestamp:.1f}s",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )
            frames.append(frame)
        capture.release()

        rows = [
            np.hstack(frames[index:index + 4])
            for index in range(0, len(frames), 4)
        ]
        if rows:
            sheet = np.vstack(rows)
            output = output_directory / f"{video_path.stem}.jpg"
            cv2.imwrite(str(output), sheet)
            print(output)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
