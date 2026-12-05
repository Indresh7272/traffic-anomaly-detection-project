from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def verify_video(video_path: Path | None = None) -> tuple[bool, str]:
    if video_path is not None:
        if not video_path.is_file():
            return False, f"Video file not found: {video_path}"

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            return False, f"OpenCV could not open the video: {video_path}"

        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            return False, f"OpenCV opened the video but could not read a frame: {video_path}"

        return True, (
            f"Read video: {video_path} | "
            f"frame={frame.shape[1]}x{frame.shape[0]} | "
            f"codec BGR={frame.shape[2] == 3}"
        )

    with tempfile.TemporaryDirectory() as temporary_directory:
        test_video = Path(temporary_directory) / "opencv_phase1_test.avi"
        writer = cv2.VideoWriter(
            str(test_video),
            cv2.VideoWriter_fourcc(*"MJPG"),
            10.0,
            (320, 240),
        )
        if not writer.isOpened():
            return False, "OpenCV could not create a verification video"

        for index in range(10):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                f"frame {index}",
                (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            writer.write(frame)
        writer.release()

        return verify_video(test_video)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify OpenCV video read/write support")
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        help="Optional existing video file to open and read",
    )
    args = parser.parse_args()

    success, message = verify_video(args.video)
    print(message)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
