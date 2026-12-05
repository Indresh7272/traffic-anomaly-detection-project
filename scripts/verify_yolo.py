from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.object_detector import VehicleDetector


def open_and_process(video_path: Path, confidence: float) -> int:
    if not video_path.is_file():
        print(f"Video file not found: {video_path}")
        return 1

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        print(f"OpenCV could not open the video: {video_path}")
        return 1

    detector = VehicleDetector(confidence_threshold=confidence, device="cpu")
    frame_count = 0
    elapsed_seconds = 0.0

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        started = time.perf_counter()
        detections = detector.detect(frame)
        elapsed_seconds += time.perf_counter() - started
        frame_count += 1

        if frame_count == 1:
            print(f"First frame detections: {len(detections)}")
            for detection in detections:
                print(
                    f"{detection.class_name} "
                    f"confidence={detection.confidence:.3f} "
                    f"box=({detection.x1:.1f},{detection.y1:.1f},"
                    f"{detection.x2:.1f},{detection.y2:.1f})"
                )

    capture.release()
    fps = frame_count / elapsed_seconds if elapsed_seconds > 0 else 0.0
    print(f"Processed frames: {frame_count}")
    print(f"Inference FPS: {fps:.2f}")
    print(
        f"Average inference latency: "
        f"{elapsed_seconds / frame_count * 1000:.2f} ms"
        if frame_count
        else "Average inference latency: unavailable"
    )
    return 0


def load_only(confidence: float) -> int:
    detector = VehicleDetector(confidence_threshold=confidence, device="cpu")
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    print(f"YOLOv8n loaded successfully; synthetic-frame detections: {len(detections)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify CPU YOLOv8n vehicle detection")
    parser.add_argument("video", nargs="?", type=Path)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print("Device: cpu")

    if args.video is not None:
        return open_and_process(args.video, args.confidence)
    return load_only(args.confidence)


if __name__ == "__main__":
    raise SystemExit(main())
