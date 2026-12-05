from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from ultralytics import YOLO


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


class VehicleDetector:
    """YOLOv8n vehicle detector for CPU-compatible traffic video processing."""

    VEHICLE_CLASS_NAMES = {
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
    }

    def __init__(
        self,
        model_path: str | Path = "yolov8n.pt",
        confidence_threshold: float = 0.25,
        device: str = "cpu",
    ) -> None:
        if not 0.0 < confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")

        self.model_path = str(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.model = YOLO(self.model_path)
        self.model.to(self.device)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []

        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )
        if not results:
            return []

        detections: list[Detection] = []
        names = results[0].names
        boxes = results[0].boxes
        if boxes is None:
            return detections

        for box in boxes:
            class_id = int(box.cls.item())
            class_name = names.get(class_id, str(class_id))
            if class_name not in self.VEHICLE_CLASS_NAMES:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(box.conf.item()),
                    class_id=class_id,
                    class_name=class_name,
                )
            )

        return detections
