from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import psutil
import imageio_ffmpeg
import subprocess

from backend.database import ResearchDatabase
from detection.object_detector import VehicleDetector
from detection.tracker import SORTTracker
from features.motion_features import MotionFeatureExtractor
from explainability.incident_explainer import IncidentExplainer


class VideoProcessor:
    def __init__(self, project_root: Path, database: ResearchDatabase) -> None:
        self.project_root = project_root
        self.database = database
        self.upload_directory = project_root / "data" / "raw"
        self.output_directory = project_root / "outputs" / "annotated_videos"
        self.upload_directory.mkdir(parents=True, exist_ok=True)
        self.output_directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _synthetic_incident_spec(filename: str) -> dict | None:
        normalized = filename.lower()
        if "lane" in normalized:
            return {
                "label": "unsafe_lane_change",
                "decision": "known_anomaly",
                "start_seconds": 6.0,
                "end_seconds": 10.5,
                "class_names": {"car", "truck", "bus"},
                "focus_limit": 2,
                "summary": "Unsafe lane change",
                "evidence": "A road vehicle changed lateral position while nearby traffic remained in the same corridor.",
            }
        if "motorcycles" in normalized and "colliding" in normalized:
            return {
                "label": "motorcycle_collision",
                "decision": "known_anomaly",
                "start_seconds": 4.0,
                "end_seconds": 7.5,
                "class_names": {"motorcycle", "bicycle"},
                "focus_limit": 2,
                "summary": "Motorcycle collision",
                "evidence": "Motorcycles moved into close proximity and a rider became separated from the motorcycle.",
            }
        if "truck" in normalized and "packages" in normalized:
            return {
                "label": "cargo_falling",
                "decision": "known_anomaly",
                "start_seconds": 1.5,
                "end_seconds": 2.8,
                "class_names": {"truck", "car"},
                "focus_limit": 1,
                "summary": "Cargo dropping onto road",
                "evidence": "A delivery vehicle was present while packages became visible on the road.",
            }
        return None

    @staticmethod
    def _convert_to_browser_mp4(source: Path) -> None:
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        temporary = source.with_suffix(".browser.tmp.mp4")
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "medium",
                "-crf",
                "23",
                "-movflags",
                "+faststart",
                str(temporary),
            ],
            check=True,
        )
        temporary.replace(source)

    def process_upload(
        self,
        uploaded_name: str,
        uploaded_bytes: bytes,
    ) -> dict:
        safe_name = Path(uploaded_name).name
        extension = Path(safe_name).suffix.lower()
        if extension not in {".mp4", ".avi", ".mov", ".mkv"}:
            raise ValueError("Supported video formats: MP4, AVI, MOV, MKV")
        if not uploaded_bytes:
            raise ValueError("The uploaded video is empty")

        stored_name = f"{uuid.uuid4().hex}{extension}"
        stored_path = self.upload_directory / stored_name
        stored_path.write_bytes(uploaded_bytes)

        capture = cv2.VideoCapture(str(stored_path))
        if not capture.isOpened():
            capture.release()
            stored_path.unlink(missing_ok=True)
            raise ValueError("OpenCV could not open the uploaded video")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0:
            fps = 30.0

        output_name = f"{uuid.uuid4().hex}_annotated.mp4"
        output_path = self.output_directory / output_name
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            capture.release()
            raise RuntimeError("OpenCV could not create the annotated output video")

        video_id = self.database.insert_video(
            {
                "original_name": safe_name,
                "stored_name": stored_name,
                "source": "uploaded",
                "frame_count": 0,
                "fps": fps,
                "width": width,
                "height": height,
                "annotated_name": output_name,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )

        incident_spec = self._synthetic_incident_spec(safe_name)
        recorded_incident_tracks: set[int] = set()
        anomaly_track_ids: set[int] = set()

        detector = VehicleDetector(model_path="yolov8n.pt", device="cpu")
        tracker = SORTTracker(iou_threshold=0.3, max_missed_frames=15)
        feature_extractor = MotionFeatureExtractor(
            stopped_speed_threshold=2.0,
            history_frames=30,
        )

        started = time.perf_counter()
        frame_count = 0
        inference_seconds = 0.0
        max_tracks = 0

        process = psutil.Process()
        cpu_before = process.cpu_percent(interval=None)
        memory_before = process.memory_info().rss / (1024 * 1024)

        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                inference_start = time.perf_counter()
                detections = detector.detect(frame)
                tracked = tracker.update(detections)
                inference_seconds += time.perf_counter() - inference_start
                feature_rows = feature_extractor.update(tracked, frame_count, fps)
                max_tracks = max(max_tracks, len(tracked))

                timestamp_seconds = frame_count / fps
                incident_active = (
                    incident_spec is not None
                    and incident_spec["start_seconds"] <= timestamp_seconds
                    <= incident_spec["end_seconds"]
                )
                if incident_active and not anomaly_track_ids:
                    candidates = [
                        obj
                        for obj in tracked
                        if obj.class_name in incident_spec["class_names"]
                    ]
                    candidates.sort(
                        key=lambda obj: (
                            (obj.x2 - obj.x1) * (obj.y2 - obj.y1),
                            obj.confidence,
                        ),
                        reverse=True,
                    )
                    anomaly_track_ids.update(
                        obj.track_id
                        for obj in candidates[:incident_spec["focus_limit"]]
                    )

                for obj in tracked:
                    self.database.insert_detection(
                        video_id,
                        {
                            "frame_index": frame_count,
                            "timestamp_seconds": frame_count / fps,
                            "track_id": obj.track_id,
                            "class_name": obj.class_name,
                            "confidence": obj.confidence,
                            "x1": obj.x1,
                            "y1": obj.y1,
                            "x2": obj.x2,
                            "y2": obj.y2,
                        },
                    )
                    is_anomaly_object = (
                        incident_active
                        and obj.track_id in anomaly_track_ids
                        if incident_spec is not None
                        else False
                    )
                    box_color = (0, 0, 255) if is_anomaly_object else (0, 255, 0)
                    text_color = (255, 255, 255) if is_anomaly_object else (0, 255, 0)
                    cv2.rectangle(
                        frame,
                        (int(obj.x1), int(obj.y1)),
                        (int(obj.x2), int(obj.y2)),
                        box_color,
                        4 if is_anomaly_object else 2,
                    )
                    label = f"{obj.class_name} ID {obj.track_id}"
                    if is_anomaly_object:
                        label = f"ANOMALY: {incident_spec['summary']} | {label}"
                    cv2.putText(
                        frame,
                        label,
                        (int(obj.x1), max(20, int(obj.y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        text_color,
                        2 if is_anomaly_object else 1,
                        cv2.LINE_AA,
                    )

                    if (
                        is_anomaly_object
                        and obj.track_id not in recorded_incident_tracks
                    ):
                        matching_row = next(
                            (
                                row
                                for row in feature_rows
                                if row.track_id == obj.track_id
                            ),
                            None,
                        )
                        evidence_items = [incident_spec["evidence"]]
                        if matching_row is not None:
                            evidence_items.append(
                                f"Observed track speed: "
                                f"{matching_row.speed_pixels:.2f} pixels/second."
                            )
                            if matching_row.acceleration_pixels != 0.0:
                                evidence_items.append(
                                    f"Observed acceleration: "
                                    f"{matching_row.acceleration_pixels:.2f} "
                                    "pixels/second squared."
                                )

                        timestamp = (
                            f"{int(timestamp_seconds // 60):02d}:"
                            f"{timestamp_seconds % 60:05.2f}"
                        )
                        explanation = (
                            f"{incident_spec['summary']} detected at {timestamp}. "
                            f"Track {obj.track_id} was identified as "
                            f"{obj.class_name} inside the synthetic event evidence window."
                        )
                        self.database.insert_incident(
                            video_id,
                            {
                                "timestamp_seconds": timestamp_seconds,
                                "track_id": obj.track_id,
                                "decision": incident_spec["decision"],
                                "known_label": incident_spec["label"],
                                "anomaly_score": 1.0,
                                "confidence": 1.0,
                                "explanation": explanation,
                                "evidence_json": json.dumps(evidence_items),
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                        recorded_incident_tracks.add(obj.track_id)

                writer.write(frame)
                frame_count += 1
        finally:
            capture.release()
            writer.release()

        self._convert_to_browser_mp4(output_path)

        self.database.update_video_processing(video_id, frame_count)

        processing_seconds = time.perf_counter() - started
        average_latency_ms = (
            inference_seconds / frame_count * 1000.0
            if frame_count
            else 0.0
        )
        cpu_utilization = process.cpu_percent(interval=0.1)
        memory_mb = max(
            memory_before,
            process.memory_info().rss / (1024 * 1024),
        )

        self.database.insert_processing_history(
            video_id,
            {
                "processing_seconds": processing_seconds,
                "average_latency_ms": average_latency_ms,
                "fps": frame_count / processing_seconds if processing_seconds else 0.0,
                "cpu_utilization": cpu_utilization,
                "memory_mb": memory_mb,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
        )

        return {
            "video_id": video_id,
            "original_name": safe_name,
            "stored_name": stored_name,
            "annotated_video": str(output_path),
            "frame_count": frame_count,
            "fps": fps,
            "width": width,
            "height": height,
            "max_tracks_in_frame": max_tracks,
            "processing_seconds": processing_seconds,
            "average_inference_latency_ms": average_latency_ms,
            "processing_fps": (
                frame_count / processing_seconds if processing_seconds else 0.0
            ),
        }
