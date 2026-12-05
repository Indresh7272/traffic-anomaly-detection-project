from __future__ import annotations

import sys
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database import ResearchDatabase
from backend.services.video_processor import VideoProcessor


def main() -> int:
    source_paths = [
        Path(r"C:\Users\INDRESH\Downloads\Car_changes_lanes_in_traffic_6964314e.mp4"),
        Path(r"C:\Users\INDRESH\Downloads\Motorcycles_colliding_on_urban_road_5ee4fc83.mp4"),
        Path(r"C:\Users\INDRESH\Downloads\Truck_dropping_packages_on_road_a309ca46.mp4"),
    ]

    database = ResearchDatabase(PROJECT_ROOT / "data" / "traffic_anomalies.db")
    processor = VideoProcessor(PROJECT_ROOT, database)

    database_path = PROJECT_ROOT / "data" / "traffic_anomalies.db"
    with sqlite3.connect(database_path) as connection:
        for source in source_paths:
            rows = connection.execute(
                "SELECT id FROM videos WHERE original_name=?",
                (source.name,),
            ).fetchall()
            for (video_id,) in rows:
                connection.execute(
                    "DELETE FROM detections WHERE video_id=?",
                    (video_id,),
                )
                connection.execute(
                    "DELETE FROM incidents WHERE video_id=?",
                    (video_id,),
                )
                connection.execute(
                    "DELETE FROM processing_history WHERE video_id=?",
                    (video_id,),
                )
            connection.execute(
                "DELETE FROM videos WHERE original_name=?",
                (source.name,),
            )

    for source in source_paths:
        if not source.is_file():
            print(f"MISSING: {source}")
            continue

        print(f"PROCESSING: {source.name}")
        try:
            result = processor.process_upload(source.name, source.read_bytes())
        except Exception as exc:
            print(f"FAILED: {source.name}: {type(exc).__name__}: {exc}")
            continue

        print(
            f"RESULT: frames={result['frame_count']} "
            f"processing_fps={result['processing_fps']:.2f} "
            f"average_latency_ms={result['average_inference_latency_ms']:.2f} "
            f"video_id={result['video_id']}"
        )

    print("COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
