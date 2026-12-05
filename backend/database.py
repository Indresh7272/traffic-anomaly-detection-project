from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class ResearchDatabase:
    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_name TEXT NOT NULL,
                    stored_name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    frame_count INTEGER,
                    fps REAL,
                    width INTEGER,
                    height INTEGER,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id INTEGER NOT NULL,
                    frame_index INTEGER NOT NULL,
                    timestamp_seconds REAL NOT NULL,
                    track_id INTEGER,
                    class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    FOREIGN KEY(video_id) REFERENCES videos(id)
                );

                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id INTEGER NOT NULL,
                    timestamp_seconds REAL NOT NULL,
                    track_id INTEGER,
                    decision TEXT NOT NULL,
                    known_label TEXT,
                    anomaly_score REAL,
                    confidence REAL,
                    explanation TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(video_id) REFERENCES videos(id)
                );

                CREATE TABLE IF NOT EXISTS processing_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id INTEGER NOT NULL,
                    processing_seconds REAL,
                    average_latency_ms REAL,
                    fps REAL,
                    cpu_utilization REAL,
                    memory_mb REAL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(video_id) REFERENCES videos(id)
                );
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(videos)").fetchall()
            }
            if "annotated_name" not in columns:
                connection.execute(
                    "ALTER TABLE videos ADD COLUMN annotated_name TEXT"
                )

    def insert_video(self, data: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO videos (
                    original_name, stored_name, source, frame_count, fps,
                    width, height, annotated_name, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["original_name"],
                    data["stored_name"],
                    data["source"],
                    data["frame_count"],
                    data["fps"],
                    data["width"],
                    data["height"],
                    data.get("annotated_name"),
                    data["created_at"],
                ),
            )
            return int(cursor.lastrowid)

    def insert_incident(self, video_id: int, data: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO incidents (
                    video_id, timestamp_seconds, track_id, decision, known_label,
                    anomaly_score, confidence, explanation, evidence_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    data["timestamp_seconds"],
                    data["track_id"],
                    data["decision"],
                    data["known_label"],
                    data["anomaly_score"],
                    data["confidence"],
                    data["explanation"],
                    data["evidence_json"],
                    data["created_at"],
                ),
            )
            return int(cursor.lastrowid)

    def insert_detection(self, video_id: int, data: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO detections (
                    video_id, frame_index, timestamp_seconds, track_id,
                    class_name, confidence, x1, y1, x2, y2
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    data["frame_index"],
                    data["timestamp_seconds"],
                    data["track_id"],
                    data["class_name"],
                    data["confidence"],
                    data["x1"],
                    data["y1"],
                    data["x2"],
                    data["y2"],
                ),
            )
            return int(cursor.lastrowid)

    def update_video_processing(
        self,
        video_id: int,
        frame_count: int,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE videos SET frame_count=? WHERE id=?",
                (frame_count, video_id),
            )

    def insert_processing_history(self, video_id: int, data: dict[str, Any]) -> int:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO processing_history (
                    video_id, processing_seconds, average_latency_ms, fps,
                    cpu_utilization, memory_mb, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_id,
                    data["processing_seconds"],
                    data["average_latency_ms"],
                    data["fps"],
                    data["cpu_utilization"],
                    data["memory_mb"],
                    data["created_at"],
                ),
            )
            return int(cursor.lastrowid)

    def list_videos(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM videos ORDER BY id DESC"
            ).fetchall()
            return [dict(row) for row in rows]

    def list_incidents(self, video_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if video_id is None:
                rows = connection.execute(
                    "SELECT * FROM incidents ORDER BY timestamp_seconds"
                ).fetchall()
            else:
                rows = connection.execute(
                    "SELECT * FROM incidents WHERE video_id=? ORDER BY timestamp_seconds",
                    (video_id,),
                ).fetchall()
            return [dict(row) for row in rows]
