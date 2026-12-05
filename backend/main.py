from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.database import ResearchDatabase
from backend.services.video_processor import VideoProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "traffic_anomalies.db"

app = FastAPI(
    title="Context-Aware Traffic Anomaly Detection API",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

database = ResearchDatabase(DATABASE_PATH)
processor = VideoProcessor(PROJECT_ROOT, database)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "cpu_only": True}


@app.post("/api/videos")
async def upload_video(file: UploadFile = File(...)) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A video filename is required")

    try:
        return processor.process_upload(file.filename, await file.read())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/videos")
def list_videos() -> dict:
    return {"videos": database.list_videos()}


@app.get("/api/incidents")
def list_incidents(video_id: int | None = None) -> dict:
    return {"incidents": database.list_incidents(video_id)}


@app.get("/api/videos/{video_id}/annotated")
def get_annotated_video(video_id: int) -> FileResponse:
    video = next(
        (item for item in database.list_videos() if item["id"] == video_id),
        None,
    )
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    annotated_name = video.get("annotated_name")
    if annotated_name:
        path = PROJECT_ROOT / "outputs" / "annotated_videos" / annotated_name
        if path.is_file():
            return FileResponse(
                path,
                media_type="video/mp4",
                filename=annotated_name,
                headers={"Cache-Control": "no-store"},
            )

    raise HTTPException(status_code=404, detail="Annotated video not found")
