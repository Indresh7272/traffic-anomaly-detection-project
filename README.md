# Context-Aware and Explainable Open-Set Traffic Anomaly Detection

CPU-compatible M.Tech research prototype for detecting known traffic anomalies and rejecting unsupported or unknown events in traffic videos.

## Phase 1 setup

Run these commands from the project root:

```powershell
cd "c:\Users\XXXXXX\.copilot\chats\b06b87e3-341a-4fd8-9120-e10749d64b4a"
py -3.13 -m venv .venv
.\\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\verify_opencv.py
```

To verify an existing video:

```powershell
python scripts\verify_opencv.py "C:\path\to\traffic-video.mp4"
```

## Phase 2 setup

```powershell
python -m pip install -r requirements.txt
python scripts\verify_yolo.py
python scripts\verify_yolo.py "C:\path\to\traffic-video.mp4"
```

The detector uses `yolov8n.pt` on CPU and filters detections to COCO vehicle categories.

## Phase 3 setup

```powershell
python scripts\verify_tracking.py
```

The tracker maintains persistent IDs using predicted box movement and IoU association.

## Phase 4 setup

```powershell
python scripts\verify_features.py
```

Features are reported in pixels and pixels per second. No km/h or lane annotation is inferred without calibration.

## Phase 5 setup

```powershell
python -m pip install -r requirements.txt
python scripts\verify_hybrid_models.py
```

The hybrid detector uses:

1. Isolation Forest anomaly scores for normal-behavior novelty.
2. Random Forest probabilities for supported known categories.
3. Normal when anomaly score is below threshold.
4. Known anomaly when abnormal and classifier confidence is sufficient.
5. Unknown anomaly when abnormal but classifier confidence is insufficient.

## Phase 6 setup

```powershell
python scripts\verify_open_set.py
```

Phase 6 deliberately excludes motorcycle-collision data from training and threshold calibration.
It may appear only in held-out evaluation, where unknown recall and normal false-positive rate are measured.

## Phase 7–9 run commands

```powershell
python -m pip install -r requirements.txt
python -c "from backend.main import app; print(app.title)"
python scripts\benchmark.py
python scripts\verify_hybrid_models.py
python scripts\verify_open_set.py
```

Start the API:

```powershell
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Start the React dashboard in a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

## Example video keyframes

These contact sheets show frames from the sample traffic videos used for the example events.

### Annotated unsafe lane-change detection

![Annotated traffic frame with vehicle tracks and an unsafe lane-change anomaly highlight](results/images/lane-change-detection-result.png)

### Unsafe lane change

![Keyframes from the unsafe lane-change video](results/images/lane-change-keyframes.jpg)

### Motorcycle collision

![Keyframes from the motorcycle-collision video](results/images/motorcycle-collision-keyframes.jpg)

### Cargo falling onto the road

![Keyframes from the cargo-falling video](results/images/cargo-falling-keyframes.jpg)
