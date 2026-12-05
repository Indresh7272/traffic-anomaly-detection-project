from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from detection.object_detector import VehicleDetector
from experiments.metrics import calculate_latency_metrics


def main() -> int:
    detector = VehicleDetector(device="cpu")
    frame = np.zeros((640, 640, 3), dtype=np.uint8)

    latencies_ms: list[float] = []
    process = psutil.Process()

    for _ in range(5):
        detector.detect(frame)

    for _ in range(20):
        started = time.perf_counter()
        detector.detect(frame)
        latencies_ms.append((time.perf_counter() - started) * 1000.0)

    metrics = calculate_latency_metrics(latencies_ms)
    memory_mb = process.memory_info().rss / (1024 * 1024)

    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"Average latency: {metrics.average_ms:.2f} ms")
    print(f"P95 latency: {metrics.p95_ms:.2f} ms")
    print(f"Throughput: {metrics.throughput_fps:.2f} FPS")
    print(f"Process memory: {memory_mb:.2f} MB")
    print(f"CPU utilization: {process.cpu_percent(interval=0.2):.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
