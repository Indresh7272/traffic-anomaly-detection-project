from __future__ import annotations

from dataclasses import dataclass
import statistics


@dataclass(frozen=True)
class LatencyMetrics:
    average_ms: float
    p95_ms: float
    throughput_fps: float


def calculate_latency_metrics(latencies_ms: list[float]) -> LatencyMetrics:
    if not latencies_ms:
        return LatencyMetrics(0.0, 0.0, 0.0)

    ordered = sorted(latencies_ms)
    p95_index = max(
        0,
        min(len(ordered) - 1, int(0.95 * len(ordered)) - 1),
    )
    average_ms = statistics.fmean(ordered)
    p95_ms = ordered[p95_index]
    throughput_fps = 1000.0 / average_ms if average_ms > 0 else 0.0
    return LatencyMetrics(
        average_ms=average_ms,
        p95_ms=p95_ms,
        throughput_fps=throughput_fps,
    )
