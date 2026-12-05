from __future__ import annotations

from dataclasses import dataclass

from features.motion_features import MotionFeatureRow


@dataclass(frozen=True)
class IncidentEvidence:
    timestamp_seconds: float
    track_id: int
    evidence: list[str]
    explanation: str


class IncidentExplainer:
    """Generate explanations only from observed motion features."""

    def explain(
        self,
        row: MotionFeatureRow,
        previous_rows: list[MotionFeatureRow],
        decision: str,
        known_label: str | None = None,
    ) -> IncidentEvidence:
        evidence: list[str] = []

        if row.stopped:
            evidence.append(
                f"Track {row.track_id} recorded a speed of "
                f"{row.speed_pixels:.2f} pixels/second, below the stopping threshold."
            )
        else:
            evidence.append(
                f"Track {row.track_id} moved at "
                f"{row.speed_pixels:.2f} pixels/second in the observed frame."
            )

        if abs(row.acceleration_pixels) > 50.0:
            evidence.append(
                f"Observed acceleration changed by "
                f"{row.acceleration_pixels:.2f} pixels/second squared."
            )

        if row.near_vehicle_distance is not None:
            evidence.append(
                f"The nearest observed vehicle centroid was "
                f"{row.near_vehicle_distance:.2f} pixels away."
            )

        if len(previous_rows) >= 2:
            previous_direction = previous_rows[-1].direction_radians
            direction_change = abs(row.direction_radians - previous_direction)
            if direction_change > 1.0:
                evidence.append(
                    f"The trajectory direction changed by "
                    f"{direction_change:.2f} radians."
                )

        timestamp = f"{int(row.timestamp_seconds // 60):02d}:{row.timestamp_seconds % 60:05.2f}"
        if decision == "known_anomaly" and known_label:
            category = known_label.replace("_", " ")
            explanation = (
                f"Potential known {category} at {timestamp}. "
                f"The decision is based on observable tracked-motion evidence."
            )
        elif decision == "unknown_anomaly":
            explanation = (
                f"Potential unknown traffic anomaly at {timestamp}. "
                f"The motion appears abnormal, but the known-class confidence is insufficient."
            )
        else:
            explanation = f"No abnormal event reported at {timestamp}."

        return IncidentEvidence(
            timestamp_seconds=row.timestamp_seconds,
            track_id=row.track_id,
            evidence=evidence,
            explanation=explanation,
        )
