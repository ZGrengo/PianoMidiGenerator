"""Processing configuration for video analysis."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProcessingConfig:
    """Runtime parameters for note detection and filtering."""

    min_occupancy: float = 0.20
    min_note_duration_seconds: float = 0.03
    min_active_frames: int = 1
    min_inactive_frames: int = 2
    gap_split_sensitivity: float = 0.62
    frame_stride: int = 1  # 1=all, 2=every other, 3=every third
    default_velocity: int = 90

    def validate(self) -> list[str]:
        errors: list[str] = []
        if not (0.0 < self.min_occupancy <= 1.0):
            errors.append("Minimum occupancy must be between 0 and 1.")
        if self.min_note_duration_seconds < 0:
            errors.append("Minimum note duration cannot be negative.")
        if self.min_active_frames < 1:
            errors.append("Minimum active frames must be at least 1.")
        if self.min_inactive_frames < 1:
            errors.append("Minimum inactive frames must be at least 1.")
        if not (0.0 <= self.gap_split_sensitivity <= 1.0):
            errors.append("Gap split sensitivity must be between 0 and 1.")
        if self.frame_stride not in (1, 2, 3):
            errors.append("Frame stride must be 1, 2, or 3.")
        return errors
