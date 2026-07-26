"""Detected note model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Hand = Literal["left", "right"]


@dataclass
class DetectedNote:
    """A note recovered from video analysis."""

    midi_note: int
    start_seconds: float
    end_seconds: float
    hand: Hand
    velocity: int = 90
    confidence: float = 0.0

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)
