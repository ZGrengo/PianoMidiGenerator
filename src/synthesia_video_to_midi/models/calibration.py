"""Calibration model and JSON persistence."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Calibration:
    """User calibration for a Synthesia-style video."""

    detection_y: int | None = None
    keyboard_x_start: int | None = None
    keyboard_x_end: int | None = None
    lowest_midi_note: int = 36  # C2 default for 61-key
    key_count: int = 61
    left_hand_hsv: tuple[int, int, int] | None = None
    right_hand_hsv: tuple[int, int, int] | None = None
    hue_tolerance: int = 10
    saturation_tolerance: int = 60
    value_tolerance: int = 60
    stripe_thickness: int = 5
    start_frame: int = 0
    end_frame: int | None = None

    def is_geometry_complete(self) -> bool:
        return (
            self.detection_y is not None
            and self.keyboard_x_start is not None
            and self.keyboard_x_end is not None
            and self.keyboard_x_end > self.keyboard_x_start
        )

    def is_color_complete(self) -> bool:
        return self.left_hand_hsv is not None and self.right_hand_hsv is not None

    def is_complete(self) -> bool:
        return self.is_geometry_complete() and self.is_color_complete()

    def validation_errors(self) -> list[str]:
        errors: list[str] = []
        if self.detection_y is None:
            errors.append("Detection line (Y) is not set.")
        if self.keyboard_x_start is None or self.keyboard_x_end is None:
            errors.append("Keyboard left/right limits are not set.")
        elif self.keyboard_x_end <= self.keyboard_x_start:
            errors.append("Keyboard right limit must be greater than left limit.")
        if not self.is_color_complete():
            errors.append("Left and right hand colors must both be selected.")
        if self.key_count < 1:
            errors.append("Key count must be at least 1.")
        if not (0 <= self.lowest_midi_note <= 127):
            errors.append("Lowest MIDI note must be between 0 and 127.")
        if self.stripe_thickness < 3 or self.stripe_thickness > 7:
            errors.append("Stripe thickness should be between 3 and 7 pixels.")
        if (
            self.left_hand_hsv is not None
            and self.right_hand_hsv is not None
            and colors_too_similar(
                self.left_hand_hsv,
                self.right_hand_hsv,
                self.hue_tolerance,
            )
        ):
            errors.append("Left and right hand colors are too similar.")
        return errors

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.left_hand_hsv is not None:
            data["left_hand_hsv"] = list(self.left_hand_hsv)
        if self.right_hand_hsv is not None:
            data["right_hand_hsv"] = list(self.right_hand_hsv)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Calibration:
        left = data.get("left_hand_hsv")
        right = data.get("right_hand_hsv")
        return cls(
            detection_y=data.get("detection_y"),
            keyboard_x_start=data.get("keyboard_x_start"),
            keyboard_x_end=data.get("keyboard_x_end"),
            lowest_midi_note=int(data.get("lowest_midi_note", 36)),
            key_count=int(data.get("key_count", 61)),
            left_hand_hsv=tuple(left) if left is not None else None,
            right_hand_hsv=tuple(right) if right is not None else None,
            hue_tolerance=int(data.get("hue_tolerance", 10)),
            saturation_tolerance=int(data.get("saturation_tolerance", 60)),
            value_tolerance=int(data.get("value_tolerance", 60)),
            stripe_thickness=int(data.get("stripe_thickness", 5)),
            start_frame=int(data.get("start_frame", 0)),
            end_frame=data.get("end_frame"),
        )

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("Calibration saved to %s", path)

    @classmethod
    def load_json(cls, path: str | Path) -> Calibration:
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        calibration = cls.from_dict(data)
        logger.info("Calibration loaded from %s", path)
        return calibration


def colors_too_similar(
    hsv_a: tuple[int, int, int],
    hsv_b: tuple[int, int, int],
    hue_tolerance: int,
) -> bool:
    """Return True when two HSV colors are likely to confuse the detector."""
    h1, s1, v1 = hsv_a
    h2, s2, v2 = hsv_b
    dh = abs(h1 - h2)
    dh = min(dh, 180 - dh)  # OpenCV hue is 0-179
    return dh < max(3, hue_tolerance // 2) and abs(s1 - s2) < 40 and abs(v1 - v2) < 40


# Preset keyboard sizes (key count -> suggested lowest MIDI note)
KEYBOARD_PRESETS: dict[str, tuple[int, int]] = {
    "49 keys": (49, 36),   # C2
    "61 keys": (61, 36),   # C2
    "76 keys": (76, 28),   # E1
    "88 keys": (88, 21),   # A0
    "Custom": (61, 36),
}

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_name(midi_note: int) -> str:
    octave = (midi_note // 12) - 1
    return f"{NOTE_NAMES[midi_note % 12]}{octave}"
