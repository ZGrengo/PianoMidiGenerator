"""Frame stripe extraction and per-key occupancy."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from synthesia_video_to_midi.keyboard.keyboard_layout import KeyboardLayout
from synthesia_video_to_midi.models.calibration import Calibration
from synthesia_video_to_midi.models.detected_note import Hand
from synthesia_video_to_midi.models.processing_config import ProcessingConfig
from synthesia_video_to_midi.video.color_detector import build_hsv_mask

logger = logging.getLogger(__name__)


@dataclass
class FrameDetectionResult:
    """Occupancy and active keys for one frame."""

    left_occupancy: dict[int, float]
    right_occupancy: dict[int, float]
    left_active: set[int]
    right_active: set[int]


class FrameProcessor:
    """Analyze a horizontal stripe just above the keyboard."""

    def __init__(
        self,
        calibration: Calibration,
        layout: KeyboardLayout,
        config: ProcessingConfig | None = None,
    ) -> None:
        self.calibration = calibration
        self.layout = layout
        self.config = config or ProcessingConfig()

    def extract_stripe(self, frame_bgr: np.ndarray) -> np.ndarray:
        cal = self.calibration
        if cal.detection_y is None:
            raise ValueError("Detection Y is not set.")
        thickness = max(3, min(7, cal.stripe_thickness))
        y1 = max(0, cal.detection_y - thickness)
        y2 = min(frame_bgr.shape[0], cal.detection_y)
        if y2 <= y1:
            y1 = max(0, cal.detection_y - 1)
            y2 = min(frame_bgr.shape[0], cal.detection_y + 1)
        return frame_bgr[y1:y2, :]

    def process_frame(self, frame_bgr: np.ndarray) -> FrameDetectionResult:
        cal = self.calibration
        if not cal.is_complete():
            raise ValueError("Calibration is incomplete.")

        stripe = self.extract_stripe(frame_bgr)
        hsv = cv2.cvtColor(stripe, cv2.COLOR_BGR2HSV)

        assert cal.left_hand_hsv is not None
        assert cal.right_hand_hsv is not None

        left_mask = build_hsv_mask(
            hsv,
            cal.left_hand_hsv,
            cal.hue_tolerance,
            cal.saturation_tolerance,
            cal.value_tolerance,
        )
        right_mask = build_hsv_mask(
            hsv,
            cal.right_hand_hsv,
            cal.hue_tolerance,
            cal.saturation_tolerance,
            cal.value_tolerance,
        )

        left_occ = self._occupancy_for_mask(left_mask)
        right_occ = self._occupancy_for_mask(right_mask)

        threshold = self.config.min_occupancy
        left_active = {n for n, occ in left_occ.items() if occ >= threshold}
        right_active = {n for n, occ in right_occ.items() if occ >= threshold}

        return FrameDetectionResult(
            left_occupancy=left_occ,
            right_occupancy=right_occ,
            left_active=left_active,
            right_active=right_active,
        )

    def _occupancy_for_mask(self, mask: np.ndarray) -> dict[int, float]:
        occupancy: dict[int, float] = {}
        for key in self.layout.keys:
            x0 = max(0, key.x_start)
            x1 = min(mask.shape[1], key.x_end)
            if x1 <= x0:
                occupancy[key.midi_note] = 0.0
                continue
            region = mask[:, x0:x1]
            total = region.size
            if total == 0:
                occupancy[key.midi_note] = 0.0
            else:
                occupancy[key.midi_note] = float(np.count_nonzero(region)) / float(total)
        return occupancy


class NoteStateMachine:
    """
    Per-note, per-hand state machine to debounce flicker and short notes.

    - Requires min_active_frames consecutive active frames to open a note.
    - Requires min_inactive_frames consecutive inactive frames to close.
    - Drops notes shorter than min_note_duration_seconds on close.
    """

    def __init__(self, config: ProcessingConfig, fps: float) -> None:
        self.config = config
        self.fps = fps if fps > 0 else 30.0
        self._pending_on: dict[tuple[Hand, int], int] = {}
        self._pending_off: dict[tuple[Hand, int], int] = {}
        self._active: dict[tuple[Hand, int], _ActiveNote] = {}
        self.completed: list = []

    def update(
        self,
        frame_index: int,
        left_active: set[int],
        right_active: set[int],
        left_occupancy: dict[int, float] | None = None,
        right_occupancy: dict[int, float] | None = None,
    ) -> None:
        left_occupancy = left_occupancy or {}
        right_occupancy = right_occupancy or {}

        observed: dict[tuple[Hand, int], bool] = {}
        for note in left_active:
            observed[("left", note)] = True
        for note in right_active:
            observed[("right", note)] = True

        # Also track keys that are currently active or pending so we can turn them off
        keys_of_interest = set(observed) | set(self._active) | set(self._pending_on)

        for key in list(keys_of_interest):
            hand, midi_note = key
            is_on = observed.get(key, False)
            occ = (
                left_occupancy.get(midi_note, 0.0)
                if hand == "left"
                else right_occupancy.get(midi_note, 0.0)
            )

            if key in self._active:
                if is_on:
                    self._pending_off.pop(key, None)
                    self._active[key].occupancy_sum += occ
                    self._active[key].frame_count += 1
                else:
                    count = self._pending_off.get(key, 0) + 1
                    self._pending_off[key] = count
                    if count >= self.config.min_inactive_frames:
                        self._close_note(key, frame_index - count + 1)
            else:
                if is_on:
                    count = self._pending_on.get(key, 0) + 1
                    self._pending_on[key] = count
                    if count >= self.config.min_active_frames:
                        start_frame = frame_index - count + 1
                        self._open_note(key, start_frame, occ)
                        self._pending_on.pop(key, None)
                else:
                    self._pending_on.pop(key, None)

    def _open_note(self, key: tuple[Hand, int], start_frame: int, occupancy: float) -> None:
        hand, midi_note = key
        self._active[key] = _ActiveNote(
            midi_note=midi_note,
            hand=hand,
            start_frame=start_frame,
            occupancy_sum=occupancy,
            frame_count=1,
        )
        self._pending_off.pop(key, None)

    def _close_note(self, key: tuple[Hand, int], end_frame: int) -> None:
        from synthesia_video_to_midi.models.detected_note import DetectedNote

        active = self._active.pop(key, None)
        self._pending_off.pop(key, None)
        if active is None:
            return
        start_s = active.start_frame / self.fps
        end_s = max(end_frame, active.start_frame) / self.fps
        duration = end_s - start_s
        if duration < self.config.min_note_duration_seconds:
            return
        confidence = active.occupancy_sum / max(1, active.frame_count)
        self.completed.append(
            DetectedNote(
                midi_note=active.midi_note,
                start_seconds=start_s,
                end_seconds=end_s,
                hand=active.hand,
                velocity=self.config.default_velocity,
                confidence=float(confidence),
            )
        )

    def finalize(self, last_frame_index: int) -> list:
        """Close all still-active notes at the end of the clip."""
        for key in list(self._active):
            self._close_note(key, last_frame_index)
        self._pending_on.clear()
        self._pending_off.clear()
        return list(self.completed)


@dataclass
class _ActiveNote:
    midi_note: int
    hand: Hand
    start_frame: int
    occupancy_sum: float = 0.0
    frame_count: int = 0
