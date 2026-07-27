"""Frame analysis: strike-line occupancy + vertical bar segment tracking."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from synthesia_video_to_midi.keyboard.keyboard_layout import KeyboardLayout
from synthesia_video_to_midi.models.calibration import Calibration
from synthesia_video_to_midi.models.detected_note import Hand
from synthesia_video_to_midi.models.processing_config import ProcessingConfig
from synthesia_video_to_midi.video.color_detector import build_hsv_mask

logger = logging.getLogger(__name__)

# How far above the keyboard to look for separate falling-bar blobs.
DEFAULT_LOOKBACK_PX = 160
# Minimum dark gap (px) between vertical blobs to treat them as separate notes.
# Bridge 1–2px compression holes so one bar is not shattered into fragments.
MIN_GAP_PX = 3
# Ignore strike flashes that have no real bar body above the line.
MIN_BAR_HEIGHT_PX = 4
# New repeated note: touching bar's top must jump UP the screen by this many px.
# Small jumps are mask flicker and caused 2 repeats → 3–4 notes.
REATTACK_TOP_DROP_PX = 28
# Require this many consecutive frames with a top-drop before splitting.
REATTACK_CONFIRM_FRAMES = 2


@dataclass
class FrameDetectionResult:
    """Occupancy and active keys for one frame."""

    left_occupancy: dict[int, float]
    right_occupancy: dict[int, float]
    left_active: set[int]
    right_active: set[int]
    left_mask_pixels: int = 0
    right_mask_pixels: int = 0
    left_hit_columns: list[int] | None = None
    right_hit_columns: list[int] | None = None
    # Absolute frame Y ranges (y0 inclusive, y1 exclusive) of the bar touching the line.
    left_segments: dict[int, tuple[int, int]] = field(default_factory=dict)
    right_segments: dict[int, tuple[int, int]] = field(default_factory=dict)

    @property
    def left_max_occupancy(self) -> float:
        return max(self.left_occupancy.values()) if self.left_occupancy else 0.0

    @property
    def right_max_occupancy(self) -> float:
        return max(self.right_occupancy.values()) if self.right_occupancy else 0.0


class FrameProcessor:
    """Analyze colour at the keyboard strike line and track vertical bar blobs."""

    def __init__(
        self,
        calibration: Calibration,
        layout: KeyboardLayout,
        config: ProcessingConfig | None = None,
        lookback_px: int = DEFAULT_LOOKBACK_PX,
    ) -> None:
        self.calibration = calibration
        self.layout = layout
        self.config = config or ProcessingConfig()
        self.lookback_px = max(40, lookback_px)

    def extract_stripe(self, frame_bgr: np.ndarray) -> np.ndarray:
        cal = self.calibration
        if cal.detection_y is None:
            raise ValueError("Detection Y is not set.")
        thickness = max(2, min(7, cal.stripe_thickness))
        y1 = max(0, cal.detection_y - thickness)
        y2 = max(y1 + 1, min(frame_bgr.shape[0], cal.detection_y))
        return frame_bgr[y1:y2, :]

    def extract_band(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, int]:
        """Return (band_bgr, y_offset) for the region above the detection line."""
        cal = self.calibration
        if cal.detection_y is None:
            raise ValueError("Detection Y is not set.")
        y2 = min(frame_bgr.shape[0], cal.detection_y)
        y1 = max(0, y2 - self.lookback_px)
        if y2 <= y1:
            y1 = max(0, y2 - 1)
        return frame_bgr[y1:y2, :], y1

    def get_hand_masks(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Return (left_mask, right_mask, y_offset) for the analysis band."""
        cal = self.calibration
        if not cal.is_complete():
            raise ValueError("Calibration is incomplete.")
        band, y_offset = self.extract_band(frame_bgr)
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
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
        left_mask, right_mask = self._resolve_mask_overlap(left_mask, right_mask)
        return left_mask, right_mask, y_offset

    def process_frame(self, frame_bgr: np.ndarray) -> FrameDetectionResult:
        cal = self.calibration
        if not cal.is_complete():
            raise ValueError("Calibration is incomplete.")

        band, y_offset = self.extract_band(frame_bgr)
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)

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
        left_mask, right_mask = self._resolve_mask_overlap(left_mask, right_mask)

        # Strike sensing uses only the bottom rows of the band (near the keyboard).
        left_sense = self._sensing_rows(left_mask)
        right_sense = self._sensing_rows(right_mask)

        left_occ = self._occupancy_for_mask(left_sense)
        right_occ = self._occupancy_for_mask(right_sense)

        threshold = self.config.min_occupancy
        left_active = {n for n, occ in left_occ.items() if occ >= threshold}
        right_active = {n for n, occ in right_occ.items() if occ >= threshold}

        # Build vertical segments for every key that has strike activity OR a
        # bar body in the column (helps repeated-note tracking on weak blues).
        left_segments = self._touching_segments(left_mask, y_offset, left_active | self._keys_with_strike(left_sense, threshold * 0.5))
        right_segments = self._touching_segments(right_mask, y_offset, right_active | self._keys_with_strike(right_sense, threshold * 0.5))

        left_active = self._filter_ghost_keys(left_active, left_segments, left_occ)
        right_active = self._filter_ghost_keys(right_active, right_segments, right_occ)
        left_segments = {n: s for n, s in left_segments.items() if n in left_active}
        right_segments = {n: s for n, s in right_segments.items() if n in right_active}

        return FrameDetectionResult(
            left_occupancy=left_occ,
            right_occupancy=right_occ,
            left_active=left_active,
            right_active=right_active,
            left_mask_pixels=int(np.count_nonzero(left_sense)),
            right_mask_pixels=int(np.count_nonzero(right_sense)),
            left_hit_columns=self._hit_columns(left_sense, threshold),
            right_hit_columns=self._hit_columns(right_sense, threshold),
            left_segments=left_segments,
            right_segments=right_segments,
        )

    def _keys_with_strike(self, sense_mask: np.ndarray, threshold: float) -> set[int]:
        occ = self._occupancy_for_mask(sense_mask)
        return {n for n, v in occ.items() if v >= threshold}

    def _filter_ghost_keys(
        self,
        active: set[int],
        segments: dict[int, tuple[int, int]],
        occupancy: dict[int, float],
    ) -> set[int]:
        """Drop keys that only have a strike flash and no real bar body."""
        kept: set[int] = set()
        for note in active:
            seg = segments.get(note)
            if seg is None:
                continue
            height = seg[1] - seg[0]
            if height < MIN_BAR_HEIGHT_PX:
                continue
            # Very weak occupancy + short bar → likely bleed from a neighbour.
            if occupancy.get(note, 0.0) < self.config.min_occupancy * 0.85 and height < 10:
                continue
            kept.add(note)
        return kept

    @staticmethod
    def _sensing_rows(mask: np.ndarray) -> np.ndarray:
        if mask.size == 0:
            return mask
        rows = min(2, mask.shape[0])
        return mask[-rows:, :]

    @staticmethod
    def _resolve_mask_overlap(
        left_mask: np.ndarray, right_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        overlap = (left_mask > 0) & (right_mask > 0)
        if not np.any(overlap):
            return left_mask, right_mask
        left = left_mask.copy()
        right = right_mask.copy()
        left_col = left.sum(axis=0)
        right_col = right.sum(axis=0)
        prefer_right = right_col > left_col
        for x in np.where(overlap.any(axis=0))[0]:
            if prefer_right[x]:
                left[:, x] = 0
            else:
                right[:, x] = 0
        return left, right

    def _occupancy_for_mask(self, mask: np.ndarray) -> dict[int, float]:
        occupancy: dict[int, float] = {key.midi_note: 0.0 for key in self.layout.keys}
        height = mask.shape[0]
        if height <= 0:
            return occupancy

        col_fill = mask.astype(np.float32).sum(axis=0) / (255.0 * float(height))
        active = col_fill >= max(0.05, self.config.min_occupancy * 0.35)

        i = 0
        width = int(active.shape[0])
        while i < width:
            if not active[i]:
                i += 1
                continue
            j = i + 1
            while j < width and active[j]:
                j += 1
            segment = col_fill[i:j]
            xs = np.arange(i, j, dtype=np.float32)
            weight_sum = float(segment.sum())
            center = (
                float(np.average(xs, weights=segment))
                if weight_sum > 0
                else 0.5 * (i + j - 1)
            )
            peak = float(segment.max())
            key = self.layout.nearest_key(center, prefer_black_overlap=True)
            if key is not None:
                occupancy[key.midi_note] = max(occupancy[key.midi_note], peak)
            i = j

        return self._suppress_adjacent_white_black(occupancy)

    def _suppress_adjacent_white_black(self, occupancy: dict[int, float]) -> dict[int, float]:
        threshold = self.config.min_occupancy
        notes = sorted(n for n, occ in occupancy.items() if occ >= threshold * 0.8)
        suppressed = set()
        for a, b in zip(notes, notes[1:]):
            if b != a + 1:
                continue
            key_a = self.layout.key_for_midi(a)
            key_b = self.layout.key_for_midi(b)
            if key_a is None or key_b is None or key_a.is_black == key_b.is_black:
                continue
            if occupancy[a] >= occupancy[b]:
                suppressed.add(b)
            else:
                suppressed.add(a)
        if suppressed:
            occupancy = dict(occupancy)
            for n in suppressed:
                occupancy[n] = 0.0
        return occupancy

    def _touching_segments(
        self,
        band_mask: np.ndarray,
        y_offset: int,
        active_notes: set[int],
    ) -> dict[int, tuple[int, int]]:
        """
        For each active note, find the vertical bar blob that touches the keyboard.

        Returns absolute frame coordinates (y0, y1).
        """
        segments: dict[int, tuple[int, int]] = {}
        if band_mask.size == 0:
            return segments

        band_h = band_mask.shape[0]
        # Rows near the bottom of the band (= near detection line)
        touch_row_start = max(0, band_h - 2)

        for note in active_notes:
            key = self.layout.key_for_midi(note)
            if key is None:
                continue
            x0 = max(0, key.x_start)
            x1 = min(band_mask.shape[1], key.x_end)
            if x1 <= x0:
                continue

            # Prefer a narrower window around the key centre (bar body).
            cx = int(round(key.center_x))
            half = max(2, min(5, max(2, (x1 - x0) // 4)))
            xa = max(x0, cx - half)
            xb = min(x1, cx + half + 1)
            column = band_mask[:, xa:xb]
            width = max(1, xb - xa)
            # Lower fill ratio so pastel left-hand blues still form a vertical profile.
            row_on = (column > 0).sum(axis=1) >= max(1, int(np.ceil(width * 0.22)))

            runs = self._vertical_runs(row_on, min_gap=MIN_GAP_PX)
            touching = None
            for y0, y1 in runs:
                if y1 > touch_row_start:
                    touching = (y0, y1)  # keep bottom-most
            if touching is not None:
                segments[note] = (touching[0] + y_offset, touching[1] + y_offset)
        return segments

    @staticmethod
    def _vertical_runs(row_on: np.ndarray, min_gap: int = 2) -> list[tuple[int, int]]:
        """
        Return contiguous True runs as (start, end) with end exclusive.

        Gaps shorter than min_gap are bridged (treat noise holes as still connected).
        Gaps >= min_gap split into separate note bars.
        """
        n = int(row_on.shape[0])
        if n == 0:
            return []
        # Bridge tiny holes so compression noise does not shatter one bar,
        # but keep real Synthesia gaps (>= min_gap dark pixels).
        filled = row_on.copy()
        i = 0
        while i < n:
            if filled[i]:
                i += 1
                continue
            j = i
            while j < n and not row_on[j]:
                j += 1
            gap = j - i
            if 0 < gap < min_gap and i > 0 and j < n and row_on[i - 1] and (j < n and row_on[j]):
                filled[i:j] = True
            i = j

        runs: list[tuple[int, int]] = []
        i = 0
        while i < n:
            if not filled[i]:
                i += 1
                continue
            j = i + 1
            while j < n and filled[j]:
                j += 1
            runs.append((i, j))
            i = j
        return runs

    @staticmethod
    def _hit_columns(mask: np.ndarray, threshold: float) -> list[int]:
        height = mask.shape[0]
        if height <= 0:
            return []
        col_fill = mask.astype(np.float32).sum(axis=0) / (255.0 * float(height))
        return [int(x) for x in np.where(col_fill >= threshold)[0].tolist()]


def segments_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True if two half-open [y0, y1) ranges overlap."""
    return a[0] < b[1] and b[0] < a[1]


class NoteStateMachine:
    """
    Per-note, per-hand state machine.

    Repeated notes are split when the touching bar's top jumps upward on screen
    (smaller Y): that means a new stacked bar reached the keyboard. Fast-falling
    bars only move downward (larger Y) and must NOT be split — that caused right-
    hand ghost notes with the old non-overlap rule.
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
        left_segments: dict[int, tuple[int, int]] | None = None,
        right_segments: dict[int, tuple[int, int]] | None = None,
    ) -> None:
        left_occupancy = left_occupancy or {}
        right_occupancy = right_occupancy or {}
        left_segments = left_segments or {}
        right_segments = right_segments or {}

        observed: dict[tuple[Hand, int], bool] = {}
        for note in left_active:
            observed[("left", note)] = True
        for note in right_active:
            observed[("right", note)] = True

        keys_of_interest = set(observed) | set(self._active) | set(self._pending_on)

        for key in list(keys_of_interest):
            hand, midi_note = key
            is_on = observed.get(key, False)
            occ = (
                left_occupancy.get(midi_note, 0.0)
                if hand == "left"
                else right_occupancy.get(midi_note, 0.0)
            )
            segment = (
                left_segments.get(midi_note)
                if hand == "left"
                else right_segments.get(midi_note)
            )

            if key in self._active:
                if is_on:
                    gap = self._pending_off.pop(key, 0)
                    # Ignore single-frame strike flicker; real gaps need >=2 dark frames
                    # or a confirmed vertical top-drop (stacked bars with no dark frame).
                    reattack = gap >= max(2, self.config.min_inactive_frames)
                    if not reattack and segment is not None:
                        prev_top = self._active[key].segment_top
                        new_top = segment[0]
                        if prev_top is None:
                            self._active[key].segment_top = new_top
                            self._active[key].reattack_votes = 0
                        elif new_top > prev_top:
                            # Bar falling downward — advance the tracked top only.
                            self._active[key].segment_top = new_top
                            self._active[key].reattack_votes = 0
                        elif new_top < prev_top - REATTACK_TOP_DROP_PX:
                            # Candidate new stacked bar (top jumped up the screen).
                            self._active[key].reattack_votes += 1
                            if self._active[key].reattack_votes >= REATTACK_CONFIRM_FRAMES:
                                reattack = True
                        else:
                            # Small upward flicker — ignore, keep previous top.
                            self._active[key].reattack_votes = 0

                    if reattack:
                        self._close_note(key, frame_index - max(gap, 1))
                        self._open_note(key, frame_index, occ, segment)
                    else:
                        self._active[key].occupancy_sum += occ
                        self._active[key].frame_count += 1
                        if segment is not None:
                            self._active[key].segment = segment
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
                        self._open_note(key, start_frame, occ, segment)
                        self._pending_on.pop(key, None)
                else:
                    self._pending_on.pop(key, None)

    def _open_note(
        self,
        key: tuple[Hand, int],
        start_frame: int,
        occupancy: float,
        segment: tuple[int, int] | None = None,
    ) -> None:
        hand, midi_note = key
        self._active[key] = _ActiveNote(
            midi_note=midi_note,
            hand=hand,
            start_frame=start_frame,
            occupancy_sum=occupancy,
            frame_count=1,
            segment=segment,
            segment_top=segment[0] if segment is not None else None,
            reattack_votes=0,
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
    segment: tuple[int, int] | None = None
    segment_top: int | None = None
    reattack_votes: int = 0
