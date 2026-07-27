"""
Track falling Synthesia bars as vertical blobs per key.

Each discrete coloured block in a key column is one note:
- note_on  when the blob first intersects the strike zone
- note_off when that same blob leaves the strike zone

Repeated notes are separate blobs. Matching across frames requires predicted
overlap so a finishing bar is not glued onto the next stacked pulse.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from synthesia_video_to_midi.keyboard.keyboard_layout import KeyboardLayout
from synthesia_video_to_midi.models.detected_note import DetectedNote, Hand
from synthesia_video_to_midi.models.processing_config import ProcessingConfig

MIN_GAP_PX = 2
MIN_BLOB_HEIGHT = 3
MATCH_RADIUS_PX = 22
DEFAULT_FALL_PX = 8.0
STRIKE_ZONE_PX = 5
VALLEY_RATIO = 0.42


@dataclass
class _Track:
    track_id: int
    hand: Hand
    midi_note: int
    y0: int
    y1: int
    sounding: bool = False
    start_frame: int | None = None
    occupancy_sum: float = 0.0
    frame_count: int = 0
    missing: int = 0

    @property
    def center(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def height(self) -> int:
        return max(1, self.y1 - self.y0)


@dataclass
class BarBlobTracker:
    """Multi-frame tracker: vertical bar blobs → DetectedNote list."""

    layout: KeyboardLayout
    config: ProcessingConfig
    fps: float
    strike_y: int

    _next_id: int = 0
    _fall_px: float = DEFAULT_FALL_PX
    _fall_samples: list[float] = field(default_factory=list)
    _tracks: dict[tuple[Hand, int], list[_Track]] = field(default_factory=dict)
    completed: list[DetectedNote] = field(default_factory=list)

    def update(
        self,
        frame_index: int,
        left_mask: np.ndarray,
        right_mask: np.ndarray,
        y_offset: int,
    ) -> set[tuple[Hand, int]]:
        sounding: set[tuple[Hand, int]] = set()
        for hand, mask in (("left", left_mask), ("right", right_mask)):
            observed = self._extract_blobs(mask, y_offset)
            self._match_and_update(hand, frame_index, observed, sounding)
        return sounding

    def finalize(self, last_frame_index: int) -> list[DetectedNote]:
        for tracks in list(self._tracks.values()):
            for track in tracks:
                if track.sounding:
                    self._close_track(track, last_frame_index)
        self._tracks.clear()
        notes = list(self.completed)
        notes.sort(key=lambda n: (n.start_seconds, 0 if n.hand == "left" else 1, n.midi_note))
        return notes

    def _extract_blobs(
        self, mask: np.ndarray, y_offset: int
    ) -> dict[int, list[tuple[int, int]]]:
        by_note: dict[int, list[tuple[int, int]]] = {}
        if mask.size == 0:
            return by_note
        band_w = mask.shape[1]
        for key in self.layout.keys:
            x0 = max(0, key.x_start)
            x1 = min(band_w, key.x_end)
            if x1 <= x0:
                continue
            cx = int(round(key.center_x))
            half = max(2, min(5, max(2, (x1 - x0) // 4)))
            xa = max(x0, cx - half)
            xb = min(x1, cx + half + 1)
            column = mask[:, xa:xb]
            width = max(1, xb - xa)
            density = (column > 0).sum(axis=1).astype(np.float32) / float(width)
            on_thresh = max(0.18, self.config.min_occupancy * 0.75)
            row_on = density >= on_thresh
            for y0, y1 in _vertical_runs(row_on, min_gap=MIN_GAP_PX):
                for a, b in _split_run_on_valleys(
                    density,
                    y0,
                    y1,
                    sensitivity=self.config.gap_split_sensitivity,
                ):
                    if b - a < MIN_BLOB_HEIGHT:
                        continue
                    by_note.setdefault(key.midi_note, []).append(
                        (a + y_offset, b + y_offset)
                    )
        return by_note

    def _intersects_strike(self, y0: int, y1: int) -> bool:
        sense_top = self.strike_y - STRIKE_ZONE_PX
        return y1 > sense_top and y0 < self.strike_y

    def _can_match(
        self, track: _Track, y0: int, y1: int, fall: float
    ) -> float | None:
        """Return match distance if allowed, else None."""
        pred_y0 = track.y0 + fall
        pred_y1 = track.y1 + fall
        center = 0.5 * (y0 + y1)
        pred_c = track.center + fall
        dist = abs(center - pred_c)
        if dist > MATCH_RADIUS_PX + max(fall, 1.0):
            return None
        # Blob entirely above previous track → next stacked pulse, not same bar.
        if y1 <= track.y0 + 1:
            return None
        overlap = min(pred_y1, y1) - max(pred_y0, y0)
        min_overlap = max(3, int(0.22 * track.height))
        if overlap < min_overlap:
            return None
        return dist

    def _match_and_update(
        self,
        hand: Hand,
        frame_index: int,
        observed: dict[int, list[tuple[int, int]]],
        sounding: set[tuple[Hand, int]],
    ) -> None:
        midi_notes = set(observed.keys())
        for h, midi in self._tracks:
            if h == hand:
                midi_notes.add(midi)

        fall = self._fall_px
        for midi in midi_notes:
            key = (hand, midi)
            prev_tracks = list(self._tracks.get(key, []))
            blobs = list(observed.get(midi, []))
            matched: list[_Track] = []
            used_blobs: set[int] = set()
            used_tracks: set[int] = set()

            pairs: list[tuple[float, int, int]] = []
            for ti, track in enumerate(prev_tracks):
                for bi, (y0, y1) in enumerate(blobs):
                    dist = self._can_match(track, y0, y1, fall)
                    if dist is not None:
                        pairs.append((dist, ti, bi))
            pairs.sort()

            for _dist, ti, bi in pairs:
                if ti in used_tracks or bi in used_blobs:
                    continue
                used_tracks.add(ti)
                used_blobs.add(bi)
                track = prev_tracks[ti]
                y0, y1 = blobs[bi]
                prev_c = track.center
                new_c = 0.5 * (y0 + y1)
                dy = new_c - prev_c
                if 1.0 < dy < 55.0:
                    self._fall_samples.append(dy)
                    if len(self._fall_samples) > 50:
                        self._fall_samples.pop(0)
                    self._fall_px = float(np.median(self._fall_samples))
                track.y0, track.y1 = y0, y1
                track.missing = 0
                self._apply_strike(track, frame_index, sounding)
                matched.append(track)

            for ti, track in enumerate(prev_tracks):
                if ti in used_tracks:
                    continue
                track.missing += 1
                if track.missing <= 1:
                    track.y0 = int(round(track.y0 + fall))
                    track.y1 = int(round(track.y1 + fall))
                    self._apply_strike(track, frame_index, sounding)
                    matched.append(track)
                elif track.sounding:
                    self._close_track(track, max(0, frame_index - 1))

            for bi, (y0, y1) in enumerate(blobs):
                if bi in used_blobs:
                    continue
                track = _Track(
                    track_id=self._alloc_id(),
                    hand=hand,
                    midi_note=midi,
                    y0=y0,
                    y1=y1,
                )
                self._apply_strike(track, frame_index, sounding)
                matched.append(track)

            if matched:
                self._tracks[key] = matched
            else:
                self._tracks.pop(key, None)

    def _apply_strike(
        self,
        track: _Track,
        frame_index: int,
        sounding: set[tuple[Hand, int]],
    ) -> None:
        touches = self._intersects_strike(track.y0, track.y1)
        if touches:
            sounding.add((track.hand, track.midi_note))
            if not track.sounding:
                track.sounding = True
                track.start_frame = frame_index
                track.occupancy_sum = 1.0
                track.frame_count = 1
            else:
                track.occupancy_sum += 1.0
                track.frame_count += 1
        elif track.sounding:
            self._close_track(track, frame_index)

    def _close_track(self, track: _Track, end_frame: int) -> None:
        if not track.sounding or track.start_frame is None:
            track.sounding = False
            track.start_frame = None
            return
        start_s = track.start_frame / max(self.fps, 1e-6)
        end_s = max(end_frame, track.start_frame) / max(self.fps, 1e-6)
        duration = end_s - start_s
        track.sounding = False
        track.start_frame = None
        if duration < self.config.min_note_duration_seconds:
            return
        conf = track.occupancy_sum / max(1, track.frame_count)
        self.completed.append(
            DetectedNote(
                midi_note=track.midi_note,
                start_seconds=start_s,
                end_seconds=end_s,
                hand=track.hand,
                velocity=self.config.default_velocity,
                confidence=float(min(1.0, conf)),
            )
        )

    def _alloc_id(self) -> int:
        self._next_id += 1
        return self._next_id


def _vertical_runs(row_on: np.ndarray, min_gap: int = 2) -> list[tuple[int, int]]:
    n = int(row_on.shape[0])
    if n == 0:
        return []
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
        if 0 < gap < min_gap and i > 0 and j < n and row_on[i - 1] and row_on[j]:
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


def _split_run_on_valleys(
    density: np.ndarray,
    y0: int,
    y1: int,
    valley_ratio: float | None = None,
    sensitivity: float | None = None,
) -> list[tuple[int, int]]:
    """
    Split a connected run where colour density dips (near-touching stacked bars
    that bloom almost merged them into one component).
    """
    if y1 - y0 < 8:
        return [(y0, y1)]
    seg = density[y0:y1]
    peak = float(seg.max())
    if peak <= 0:
        return [(y0, y1)]
    # Public control follows the UI wording: lower sensitivity means more
    # aggressive splitting. 0.62 maps closely to the former fixed 0.42 ratio.
    ratio = valley_ratio
    if ratio is None:
        ratio = 1.0 - (0.62 if sensitivity is None else sensitivity)
    ratio = float(np.clip(ratio, 0.05, 0.90))
    thr = max(0.12, peak * ratio)
    parts: list[tuple[int, int]] = []
    start = y0
    i = 2
    limit = len(seg) - 2
    while i < limit:
        if seg[i] < thr:
            j = i
            while j < limit and seg[j] < thr:
                j += 1
            # A valley is only meaningful when both sides contain a real body.
            left_peak = float(seg[max(0, i - 4):i].max(initial=0.0))
            right_peak = float(seg[j:min(len(seg), j + 4)].max(initial=0.0))
            if j - i >= 1 and min(left_peak, right_peak) >= thr * 1.35:
                end = y0 + i
                if end - start >= MIN_BLOB_HEIGHT:
                    parts.append((start, end))
                start = y0 + j
            i = max(j, i + 1)
        else:
            i += 1
    if y1 - start >= MIN_BLOB_HEIGHT:
        parts.append((start, y1))
    return parts if parts else [(y0, y1)]
