"""Tests for vertical bar-blob tracking (stacked repeats vs one long bar)."""

from __future__ import annotations

import numpy as np

from synthesia_video_to_midi.keyboard.keyboard_layout import KeyboardLayout
from synthesia_video_to_midi.models.processing_config import ProcessingConfig
from synthesia_video_to_midi.video.bar_tracker import BarBlobTracker, _vertical_runs


def _empty_mask(h: int = 120, w: int = 400) -> np.ndarray:
    return np.zeros((h, w), dtype=np.uint8)


def _paint_bar(mask: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> None:
    mask[y0:y1, x0:x1] = 255


def test_vertical_runs_keep_stacked_bars_separate():
    row = np.zeros(40, dtype=bool)
    row[5:15] = True
    row[18:28] = True  # 3px gap
    runs = _vertical_runs(row, min_gap=2)
    assert runs == [(5, 15), (18, 28)]


def test_valley_split_separates_soft_merged_bars():
    from synthesia_video_to_midi.video.bar_tracker import _split_run_on_valleys

    density = np.ones(30, dtype=np.float32)
    density[12:15] = 0.15  # soft waist between two pulses
    parts = _split_run_on_valleys(density, 0, 30, valley_ratio=0.42)
    assert len(parts) == 2


def test_gap_sensitivity_has_documented_direction():
    from synthesia_video_to_midi.video.bar_tracker import _split_run_on_valleys

    density = np.ones(30, dtype=np.float32)
    density[13:15] = 0.30
    assert len(_split_run_on_valleys(density, 0, 30, sensitivity=0.55)) == 2
    assert len(_split_run_on_valleys(density, 0, 30, sensitivity=0.75)) == 1


def test_finishing_bar_does_not_absorb_next_pulse():
    """Lower bar ending must not be matched onto the upper stacked bar."""
    layout = KeyboardLayout(0, 400, 60, 12)
    key = layout.key_for_midi(60)
    assert key is not None
    cfg = ProcessingConfig(min_note_duration_seconds=0.0)
    strike_y = 200
    y_offset = 80
    tracker = BarBlobTracker(layout, cfg, fps=20.0, strike_y=strike_y)
    xa, xb = int(key.center_x) - 3, int(key.center_x) + 4

    # Lower bar sounding
    for i in range(5):
        m = _empty_mask(120, 400)
        _paint_bar(m, xa, xb, 40, 55)  # upper waiting
        _paint_bar(m, xa, xb, 95, 120)  # lower at strike
        tracker.update(i, m, _empty_mask(120, 400), y_offset)

    # Lower gone; only upper remains (higher up) — must be a new note when it hits
    for i, top in enumerate(range(70, 121, 6)):
        m = _empty_mask(120, 400)
        _paint_bar(m, xa, xb, top, min(120, top + 22))
        tracker.update(10 + i, m, _empty_mask(120, 400), y_offset)

    notes = [n for n in tracker.finalize(40) if n.hand == "left" and n.midi_note == 60]
    assert len(notes) >= 2, f"got {len(notes)}: {notes}"


def test_two_stacked_bars_become_two_notes():
    layout = KeyboardLayout(0, 400, 60, 12)
    key = layout.key_for_midi(60)
    assert key is not None
    cfg = ProcessingConfig(min_note_duration_seconds=0.0, min_occupancy=0.2)
    strike_y = 200
    y_offset = 80
    tracker = BarBlobTracker(layout, cfg, fps=10.0, strike_y=strike_y)

    xa, xb = int(key.center_x) - 3, int(key.center_x) + 4
    # Band is relative; absolute = local + y_offset. Strike at 200 → local 120.
    # Frame 0: lower bar touching strike, upper bar above with gap
    m0 = _empty_mask(120, 400)
    _paint_bar(m0, xa, xb, 50, 70)   # upper abs 130-150
    _paint_bar(m0, xa, xb, 100, 120)  # lower abs 180-200 touching

    tracker.update(0, m0, _empty_mask(120, 400), y_offset)
    # Frame 1–3: lower bar still / finishing
    for i in range(1, 4):
        m = _empty_mask(120, 400)
        _paint_bar(m, xa, xb, 50 + i, 70 + i)
        _paint_bar(m, xa, xb, 100 + i * 2, 120)  # lower shrinks from top as it falls through
        tracker.update(i, m, _empty_mask(120, 400), y_offset)

    # Lower gone; upper approaches and touches
    for i, top in enumerate(range(80, 121, 8)):
        m = _empty_mask(120, 400)
        bottom = min(120, top + 20)
        _paint_bar(m, xa, xb, top, bottom)
        tracker.update(10 + i, m, _empty_mask(120, 400), y_offset)

    notes = tracker.finalize(30)
    left = [n for n in notes if n.hand == "left" and n.midi_note == 60]
    assert len(left) >= 2, f"expected >=2 notes, got {len(left)}: {left}"


def test_one_long_bar_stays_one_note():
    layout = KeyboardLayout(0, 400, 60, 12)
    key = layout.key_for_midi(64)
    assert key is not None
    cfg = ProcessingConfig(min_note_duration_seconds=0.0)
    strike_y = 200
    y_offset = 80
    tracker = BarBlobTracker(layout, cfg, fps=10.0, strike_y=strike_y)
    xa, xb = int(key.center_x) - 3, int(key.center_x) + 4

    # Long bar falling through strike over many frames (right hand)
    for i, top in enumerate(range(20, 100, 5)):
        m = _empty_mask(120, 400)
        _paint_bar(m, xa, xb, top, min(120, top + 50))
        empty = _empty_mask(120, 400)
        tracker.update(i, empty, m, y_offset)

    notes = tracker.finalize(40)
    right = [n for n in notes if n.hand == "right" and n.midi_note == 64]
    assert len(right) == 1, f"expected 1 long note, got {len(right)}: {right}"
