"""Tests for the note state machine (debounce / open / close)."""

from __future__ import annotations

from synthesia_video_to_midi.models.processing_config import ProcessingConfig
from synthesia_video_to_midi.video.frame_processor import NoteStateMachine


def _machine(**kwargs) -> NoteStateMachine:
    cfg = ProcessingConfig(
        min_active_frames=kwargs.get("min_active_frames", 2),
        min_inactive_frames=kwargs.get("min_inactive_frames", 2),
        min_note_duration_seconds=kwargs.get("min_note_duration_seconds", 0.05),
    )
    return NoteStateMachine(cfg, fps=kwargs.get("fps", 10.0))


def test_note_opens_after_min_active_frames():
    m = _machine(min_active_frames=2, min_inactive_frames=2, min_note_duration_seconds=0.0)
    m.update(0, {60}, set())
    assert m.completed == []
    assert ("left", 60) not in m._active
    m.update(1, {60}, set())
    assert ("left", 60) in m._active
    m.update(2, set(), set())
    m.update(3, set(), set())
    notes = m.finalize(3)
    assert len(notes) == 1
    assert notes[0].midi_note == 60
    assert notes[0].hand == "left"


def test_single_frame_flicker_ignored():
    m = _machine(min_active_frames=2, min_inactive_frames=2, min_note_duration_seconds=0.0)
    m.update(0, {60}, set())  # only one active frame
    m.update(1, set(), set())
    m.update(2, set(), set())
    notes = m.finalize(2)
    assert notes == []


def test_single_frame_gap_does_not_over_split_when_min_inactive_is_two():
    """One dark frame is flicker; with min_inactive=2 the note should continue."""
    m = _machine(min_active_frames=1, min_inactive_frames=2, min_note_duration_seconds=0.0)
    m.update(0, {60}, set(), left_occupancy={60: 1.0}, left_segments={60: (100, 140)})
    m.update(1, {60}, set(), left_occupancy={60: 1.0}, left_segments={60: (110, 150)})
    m.update(2, set(), set())  # one-frame flicker
    assert ("left", 60) in m._active
    m.update(3, {60}, set(), left_occupancy={60: 1.0}, left_segments={60: (120, 160)})
    assert len(m.completed) == 0
    m.update(4, set(), set())
    m.update(5, set(), set())
    assert len(m.finalize(5)) == 1


def test_two_frame_gap_splits_repeated_notes():
    m = _machine(min_active_frames=1, min_inactive_frames=2, min_note_duration_seconds=0.0)
    m.update(0, {60}, set())
    m.update(1, {60}, set())
    m.update(2, set(), set())
    m.update(3, set(), set())  # closes after 2 inactive
    m.update(4, {60}, set())
    m.update(5, set(), set())
    m.update(6, set(), set())
    notes = m.finalize(6)
    assert len(notes) == 2


def test_segment_top_drop_splits_repeated_notes():
    """New stacked bar: top jumps upward (smaller Y) for 2 frames → separate note."""
    m = _machine(min_active_frames=1, min_inactive_frames=1, min_note_duration_seconds=0.0)
    m.update(
        0,
        {60},
        set(),
        left_occupancy={60: 1.0},
        left_segments={60: (100, 140)},
    )
    m.update(
        1,
        {60},
        set(),
        left_occupancy={60: 1.0},
        left_segments={60: (110, 150)},  # same bar falling (top increases)
    )
    assert len(m.completed) == 0
    # New taller bar — need 2 confirming frames
    m.update(
        2,
        {60},
        set(),
        left_occupancy={60: 1.0},
        left_segments={60: (70, 160)},
    )
    assert len(m.completed) == 0  # first vote only
    m.update(
        3,
        {60},
        set(),
        left_occupancy={60: 1.0},
        left_segments={60: (72, 162)},
    )
    assert len(m.completed) == 1
    m.update(4, set(), set())
    notes = m.finalize(4)
    assert len(notes) == 2


def test_small_top_flicker_does_not_over_split():
    m = _machine(min_active_frames=1, min_inactive_frames=1, min_note_duration_seconds=0.0)
    m.update(0, {60}, set(), left_occupancy={60: 1.0}, left_segments={60: (100, 140)})
    m.update(1, {60}, set(), left_occupancy={60: 1.0}, left_segments={60: (108, 148)})
    # Noise: top jumps up only ~10px for two frames — below 28px threshold
    m.update(2, {60}, set(), left_occupancy={60: 1.0}, left_segments={60: (98, 150)})
    m.update(3, {60}, set(), left_occupancy={60: 1.0}, left_segments={60: (96, 152)})
    assert len(m.completed) == 0
    m.update(4, set(), set())
    assert len(m.finalize(4)) == 1


def test_fast_falling_bar_does_not_ghost_split():
    """A single bar that falls fast (no vertical overlap) must stay one note."""
    m = _machine(min_active_frames=1, min_inactive_frames=1, min_note_duration_seconds=0.0)
    m.update(
        0,
        set(),
        {72},
        right_occupancy={72: 1.0},
        right_segments={72: (100, 150)},
    )
    m.update(
        1,
        set(),
        {72},
        right_occupancy={72: 1.0},
        right_segments={72: (160, 210)},  # jumped down, no overlap, top increased
    )
    assert len(m.completed) == 0
    m.update(2, set(), set())
    notes = m.finalize(2)
    assert len(notes) == 1


def test_vertical_runs_split_on_real_gaps():
    from synthesia_video_to_midi.video.frame_processor import FrameProcessor
    import numpy as np

    row = np.array([1, 1, 1, 0, 0, 0, 1, 1, 1], dtype=bool)
    runs = FrameProcessor._vertical_runs(row, min_gap=2)
    assert runs == [(0, 3), (6, 9)]


def test_segments_overlap_helper():
    from synthesia_video_to_midi.video.frame_processor import segments_overlap

    assert segments_overlap((10, 20), (15, 25))
    assert not segments_overlap((10, 20), (20, 30))
    assert not segments_overlap((10, 20), (25, 40))


def test_short_notes_discarded():
    # fps=10 → 0.1s per frame; need duration >= 0.25s
    m = _machine(
        min_active_frames=1,
        min_inactive_frames=1,
        min_note_duration_seconds=0.25,
        fps=10.0,
    )
    m.update(0, {60}, set())
    m.update(1, set(), set())  # duration 0.1s → discarded
    assert m.completed == []


def test_finalize_closes_active_notes():
    m = _machine(min_active_frames=1, min_inactive_frames=2, min_note_duration_seconds=0.0)
    m.update(0, set(), {72})
    assert ("right", 72) in m._active
    notes = m.finalize(10)
    assert len(notes) == 1
    assert notes[0].hand == "right"
    assert notes[0].midi_note == 72
    assert notes[0].end_seconds == 1.0  # frame 10 / fps 10


def test_left_and_right_independent():
    m = _machine(min_active_frames=1, min_inactive_frames=1, min_note_duration_seconds=0.0)
    m.update(0, {60}, {60})
    m.update(1, set(), set())
    notes = m.finalize(1)
    assert len(notes) == 2
    hands = {n.hand for n in notes}
    assert hands == {"left", "right"}
