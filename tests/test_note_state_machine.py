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


def test_single_frame_gap_does_not_close_note():
    m = _machine(min_active_frames=2, min_inactive_frames=2, min_note_duration_seconds=0.0)
    m.update(0, {60}, set())
    m.update(1, {60}, set())  # opens
    m.update(2, set(), set())  # one inactive — should not close yet
    assert ("left", 60) in m._active
    m.update(3, {60}, set())  # resume
    assert ("left", 60) in m._active
    m.update(4, set(), set())
    m.update(5, set(), set())
    notes = m.finalize(5)
    assert len(notes) == 1
    assert notes[0].start_seconds == 0.0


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
