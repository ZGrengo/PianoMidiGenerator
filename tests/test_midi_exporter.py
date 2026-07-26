"""Tests for MIDI timing and multi-track export."""

from __future__ import annotations

import mido

from synthesia_video_to_midi.midi.midi_exporter import (
    DEFAULT_BPM,
    TICKS_PER_BEAT,
    MidiExporter,
    seconds_to_ticks,
)
from synthesia_video_to_midi.models.detected_note import DetectedNote


def test_seconds_to_ticks_at_120_bpm():
    # At 120 BPM, 1 beat = 0.5s; 480 ticks/beat → 1s = 960 ticks
    assert seconds_to_ticks(1.0, bpm=120, ticks_per_beat=480) == 960
    assert seconds_to_ticks(0.5, bpm=120, ticks_per_beat=480) == 480
    assert seconds_to_ticks(0.0) == 0


def test_midi_has_two_hand_tracks(tmp_path):
    notes = [
        DetectedNote(60, 0.0, 0.5, "left", velocity=90, confidence=0.8),
        DetectedNote(64, 0.25, 0.75, "right", velocity=90, confidence=0.7),
        DetectedNote(67, 0.5, 1.0, "right", velocity=90, confidence=0.9),
    ]
    exporter = MidiExporter(bpm=DEFAULT_BPM, ticks_per_beat=TICKS_PER_BEAT)
    mid = exporter.build_midi(notes, song_name="TestSong")

    assert mid.type == 1
    assert mid.ticks_per_beat == 480
    assert len(mid.tracks) == 3

    names = []
    for track in mid.tracks:
        for msg in track:
            if msg.type == "track_name":
                names.append(msg.name)
                break
    assert names[0] == "TestSong"
    assert "Left Hand" in names
    assert "Right Hand" in names

    left_track = mid.tracks[1]
    right_track = mid.tracks[2]
    left_notes = [m for m in left_track if m.type == "note_on" and m.velocity > 0]
    right_notes = [m for m in right_track if m.type == "note_on" and m.velocity > 0]
    assert len(left_notes) == 1
    assert len(right_notes) == 2
    assert left_notes[0].channel == 0
    assert right_notes[0].channel == 1

    out = tmp_path / "test.mid"
    exporter.export(notes, out, song_name="TestSong")
    assert out.exists()
    loaded = mido.MidiFile(str(out))
    assert len(loaded.tracks) == 3


def test_note_events_are_chronological():
    notes = [
        DetectedNote(60, 1.0, 2.0, "left"),
        DetectedNote(62, 0.0, 0.5, "left"),
    ]
    mid = MidiExporter().build_midi(notes, song_name="Order")
    track = mid.tracks[1]
    abs_time = 0
    times = []
    for msg in track:
        abs_time += msg.time
        if msg.type in ("note_on", "note_off"):
            times.append(abs_time)
    assert times == sorted(times)
