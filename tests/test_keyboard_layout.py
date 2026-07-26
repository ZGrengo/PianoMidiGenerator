"""Tests for KeyboardLayout geometry and note mapping."""

from __future__ import annotations

import pytest

from synthesia_video_to_midi.keyboard.keyboard_layout import (
    KeyboardLayout,
    is_black_key,
    is_white_key,
)
from synthesia_video_to_midi.keyboard.note_mapper import NoteMapper
from synthesia_video_to_midi.models.calibration import midi_to_name


def test_key_range_generation_61_keys():
    layout = KeyboardLayout(0, 610, lowest_midi_note=36, key_count=61)
    assert len(layout.keys) == 61
    assert layout.keys[0].midi_note == 36
    assert layout.keys[-1].midi_note == 96
    assert layout.keys[0].name == midi_to_name(36)


def test_white_keys_have_uniform_width():
    layout = KeyboardLayout(100, 700, lowest_midi_note=60, key_count=12)  # one octave C-B
    whites = [k for k in layout.keys if not k.is_black]
    widths = [k.width for k in whites]
    assert len(whites) == 7
    assert max(widths) - min(widths) <= 1  # rounding tolerance


def test_black_keys_narrower_and_between_whites():
    layout = KeyboardLayout(0, 700, lowest_midi_note=60, key_count=12)
    c = layout.key_for_midi(60)
    csharp = layout.key_for_midi(61)
    d = layout.key_for_midi(62)
    assert c is not None and csharp is not None and d is not None
    assert is_white_key(60) and is_black_key(61) and is_white_key(62)
    assert csharp.width < c.width
    assert c.center_x < csharp.center_x < d.center_x


def test_x_to_midi_nearest_key():
    layout = KeyboardLayout(0, 700, lowest_midi_note=60, key_count=12)
    mapper = NoteMapper(layout)
    for key in layout.keys:
        mapped = mapper.map_x_to_note(key.center_x)
        assert mapped is not None
        assert mapped.midi_note == key.midi_note


def test_black_key_preferred_when_inside_region():
    layout = KeyboardLayout(0, 700, lowest_midi_note=60, key_count=12)
    csharp = layout.key_for_midi(61)
    assert csharp is not None
    mapped = layout.nearest_key(csharp.center_x, prefer_black_overlap=True)
    assert mapped is not None
    assert mapped.midi_note == 61


def test_invalid_bounds_raise():
    with pytest.raises(ValueError):
        KeyboardLayout(100, 100, 60, 12)
    with pytest.raises(ValueError):
        KeyboardLayout(0, 100, 60, 0)
