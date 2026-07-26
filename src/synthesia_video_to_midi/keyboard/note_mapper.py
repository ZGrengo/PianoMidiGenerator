"""Helpers to map detection results onto keyboard notes."""

from __future__ import annotations

from synthesia_video_to_midi.keyboard.keyboard_layout import KeyRegion, KeyboardLayout


class NoteMapper:
    """Thin wrapper around KeyboardLayout for assigning bars to notes."""

    def __init__(self, layout: KeyboardLayout) -> None:
        self.layout = layout

    def map_x_to_note(self, x: float) -> KeyRegion | None:
        return self.layout.nearest_key(x)

    def all_keys(self) -> list[KeyRegion]:
        return list(self.layout.keys)
