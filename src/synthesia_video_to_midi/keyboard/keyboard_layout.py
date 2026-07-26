"""Realistic piano keyboard geometry for visible key range."""

from __future__ import annotations

from dataclasses import dataclass

from synthesia_video_to_midi.models.calibration import midi_to_name


def is_black_key(midi_note: int) -> bool:
    return (midi_note % 12) in {1, 3, 6, 8, 10}


def is_white_key(midi_note: int) -> bool:
    return not is_black_key(midi_note)


@dataclass(frozen=True)
class KeyRegion:
    midi_note: int
    name: str
    center_x: float
    x_start: int
    x_end: int
    is_black: bool

    @property
    def width(self) -> int:
        return max(0, self.x_end - self.x_start)


class KeyboardLayout:
    """
    Build approximate horizontal regions for each visible key.

    White keys share equal width across the keyboard span.
    Black keys are narrower and centered between adjacent white keys.
    """

    # Relative black-key width as a fraction of white-key width
    BLACK_WIDTH_RATIO = 0.55

    def __init__(
        self,
        x_start: int,
        x_end: int,
        lowest_midi_note: int,
        key_count: int,
    ) -> None:
        if x_end <= x_start:
            raise ValueError("Keyboard x_end must be greater than x_start.")
        if key_count < 1:
            raise ValueError("key_count must be at least 1.")
        if lowest_midi_note < 0 or lowest_midi_note + key_count - 1 > 127:
            raise ValueError("MIDI note range must fit within 0-127.")

        self.x_start = int(x_start)
        self.x_end = int(x_end)
        self.lowest_midi_note = int(lowest_midi_note)
        self.key_count = int(key_count)
        self.keys: list[KeyRegion] = self._build()

    def _build(self) -> list[KeyRegion]:
        midi_notes = list(
            range(self.lowest_midi_note, self.lowest_midi_note + self.key_count)
        )
        white_notes = [n for n in midi_notes if is_white_key(n)]
        if not white_notes:
            # Degenerate range of only black keys — fall back to equal spacing
            return self._equal_spacing(midi_notes)

        span = float(self.x_end - self.x_start)
        white_width = span / len(white_notes)

        white_regions: dict[int, KeyRegion] = {}
        for i, note in enumerate(white_notes):
            x0 = self.x_start + i * white_width
            x1 = self.x_start + (i + 1) * white_width
            white_regions[note] = KeyRegion(
                midi_note=note,
                name=midi_to_name(note),
                center_x=(x0 + x1) / 2.0,
                x_start=int(round(x0)),
                x_end=int(round(x1)),
                is_black=False,
            )

        black_width = white_width * self.BLACK_WIDTH_RATIO
        black_regions: dict[int, KeyRegion] = {}

        for note in midi_notes:
            if not is_black_key(note):
                continue
            # Place between previous and next white key centers when possible
            left_white = note - 1
            right_white = note + 1
            # Walk to nearest whites in the visible set
            while left_white >= self.lowest_midi_note and is_black_key(left_white):
                left_white -= 1
            while (
                right_white < self.lowest_midi_note + self.key_count
                and is_black_key(right_white)
            ):
                right_white += 1

            if left_white in white_regions and right_white in white_regions:
                center = (
                    white_regions[left_white].center_x + white_regions[right_white].center_x
                ) / 2.0
            elif left_white in white_regions:
                center = white_regions[left_white].x_end
            elif right_white in white_regions:
                center = white_regions[right_white].x_start
            else:
                # Fallback: proportional position in span
                idx = note - self.lowest_midi_note
                center = self.x_start + (idx + 0.5) * (span / self.key_count)

            x0 = center - black_width / 2.0
            x1 = center + black_width / 2.0
            black_regions[note] = KeyRegion(
                midi_note=note,
                name=midi_to_name(note),
                center_x=center,
                x_start=int(round(x0)),
                x_end=int(round(x1)),
                is_black=True,
            )

        regions = []
        for note in midi_notes:
            if note in white_regions:
                regions.append(white_regions[note])
            else:
                regions.append(black_regions[note])
        return regions

    def _equal_spacing(self, midi_notes: list[int]) -> list[KeyRegion]:
        span = float(self.x_end - self.x_start)
        width = span / len(midi_notes)
        regions: list[KeyRegion] = []
        for i, note in enumerate(midi_notes):
            x0 = self.x_start + i * width
            x1 = self.x_start + (i + 1) * width
            regions.append(
                KeyRegion(
                    midi_note=note,
                    name=midi_to_name(note),
                    center_x=(x0 + x1) / 2.0,
                    x_start=int(round(x0)),
                    x_end=int(round(x1)),
                    is_black=is_black_key(note),
                )
            )
        return regions

    def key_for_midi(self, midi_note: int) -> KeyRegion | None:
        for key in self.keys:
            if key.midi_note == midi_note:
                return key
        return None

    def nearest_key(self, x: float, prefer_black_overlap: bool = True) -> KeyRegion | None:
        """Map a horizontal coordinate to the nearest compatible key."""
        if not self.keys:
            return None

        # Prefer black keys when x falls inside their narrower region
        if prefer_black_overlap:
            for key in self.keys:
                if key.is_black and key.x_start <= x < key.x_end:
                    return key

        best: KeyRegion | None = None
        best_dist = float("inf")
        for key in self.keys:
            dist = abs(key.center_x - x)
            if dist < best_dist:
                best_dist = dist
                best = key
        return best
