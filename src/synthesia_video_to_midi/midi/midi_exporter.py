"""Export DetectedNote lists to a Synthesia-compatible MIDI file."""

from __future__ import annotations

import logging
from pathlib import Path

import mido

from synthesia_video_to_midi.models.detected_note import DetectedNote

logger = logging.getLogger(__name__)

TICKS_PER_BEAT = 480
DEFAULT_BPM = 120
LEFT_CHANNEL = 0
RIGHT_CHANNEL = 1
ACOUSTIC_GRAND_PIANO = 0


def seconds_to_ticks(seconds: float, bpm: float = DEFAULT_BPM, ticks_per_beat: int = TICKS_PER_BEAT) -> int:
    """Convert real-time seconds to MIDI ticks at a fixed tempo."""
    beats = seconds * (bpm / 60.0)
    return int(round(beats * ticks_per_beat))


class MidiExporter:
    """Build a multi-track Type-1 MIDI from detected notes."""

    def __init__(
        self,
        bpm: float = DEFAULT_BPM,
        ticks_per_beat: int = TICKS_PER_BEAT,
    ) -> None:
        self.bpm = bpm
        self.ticks_per_beat = ticks_per_beat

    def export(
        self,
        notes: list[DetectedNote],
        output_path: str | Path,
        song_name: str = "Untitled",
    ) -> Path:
        output_path = Path(output_path)
        mid = self.build_midi(notes, song_name=song_name)
        try:
            mid.save(str(output_path))
        except OSError as exc:
            logger.exception("Failed to write MIDI file to %s", output_path)
            raise OSError(f"Could not write MIDI file: {output_path}") from exc
        logger.info("Exported %d notes to %s", len(notes), output_path)
        return output_path

    def build_midi(
        self,
        notes: list[DetectedNote],
        song_name: str = "Untitled",
    ) -> mido.MidiFile:
        mid = mido.MidiFile(type=1, ticks_per_beat=self.ticks_per_beat)

        meta = mido.MidiTrack()
        mid.tracks.append(meta)
        meta.append(mido.MetaMessage("track_name", name=song_name, time=0))
        meta.append(
            mido.MetaMessage(
                "set_tempo",
                tempo=mido.bpm2tempo(self.bpm),
                time=0,
            )
        )
        meta.append(mido.MetaMessage("end_of_track", time=0))

        left_notes = [n for n in notes if n.hand == "left"]
        right_notes = [n for n in notes if n.hand == "right"]

        mid.tracks.append(
            self._build_hand_track(left_notes, "Left Hand", LEFT_CHANNEL)
        )
        mid.tracks.append(
            self._build_hand_track(right_notes, "Right Hand", RIGHT_CHANNEL)
        )
        return mid

    def _build_hand_track(
        self,
        notes: list[DetectedNote],
        track_name: str,
        channel: int,
    ) -> mido.MidiTrack:
        track = mido.MidiTrack()
        track.append(mido.MetaMessage("track_name", name=track_name, time=0))
        track.append(
            mido.Message(
                "program_change",
                program=ACOUSTIC_GRAND_PIANO,
                channel=channel,
                time=0,
            )
        )

        events: list[tuple[int, mido.Message]] = []
        for note in notes:
            start_tick = max(0, seconds_to_ticks(note.start_seconds, self.bpm, self.ticks_per_beat))
            end_tick = max(
                start_tick + 1,
                seconds_to_ticks(note.end_seconds, self.bpm, self.ticks_per_beat),
            )
            velocity = max(1, min(127, int(note.velocity)))
            events.append(
                (
                    start_tick,
                    mido.Message(
                        "note_on",
                        note=note.midi_note,
                        velocity=velocity,
                        channel=channel,
                        time=0,
                    ),
                )
            )
            events.append(
                (
                    end_tick,
                    mido.Message(
                        "note_off",
                        note=note.midi_note,
                        velocity=0,
                        channel=channel,
                        time=0,
                    ),
                )
            )

        # Sort by tick; note_off before note_on at same tick for same pitch stability
        events.sort(key=lambda item: (item[0], 0 if item[1].type == "note_off" else 1))

        last_tick = 0
        for tick, message in events:
            delta = tick - last_tick
            message.time = max(0, delta)
            track.append(message)
            last_tick = tick

        track.append(mido.MetaMessage("end_of_track", time=0))
        return track
