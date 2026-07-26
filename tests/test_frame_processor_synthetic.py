"""Integration-style tests with synthetic frames (no large videos)."""

from __future__ import annotations

import numpy as np

from synthesia_video_to_midi.keyboard.keyboard_layout import KeyboardLayout
from synthesia_video_to_midi.models.calibration import Calibration
from synthesia_video_to_midi.models.processing_config import ProcessingConfig
from synthesia_video_to_midi.video.frame_processor import FrameProcessor, NoteStateMachine


def _make_frame(width: int = 200, height: int = 80) -> np.ndarray:
    """BGR frame with a blue left bar and red right bar above the keyboard line."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (30, 30, 30)
    # Detection stripe just above y=60
    # Left bar around x=40 (blue-ish BGR), right bar around x=140 (red-ish BGR)
    frame[54:60, 35:50] = (255, 80, 40)   # left — bluish
    frame[54:60, 130:150] = (40, 40, 255)  # right — reddish
    return frame


def test_frame_processor_detects_hands_on_synthetic_image():
    frame = _make_frame()
    # Sample approximate HSV by converting the painted patches
    import cv2

    left_hsv = tuple(int(x) for x in cv2.cvtColor(frame[54:60, 35:50], cv2.COLOR_BGR2HSV).mean(axis=(0, 1)))
    right_hsv = tuple(int(x) for x in cv2.cvtColor(frame[54:60, 130:150], cv2.COLOR_BGR2HSV).mean(axis=(0, 1)))

    cal = Calibration(
        detection_y=60,
        keyboard_x_start=0,
        keyboard_x_end=200,
        lowest_midi_note=60,
        key_count=12,
        left_hand_hsv=left_hsv,
        right_hand_hsv=right_hsv,
        hue_tolerance=15,
        saturation_tolerance=80,
        value_tolerance=80,
        stripe_thickness=5,
    )
    layout = KeyboardLayout(0, 200, 60, 12)
    processor = FrameProcessor(cal, layout, ProcessingConfig(min_occupancy=0.2))
    result = processor.process_frame(frame)
    assert len(result.left_active) >= 1
    assert len(result.right_active) >= 1


def test_calibration_json_roundtrip(tmp_path):
    cal = Calibration(
        detection_y=100,
        keyboard_x_start=10,
        keyboard_x_end=900,
        lowest_midi_note=36,
        key_count=61,
        left_hand_hsv=(100, 200, 200),
        right_hand_hsv=(10, 200, 200),
        start_frame=5,
        end_frame=500,
    )
    path = tmp_path / "cal.json"
    cal.save_json(path)
    loaded = Calibration.load_json(path)
    assert loaded.detection_y == 100
    assert loaded.left_hand_hsv == (100, 200, 200)
    assert loaded.right_hand_hsv == (10, 200, 200)
    assert loaded.key_count == 61
    assert loaded.is_complete()


def test_state_machine_on_synthetic_sequence():
    cfg = ProcessingConfig(
        min_active_frames=2,
        min_inactive_frames=2,
        min_note_duration_seconds=0.0,
    )
    m = NoteStateMachine(cfg, fps=10.0)
    # Activate left note 60 for several frames
    for i in range(5):
        m.update(i, {60}, set(), {60: 0.8}, {})
    for i in range(5, 8):
        m.update(i, set(), set(), {}, {})
    notes = m.finalize(7)
    assert len(notes) == 1
    assert notes[0].midi_note == 60
