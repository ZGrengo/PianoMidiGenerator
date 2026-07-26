"""Tests for HSV color matching including hue wrap-around."""

from __future__ import annotations

import numpy as np

from synthesia_video_to_midi.video.color_detector import (
    build_hsv_mask,
    hue_distance,
    hsv_in_range,
)


def test_hue_distance_linear():
    assert hue_distance(10, 20) == 10
    assert hue_distance(20, 10) == 10


def test_hue_distance_wraparound():
    assert hue_distance(5, 175) == 10
    assert hue_distance(0, 179) == 1
    assert hue_distance(179, 0) == 1


def test_hsv_in_range_basic():
    assert hsv_in_range((100, 200, 200), (100, 200, 200), 10, 40, 40)
    assert not hsv_in_range((100, 200, 200), (130, 200, 200), 10, 40, 40)


def test_hsv_in_range_wraparound():
    assert hsv_in_range((2, 180, 180), (178, 180, 180), 8, 40, 40)
    assert not hsv_in_range((20, 180, 180), (178, 180, 180), 5, 40, 40)


def test_build_hsv_mask_detects_target_color():
    # Synthetic HSV image: left half matches red-ish hue near 0, right half different
    img = np.zeros((4, 20, 3), dtype=np.uint8)
    img[:, :10] = (2, 200, 200)
    img[:, 10:] = (90, 200, 200)
    mask = build_hsv_mask(img, (0, 200, 200), hue_tol=8, sat_tol=40, val_tol=40)
    assert mask[:, :10].mean() == 255
    assert mask[:, 10:].mean() == 0


def test_build_hsv_mask_wraparound():
    img = np.zeros((2, 4, 3), dtype=np.uint8)
    img[:, :] = (178, 200, 200)
    mask = build_hsv_mask(img, (2, 200, 200), hue_tol=8, sat_tol=40, val_tol=40)
    assert np.all(mask == 255)
