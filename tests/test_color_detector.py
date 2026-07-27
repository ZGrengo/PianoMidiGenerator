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


def test_build_hsv_mask_rejects_pale_key_glow_even_with_high_sat_tol():
    """Pale blue key highlights must not match a neon bar colour."""
    img = np.zeros((4, 8, 3), dtype=np.uint8)
    # Pale bluish glow (low saturation) like an illuminated key
    img[:, :] = (100, 40, 180)  # H≈100, S low, V high-ish
    neon_target = (100, 200, 200)
    mask = build_hsv_mask(img, neon_target, hue_tol=15, sat_tol=120, val_tol=80)
    assert np.all(mask == 0)


def test_build_hsv_mask_accepts_moderate_sat_left_hand_blue():
    """Left-hand Synthesia blues are often only moderately saturated (~100–120)."""
    img = np.zeros((4, 8, 3), dtype=np.uint8)
    img[:, :] = (105, 95, 200)
    target = (105, 109, 208)
    mask = build_hsv_mask(img, target, hue_tol=12, sat_tol=70, val_tol=80)
    assert np.all(mask == 255)


def test_build_hsv_mask_rejects_white_bloom():
    img = np.zeros((4, 8, 3), dtype=np.uint8)
    img[:, :] = (105, 20, 250)  # washed-out flash
    target = (105, 109, 208)
    mask = build_hsv_mask(img, target, hue_tol=18, sat_tol=120, val_tol=85)
    assert np.all(mask == 0)


def test_build_hsv_mask_accepts_neon_bar():
    img = np.zeros((4, 8, 3), dtype=np.uint8)
    img[:, :] = (100, 200, 200)
    mask = build_hsv_mask(img, (100, 200, 200), hue_tol=12, sat_tol=70, val_tol=80)
    assert np.all(mask == 255)
