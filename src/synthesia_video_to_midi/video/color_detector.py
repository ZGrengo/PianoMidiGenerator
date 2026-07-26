"""HSV color matching utilities."""

from __future__ import annotations

import numpy as np


def hue_distance(h1: int | float, h2: int | float) -> float:
    """Circular hue distance for OpenCV HSV (hue range 0-179)."""
    dh = abs(float(h1) - float(h2))
    return min(dh, 180.0 - dh)


def hsv_in_range(
    hsv: tuple[int, int, int],
    target: tuple[int, int, int],
    hue_tol: int,
    sat_tol: int,
    val_tol: int,
) -> bool:
    """Return True if hsv is within tolerances of target (circular hue)."""
    h, s, v = hsv
    th, ts, tv = target
    return (
        hue_distance(h, th) <= hue_tol
        and abs(s - ts) <= sat_tol
        and abs(v - tv) <= val_tol
    )


def build_hsv_mask(
    hsv_image: np.ndarray,
    target: tuple[int, int, int],
    hue_tol: int,
    sat_tol: int,
    val_tol: int,
) -> np.ndarray:
    """
    Build a binary mask for pixels matching target HSV.

    Handles hue wrap-around near 0/179.
    """
    h, s, v = cv2_split_safe(hsv_image)
    th, ts, tv = target

    # Saturation / value are linear
    s_ok = (s >= max(0, ts - sat_tol)) & (s <= min(255, ts + sat_tol))
    v_ok = (v >= max(0, tv - val_tol)) & (v <= min(255, tv + val_tol))

    # Hue is circular on 0-179
    low = th - hue_tol
    high = th + hue_tol
    if low < 0:
        h_ok = (h >= (low + 180)) | (h <= high)
    elif high > 179:
        h_ok = (h >= low) | (h <= (high - 180))
    else:
        h_ok = (h >= low) & (h <= high)

    mask = (h_ok & s_ok & v_ok).astype(np.uint8) * 255
    return mask


def cv2_split_safe(hsv_image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split HSV channels without importing cv2 at module top for testability."""
    if hsv_image.ndim != 3 or hsv_image.shape[2] != 3:
        raise ValueError("Expected HxWx3 HSV image.")
    return hsv_image[:, :, 0], hsv_image[:, :, 1], hsv_image[:, :, 2]


def sample_hsv_at(bgr_image: np.ndarray, x: int, y: int, radius: int = 2) -> tuple[int, int, int]:
    """Average HSV in a small neighborhood around (x, y)."""
    import cv2

    h_img, w_img = bgr_image.shape[:2]
    x0 = max(0, x - radius)
    x1 = min(w_img, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(h_img, y + radius + 1)
    patch = bgr_image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    mean = hsv.reshape(-1, 3).mean(axis=0)
    return int(round(mean[0])), int(round(mean[1])), int(round(mean[2]))
