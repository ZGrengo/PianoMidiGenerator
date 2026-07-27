"""HSV color matching utilities."""

from __future__ import annotations

import numpy as np

# Synthesia bars are neon; key highlights / UI chrome are much less saturated.
NEON_SAT_FLOOR = 85
NEON_VAL_FLOOR = 55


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

    Saturation keeps a high floor so raising Saturation± does not suddenly match
    pale blue/green key glows (a common false-positive on Synthesia videos).
    """
    h, s, v = cv2_split_safe(hsv_image)
    th, ts, tv = target

    low = th - hue_tol
    high = th + hue_tol
    if low < 0:
        h_ok = (h >= (low + 180)) | (h <= high)
    elif high > 179:
        h_ok = (h >= low) | (h <= (high - 180))
    else:
        h_ok = (h >= low) & (h <= high)

    # Floor is relative to the sampled bar colour so pastel/light blues (common
    # for left-hand Synthesia notes) still match, while pale key glows do not.
    # Absolute neon floor alone rejected many real left-hand bars (S≈100–120).
    relative_floor = max(50, int(round(ts * 0.55)))
    s_min = max(relative_floor, ts - sat_tol)
    s_max = min(255, ts + sat_tol)
    v_min = max(NEON_VAL_FLOOR, tv - val_tol)
    v_max = 255  # bars often get brighter near the keyboard

    if s_min > s_max:
        s_min = max(0, s_max - 1)

    s_ok = (s >= s_min) & (s <= s_max)
    v_ok = (v >= v_min) & (v <= v_max)
    # Impact "bloom"/flash is near-white; never treat it as a bar body.
    not_bloom = ~((v >= 245) & (s < max(45, int(ts * 0.45))))

    mask = (h_ok & s_ok & v_ok & not_bloom).astype(np.uint8) * 255
    return mask


def cv2_split_safe(hsv_image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split HSV channels without importing cv2 at module top for testability."""
    if hsv_image.ndim != 3 or hsv_image.shape[2] != 3:
        raise ValueError("Expected HxWx3 HSV image.")
    return hsv_image[:, :, 0], hsv_image[:, :, 1], hsv_image[:, :, 2]


def sample_hsv_at(bgr_image: np.ndarray, x: int, y: int, radius: int = 4) -> tuple[int, int, int]:
    """
    Sample HSV around (x, y), preferring saturated pixels so the dark background
    does not pull the average towards grey.
    """
    import cv2

    h_img, w_img = bgr_image.shape[:2]
    x0 = max(0, x - radius)
    x1 = min(w_img, x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(h_img, y + radius + 1)
    patch = bgr_image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)

    sat = hsv[:, 1]
    colourful = hsv
    if float(sat.max()) >= 40.0:
        threshold = max(40.0, float(np.percentile(sat, 55)))
        selected = hsv[sat >= threshold]
        if len(selected) > 0:
            colourful = selected

    sat_mean = float(colourful[:, 1].mean())
    val_mean = float(colourful[:, 2].mean())

    hues = colourful[:, 0] * (2.0 * np.pi / 180.0)
    mean_h = (np.arctan2(np.sin(hues).mean(), np.cos(hues).mean()) * (180.0 / (2.0 * np.pi))) % 180.0
    return int(round(mean_h)), int(round(sat_mean)), int(round(val_mean))
