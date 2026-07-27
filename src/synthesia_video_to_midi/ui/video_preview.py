"""Video frame preview with calibration overlays."""

from __future__ import annotations

from enum import Enum, auto

import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap, QMouseEvent
from PySide6.QtWidgets import QLabel, QSizePolicy

from synthesia_video_to_midi.keyboard.keyboard_layout import KeyboardLayout
from synthesia_video_to_midi.models.calibration import Calibration
from synthesia_video_to_midi.video.frame_processor import FrameDetectionResult


class CalibrationMode(Enum):
    NONE = auto()
    DETECTION_LINE = auto()
    KEYBOARD_LEFT = auto()
    KEYBOARD_RIGHT = auto()
    LEFT_COLOR = auto()
    RIGHT_COLOR = auto()


class VideoPreview(QLabel):
    """Displays a video frame and collects calibration clicks."""

    point_clicked = Signal(int, int, object)  # x, y, CalibrationMode
    color_sampled = Signal(object, object)  # Hand literal, HSV tuple

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background-color: #1a1a1a; color: #aaa;")
        self.setText("Open a video to begin")
        self.setMouseTracking(True)

        self._frame_bgr: np.ndarray | None = None
        self._calibration = Calibration()
        self._mode = CalibrationMode.NONE
        self._layout: KeyboardLayout | None = None
        self._detection: FrameDetectionResult | None = None
        self._scale = 1.0
        self._offset_x = 0
        self._offset_y = 0

    @property
    def frame_bgr(self) -> np.ndarray | None:
        return self._frame_bgr

    @property
    def mode(self) -> CalibrationMode:
        return self._mode

    def set_mode(self, mode: CalibrationMode) -> None:
        self._mode = mode
        hints = {
            CalibrationMode.NONE: "",
            CalibrationMode.DETECTION_LINE: "Click to set detection line (Y)",
            CalibrationMode.KEYBOARD_LEFT: "Click left keyboard edge",
            CalibrationMode.KEYBOARD_RIGHT: "Click right keyboard edge",
            CalibrationMode.LEFT_COLOR: "Click a left-hand bar to sample color",
            CalibrationMode.RIGHT_COLOR: "Click a right-hand bar to sample color",
        }
        if mode != CalibrationMode.NONE:
            self.setToolTip(hints[mode])
        else:
            self.setToolTip("")

    def set_calibration(self, calibration: Calibration) -> None:
        self._calibration = calibration
        self._rebuild_layout()
        self.refresh()

    def set_detection(self, detection: FrameDetectionResult | None) -> None:
        self._detection = detection
        self.refresh()

    def show_frame(self, frame_bgr: np.ndarray) -> None:
        self._frame_bgr = frame_bgr.copy()
        self._rebuild_layout()
        self.refresh()

    def _rebuild_layout(self) -> None:
        cal = self._calibration
        self._layout = None
        if (
            cal.keyboard_x_start is not None
            and cal.keyboard_x_end is not None
            and cal.keyboard_x_end > cal.keyboard_x_start
            and cal.key_count > 0
        ):
            try:
                self._layout = KeyboardLayout(
                    cal.keyboard_x_start,
                    cal.keyboard_x_end,
                    cal.lowest_midi_note,
                    cal.key_count,
                )
            except ValueError:
                self._layout = None

    def refresh(self) -> None:
        if self._frame_bgr is None:
            return
        display = self._draw_overlays(self._frame_bgr.copy())
        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._scale = scaled.width() / w if w else 1.0
        self._offset_x = (self.width() - scaled.width()) // 2
        self._offset_y = (self.height() - scaled.height()) // 2
        self.setPixmap(scaled)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.refresh()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._frame_bgr is None or event.button() != Qt.MouseButton.LeftButton:
            return
        fx, fy = self._widget_to_frame(event.position().x(), event.position().y())
        if fx is None:
            return

        mode = self._mode
        # Sample color before emitting other signals so handlers cannot clear the mode first.
        if mode in (CalibrationMode.LEFT_COLOR, CalibrationMode.RIGHT_COLOR):
            from synthesia_video_to_midi.video.color_detector import sample_hsv_at

            hsv = sample_hsv_at(self._frame_bgr, fx, fy)
            hand = "left" if mode == CalibrationMode.LEFT_COLOR else "right"
            self.color_sampled.emit(hand, hsv)
            return

        self.point_clicked.emit(fx, fy, mode)

    def _widget_to_frame(self, wx: float, wy: float) -> tuple[int, int] | tuple[None, None]:
        if self._frame_bgr is None or self._scale <= 0:
            return None, None
        fx = int((wx - self._offset_x) / self._scale)
        fy = int((wy - self._offset_y) / self._scale)
        h, w = self._frame_bgr.shape[:2]
        if not (0 <= fx < w and 0 <= fy < h):
            return None, None
        return fx, fy

    def _draw_overlays(self, frame: np.ndarray) -> np.ndarray:
        cal = self._calibration
        h, w = frame.shape[:2]

        # Detection line — stripe is the band ABOVE the yellow line
        if cal.detection_y is not None:
            y = int(cal.detection_y)
            thickness = max(2, min(7, cal.stripe_thickness))
            cv2.line(frame, (0, y), (w, y), (0, 255, 255), 1)
            cv2.rectangle(
                frame,
                (0, max(0, y - thickness)),
                (w, y),
                (0, 200, 200),
                1,
            )

        # Keyboard bounds
        if cal.keyboard_x_start is not None:
            x = int(cal.keyboard_x_start)
            cv2.line(frame, (x, 0), (x, h), (0, 255, 0), 2)
        if cal.keyboard_x_end is not None:
            x = int(cal.keyboard_x_end)
            cv2.line(frame, (x, 0), (x, h), (0, 255, 0), 2)

        # Key centers / regions
        if self._layout is not None and cal.detection_y is not None:
            y = int(cal.detection_y)
            for key in self._layout.keys:
                color = (80, 80, 80) if not key.is_black else (40, 40, 120)
                cv2.line(
                    frame,
                    (int(key.center_x), y - 12),
                    (int(key.center_x), y),
                    color,
                    1,
                )

        # Sampled hand colors swatches near top-left
        if cal.left_hand_hsv is not None:
            bgr = self._hsv_to_bgr(cal.left_hand_hsv)
            cv2.rectangle(frame, (10, 10), (50, 40), bgr, -1)
            cv2.putText(frame, "L", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        if cal.right_hand_hsv is not None:
            bgr = self._hsv_to_bgr(cal.right_hand_hsv)
            cv2.rectangle(frame, (60, 10), (100, 40), bgr, -1)
            cv2.putText(frame, "R", (68, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Raw mask hits along the detection stripe (debug aid for colour matching)
        if self._detection is not None and cal.detection_y is not None:
            y = int(cal.detection_y)
            if self._detection.left_hit_columns:
                for x in self._detection.left_hit_columns:
                    cv2.circle(frame, (int(x), y - 3), 2, (255, 120, 0), -1)
            if self._detection.right_hit_columns:
                for x in self._detection.right_hit_columns:
                    cv2.circle(frame, (int(x), y + 3), 2, (0, 200, 0), -1)

        # Active notes on current frame
        if self._detection is not None and self._layout is not None and cal.detection_y is not None:
            y = int(cal.detection_y)
            for note in self._detection.left_active:
                key = self._layout.key_for_midi(note)
                if key:
                    cv2.circle(frame, (int(key.center_x), y - 18), 5, (255, 100, 50), -1)
            for note in self._detection.right_active:
                key = self._layout.key_for_midi(note)
                if key:
                    cv2.circle(frame, (int(key.center_x), y - 18), 5, (50, 100, 255), -1)

        return frame

    @staticmethod
    def _hsv_to_bgr(hsv: tuple[int, int, int]) -> tuple[int, int, int]:
        arr = np.uint8([[list(hsv)]])
        bgr = cv2.cvtColor(arr, cv2.COLOR_HSV2BGR)[0, 0]
        return int(bgr[0]), int(bgr[1]), int(bgr[2])
