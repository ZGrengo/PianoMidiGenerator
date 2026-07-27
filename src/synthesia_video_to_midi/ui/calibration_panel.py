"""Calibration and processing controls panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from synthesia_video_to_midi.models.calibration import KEYBOARD_PRESETS, Calibration, midi_to_name
from synthesia_video_to_midi.models.processing_config import ProcessingConfig
from synthesia_video_to_midi.ui.video_preview import CalibrationMode


class CalibrationPanel(QWidget):
    """Side panel for calibration actions and processing parameters."""

    mode_requested = Signal(object)  # CalibrationMode
    calibration_changed = Signal()
    test_frame_requested = Signal()
    analyze_requested = Signal()
    cancel_requested = Signal()
    export_requested = Signal()
    save_calibration_requested = Signal()
    load_calibration_requested = Signal()
    set_start_frame_requested = Signal()
    set_end_frame_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._building = True
        self._build_ui()
        self._building = False

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        # --- Calibration actions ---
        cal_box = QGroupBox("Calibration")
        cal_layout = QVBoxLayout(cal_box)

        self.btn_line = QPushButton("1. Mark detection line")
        self.btn_left = QPushButton("2. Mark keyboard left")
        self.btn_right = QPushButton("3. Mark keyboard right")
        self.btn_left_color = QPushButton("4. Pick left-hand color")
        self.btn_right_color = QPushButton("5. Pick right-hand color")
        self.btn_test = QPushButton("Test current frame")
        self.btn_save_cal = QPushButton("Save calibration…")
        self.btn_load_cal = QPushButton("Load calibration…")

        for btn in (
            self.btn_line,
            self.btn_left,
            self.btn_right,
            self.btn_left_color,
            self.btn_right_color,
            self.btn_test,
            self.btn_save_cal,
            self.btn_load_cal,
        ):
            cal_layout.addWidget(btn)

        self.btn_line.clicked.connect(lambda: self.mode_requested.emit(CalibrationMode.DETECTION_LINE))
        self.btn_left.clicked.connect(lambda: self.mode_requested.emit(CalibrationMode.KEYBOARD_LEFT))
        self.btn_right.clicked.connect(lambda: self.mode_requested.emit(CalibrationMode.KEYBOARD_RIGHT))
        self.btn_left_color.clicked.connect(lambda: self.mode_requested.emit(CalibrationMode.LEFT_COLOR))
        self.btn_right_color.clicked.connect(lambda: self.mode_requested.emit(CalibrationMode.RIGHT_COLOR))
        self.btn_test.clicked.connect(self.test_frame_requested.emit)
        self.btn_save_cal.clicked.connect(self.save_calibration_requested.emit)
        self.btn_load_cal.clicked.connect(self.load_calibration_requested.emit)

        root.addWidget(cal_box)

        # --- Keyboard range ---
        kb_box = QGroupBox("Keyboard range")
        kb_form = QFormLayout(kb_box)

        self.preset_combo = QComboBox()
        self.preset_combo.addItems(list(KEYBOARD_PRESETS.keys()))
        self.preset_combo.setCurrentText("61 keys")
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)

        self.key_count_spin = QSpinBox()
        self.key_count_spin.setRange(1, 88)
        self.key_count_spin.setValue(61)
        self.key_count_spin.valueChanged.connect(self._emit_changed)

        self.lowest_note_spin = QSpinBox()
        self.lowest_note_spin.setRange(0, 127)
        self.lowest_note_spin.setValue(36)
        self.lowest_note_spin.valueChanged.connect(self._on_lowest_changed)

        self.lowest_note_label = QLabel(midi_to_name(36))

        kb_form.addRow("Preset", self.preset_combo)
        kb_form.addRow("Key count", self.key_count_spin)
        kb_form.addRow("Lowest MIDI", self.lowest_note_spin)
        kb_form.addRow("Note name", self.lowest_note_label)
        root.addWidget(kb_box)

        # --- Color tolerances ---
        tol_box = QGroupBox("HSV tolerance")
        tol_form = QFormLayout(tol_box)

        self.hue_slider = self._make_slider(0, 40, 12)
        self.sat_slider = self._make_slider(0, 128, 70)
        self.val_slider = self._make_slider(0, 128, 80)
        self.stripe_spin = QSpinBox()
        self.stripe_spin.setRange(2, 7)
        self.stripe_spin.setValue(3)
        self.stripe_spin.valueChanged.connect(self._emit_changed)

        self.left_swatch = QLabel("  ")
        self.right_swatch = QLabel("  ")
        self.left_swatch.setMinimumWidth(40)
        self.right_swatch.setMinimumWidth(40)
        self._set_swatch(self.left_swatch, None)
        self._set_swatch(self.right_swatch, None)

        swatch_row = QHBoxLayout()
        swatch_row.addWidget(QLabel("Left"))
        swatch_row.addWidget(self.left_swatch)
        swatch_row.addWidget(QLabel("Right"))
        swatch_row.addWidget(self.right_swatch)
        swatch_row.addStretch()

        tol_form.addRow(swatch_row)
        tol_form.addRow("Hue ±", self.hue_slider)
        tol_form.addRow("Saturation ±", self.sat_slider)
        tol_form.addRow("Value ±", self.val_slider)
        tol_form.addRow("Stripe px", self.stripe_spin)
        root.addWidget(tol_box)

        # --- Detection params ---
        det_box = QGroupBox("Detection parameters")
        det_form = QFormLayout(det_box)

        self.occupancy_spin = QDoubleSpinBox()
        self.occupancy_spin.setRange(0.05, 1.0)
        self.occupancy_spin.setSingleStep(0.05)
        self.occupancy_spin.setValue(0.20)

        self.min_duration_spin = QDoubleSpinBox()
        self.min_duration_spin.setRange(0.0, 1.0)
        self.min_duration_spin.setSingleStep(0.01)
        self.min_duration_spin.setValue(0.03)
        self.min_duration_spin.setSuffix(" s")

        self.min_active_spin = QSpinBox()
        self.min_active_spin.setRange(1, 10)
        self.min_active_spin.setValue(1)

        self.min_inactive_spin = QSpinBox()
        self.min_inactive_spin.setRange(1, 10)
        self.min_inactive_spin.setValue(2)
        self.min_inactive_spin.setToolTip(
            "Legacy debounce. Note detection now tracks each falling bar as a "
            "separate blob, so repeats split from geometry—not from this value."
        )

        self.gap_split_spin = QDoubleSpinBox()
        self.gap_split_spin.setRange(0.05, 0.95)
        self.gap_split_spin.setSingleStep(0.05)
        self.gap_split_spin.setValue(0.62)
        self.gap_split_spin.setToolTip(
            "Separates repeated bars joined by bloom. Lower values make more "
            "cuts; higher values require a clearer dark gap."
        )

        self.stride_combo = QComboBox()
        self.stride_combo.addItem("All frames", 1)
        self.stride_combo.addItem("Every 2nd frame", 2)
        self.stride_combo.addItem("Every 3rd frame", 3)

        det_form.addRow("Min occupancy", self.occupancy_spin)
        det_form.addRow("Min note duration", self.min_duration_spin)
        det_form.addRow("Min active frames", self.min_active_spin)
        det_form.addRow("Min inactive frames", self.min_inactive_spin)
        det_form.addRow("Gap split sensitivity", self.gap_split_spin)
        det_form.addRow("Frame sampling", self.stride_combo)
        root.addWidget(det_box)

        # --- Range / actions ---
        range_box = QGroupBox("Processing range")
        range_layout = QVBoxLayout(range_box)
        self.btn_set_start = QPushButton("Set start = current frame")
        self.btn_set_end = QPushButton("Set end = current frame")
        self.range_label = QLabel("Start: 0  |  End: —")
        self.btn_set_start.clicked.connect(self.set_start_frame_requested.emit)
        self.btn_set_end.clicked.connect(self.set_end_frame_requested.emit)
        range_layout.addWidget(self.btn_set_start)
        range_layout.addWidget(self.btn_set_end)
        range_layout.addWidget(self.range_label)
        root.addWidget(range_box)

        self.btn_analyze = QPushButton("Analyze video")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_export = QPushButton("Export MIDI")
        self.btn_cancel.setEnabled(False)
        self.btn_export.setEnabled(False)

        self.btn_analyze.clicked.connect(self.analyze_requested.emit)
        self.btn_cancel.clicked.connect(self.cancel_requested.emit)
        self.btn_export.clicked.connect(self.export_requested.emit)

        root.addWidget(self.btn_analyze)
        root.addWidget(self.btn_cancel)
        root.addWidget(self.btn_export)
        root.addStretch()

    def _make_slider(self, lo: int, hi: int, value: int) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(lo, hi)
        slider.setValue(value)
        slider.valueChanged.connect(self._emit_changed)
        return slider

    def _emit_changed(self, *_args) -> None:
        if not self._building:
            self.calibration_changed.emit()

    def _on_preset_changed(self, text: str) -> None:
        if text in KEYBOARD_PRESETS:
            count, lowest = KEYBOARD_PRESETS[text]
            self._building = True
            if text != "Custom":
                self.key_count_spin.setValue(count)
                self.lowest_note_spin.setValue(lowest)
                self.key_count_spin.setEnabled(False)
            else:
                self.key_count_spin.setEnabled(True)
            self.lowest_note_label.setText(midi_to_name(self.lowest_note_spin.value()))
            self._building = False
            self._emit_changed()

    def _on_lowest_changed(self, value: int) -> None:
        self.lowest_note_label.setText(midi_to_name(value))
        self._emit_changed()

    def apply_to_calibration(self, calibration: Calibration) -> None:
        calibration.key_count = self.key_count_spin.value()
        calibration.lowest_midi_note = self.lowest_note_spin.value()
        calibration.hue_tolerance = self.hue_slider.value()
        calibration.saturation_tolerance = self.sat_slider.value()
        calibration.value_tolerance = self.val_slider.value()
        calibration.stripe_thickness = self.stripe_spin.value()

    def load_from_calibration(self, calibration: Calibration) -> None:
        self._building = True
        self.key_count_spin.setValue(calibration.key_count)
        self.lowest_note_spin.setValue(calibration.lowest_midi_note)
        self.lowest_note_label.setText(midi_to_name(calibration.lowest_midi_note))
        self.hue_slider.setValue(calibration.hue_tolerance)
        self.sat_slider.setValue(calibration.saturation_tolerance)
        self.val_slider.setValue(calibration.value_tolerance)
        self.stripe_spin.setValue(calibration.stripe_thickness)
        self._set_swatch(self.left_swatch, calibration.left_hand_hsv)
        self._set_swatch(self.right_swatch, calibration.right_hand_hsv)
        # Match preset if possible
        matched = "Custom"
        for name, (count, lowest) in KEYBOARD_PRESETS.items():
            if name == "Custom":
                continue
            if count == calibration.key_count and lowest == calibration.lowest_midi_note:
                matched = name
                break
        self.preset_combo.setCurrentText(matched)
        self.key_count_spin.setEnabled(matched == "Custom")
        self.update_range_label(calibration.start_frame, calibration.end_frame)
        self._building = False

    def build_processing_config(self) -> ProcessingConfig:
        return ProcessingConfig(
            min_occupancy=self.occupancy_spin.value(),
            min_note_duration_seconds=self.min_duration_spin.value(),
            min_active_frames=self.min_active_spin.value(),
            min_inactive_frames=self.min_inactive_spin.value(),
            gap_split_sensitivity=self.gap_split_spin.value(),
            frame_stride=int(self.stride_combo.currentData()),
        )

    def update_range_label(self, start: int, end: int | None) -> None:
        end_txt = "—" if end is None else str(end)
        self.range_label.setText(f"Start: {start}  |  End: {end_txt}")

    def update_color_swatches(
        self,
        left_hsv: tuple[int, int, int] | None,
        right_hsv: tuple[int, int, int] | None,
    ) -> None:
        self._set_swatch(self.left_swatch, left_hsv)
        self._set_swatch(self.right_swatch, right_hsv)

    def set_processing_state(self, running: bool) -> None:
        self.btn_analyze.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_export.setEnabled(not running and self.btn_export.isEnabled())

    def set_export_enabled(self, enabled: bool) -> None:
        self.btn_export.setEnabled(enabled)

    @staticmethod
    def _set_swatch(label: QLabel, hsv: tuple[int, int, int] | None) -> None:
        if hsv is None:
            label.setStyleSheet("background-color: #333; border: 1px solid #666;")
            label.setToolTip("Not set")
            return
        import cv2
        import numpy as np

        arr = np.uint8([[list(hsv)]])
        bgr = cv2.cvtColor(arr, cv2.COLOR_HSV2BGR)[0, 0]
        color = QColor(int(bgr[2]), int(bgr[1]), int(bgr[0]))
        label.setStyleSheet(
            f"background-color: {color.name()}; border: 1px solid #888;"
        )
        label.setToolTip(f"HSV{hsv}")
