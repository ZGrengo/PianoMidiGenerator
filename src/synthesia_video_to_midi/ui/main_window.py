"""Main application window."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from synthesia_video_to_midi.midi.midi_exporter import MidiExporter
from synthesia_video_to_midi.models.calibration import Calibration
from synthesia_video_to_midi.models.detected_note import DetectedNote
from synthesia_video_to_midi.services.conversion_service import ConversionError, ConversionService
from synthesia_video_to_midi.ui.calibration_panel import CalibrationPanel
from synthesia_video_to_midi.ui.video_preview import CalibrationMode, VideoPreview
from synthesia_video_to_midi.video.video_reader import VideoInfo, VideoReader, VideoReaderError
from synthesia_video_to_midi.workers.conversion_worker import ConversionWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Synthesia Video to MIDI")
        self.resize(1280, 800)

        self._reader: VideoReader | None = None
        self._calibration = Calibration()
        self._notes: list[DetectedNote] = []
        self._worker: ConversionWorker | None = None
        self._current_frame_index = 0
        self._video_path: Path | None = None

        self._build_ui()
        self._connect_signals()
        self._log("Ready. Open a local video file to begin.")

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)

        # Top bar: open video + info
        top = QHBoxLayout()
        self.btn_open = QPushButton("Open video…")
        self.info_label = QLabel("No video loaded")
        self.info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        top.addWidget(self.btn_open)
        top.addWidget(self.info_label, stretch=1)
        outer.addLayout(top)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.preview = VideoPreview()
        left_layout.addWidget(self.preview, stretch=1)

        scrub_row = QHBoxLayout()
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setEnabled(False)
        self.frame_label = QLabel("Frame 0 / 0")
        scrub_row.addWidget(self.frame_slider, stretch=1)
        scrub_row.addWidget(self.frame_label)
        left_layout.addLayout(scrub_row)

        self.mode_label = QLabel("Mode: none")
        left_layout.addWidget(self.mode_label)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(160)
        left_layout.addWidget(self.log_view)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        left_layout.addWidget(self.progress)

        splitter.addWidget(left)

        self.panel = CalibrationPanel()
        splitter.addWidget(self.panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)

        outer.addWidget(splitter, stretch=1)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Synthesia Video to MIDI — MVP")

    def _connect_signals(self) -> None:
        self.btn_open.clicked.connect(self._open_video)
        self.frame_slider.valueChanged.connect(self._on_slider_changed)

        self.panel.mode_requested.connect(self._set_mode)
        self.panel.calibration_changed.connect(self._on_panel_calibration_changed)
        self.panel.test_frame_requested.connect(self._test_current_frame)
        self.panel.analyze_requested.connect(self._start_analysis)
        self.panel.cancel_requested.connect(self._cancel_analysis)
        self.panel.export_requested.connect(self._export_midi)
        self.panel.save_calibration_requested.connect(self._save_calibration)
        self.panel.load_calibration_requested.connect(self._load_calibration)
        self.panel.set_start_frame_requested.connect(self._set_start_frame)
        self.panel.set_end_frame_requested.connect(self._set_end_frame)

        self.preview.point_clicked.connect(self._on_preview_clicked)
        self.preview.color_sampled.connect(self._on_color_sampled)

    # --- Video loading / scrubbing ---

    def _open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select video",
            "",
            "Video files (*.mp4 *.avi *.mkv *.mov *.webm);;All files (*.*)",
        )
        if not path:
            return
        try:
            if self._reader is not None:
                self._reader.release()
            self._reader = VideoReader(path)
        except VideoReaderError as exc:
            logger.exception("Failed to open video")
            QMessageBox.critical(self, "Cannot open video", str(exc))
            self._log(f"Error: {exc}")
            return

        self._video_path = Path(path)
        info = self._reader.info
        assert info is not None
        self._calibration = Calibration(
            end_frame=max(0, info.frame_count - 1) if info.frame_count else None
        )
        self.panel.load_from_calibration(self._calibration)
        self.preview.set_calibration(self._calibration)
        self.preview.set_detection(None)
        self._notes = []
        self.panel.set_export_enabled(False)

        self._update_info_label(info)
        max_frame = max(0, info.frame_count - 1)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setEnabled(info.frame_count > 0)
        self.frame_slider.setRange(0, max_frame)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self._show_frame(0)
        self._log(f"Opened: {path}")
        if info.fps <= 0:
            self._log("Warning: OpenCV did not report a valid FPS; using fallback.")

    def _update_info_label(self, info: VideoInfo) -> None:
        self.info_label.setText(
            f"{Path(info.path).name}  |  {info.resolution_label}  |  "
            f"{info.fps:.2f} FPS  |  {info.duration_seconds:.2f}s  |  "
            f"{info.frame_count} frames"
        )

    def _on_slider_changed(self, value: int) -> None:
        self._show_frame(value)

    def _show_frame(self, index: int) -> None:
        if self._reader is None or self._reader.info is None:
            return
        result = self._reader.read_frame(index)
        if result is None:
            self._log(f"Could not read frame {index}.")
            return
        idx, frame = result
        self._current_frame_index = idx
        total = max(0, self._reader.info.frame_count - 1)
        self.frame_label.setText(f"Frame {idx} / {total}")
        self.preview.set_detection(None)
        self.preview.show_frame(frame)

    # --- Calibration ---

    def _set_mode(self, mode: CalibrationMode) -> None:
        self.preview.set_mode(mode)
        self.mode_label.setText(f"Mode: {mode.name.replace('_', ' ').lower()}")
        self.statusBar().showMessage(f"Calibration mode: {mode.name}")

    def _on_preview_clicked(self, x: int, y: int, mode: object) -> None:
        if not isinstance(mode, CalibrationMode):
            return
        # Color picking is handled by color_sampled; do not clear the mode here.
        if mode in (
            CalibrationMode.NONE,
            CalibrationMode.LEFT_COLOR,
            CalibrationMode.RIGHT_COLOR,
        ):
            return
        if mode == CalibrationMode.DETECTION_LINE:
            self._calibration.detection_y = y
            self._log(f"Detection line Y = {y}")
        elif mode == CalibrationMode.KEYBOARD_LEFT:
            self._calibration.keyboard_x_start = x
            self._log(f"Keyboard left X = {x}")
        elif mode == CalibrationMode.KEYBOARD_RIGHT:
            self._calibration.keyboard_x_end = x
            self._log(f"Keyboard right X = {x}")
        else:
            return
        self.panel.apply_to_calibration(self._calibration)
        self.preview.set_calibration(self._calibration)
        self.preview.set_mode(CalibrationMode.NONE)
        self.mode_label.setText("Mode: none")

    def _on_color_sampled(self, hand: object, hsv: object) -> None:
        if not isinstance(hsv, (tuple, list)) or len(hsv) != 3:
            self._log(f"Color sample ignored (invalid HSV: {hsv!r})")
            return
        hsv_t = (int(hsv[0]), int(hsv[1]), int(hsv[2]))
        if hand == "left":
            self._calibration.left_hand_hsv = hsv_t
            self._log(f"Left hand HSV = {hsv_t}")
        elif hand == "right":
            self._calibration.right_hand_hsv = hsv_t
            self._log(f"Right hand HSV = {hsv_t}")
        else:
            self._log(f"Color sample ignored (unknown hand: {hand!r})")
            return
        self.panel.update_color_swatches(
            self._calibration.left_hand_hsv,
            self._calibration.right_hand_hsv,
        )
        self.preview.set_calibration(self._calibration)
        self.preview.set_mode(CalibrationMode.NONE)
        self.mode_label.setText("Mode: none")
        self.statusBar().showMessage(f"Sampled {hand} hand color HSV{hsv_t}")

    def _on_panel_calibration_changed(self) -> None:
        self.panel.apply_to_calibration(self._calibration)
        self.preview.set_calibration(self._calibration)

    def _set_start_frame(self) -> None:
        self._calibration.start_frame = self._current_frame_index
        self.panel.update_range_label(self._calibration.start_frame, self._calibration.end_frame)
        self._log(f"Start frame = {self._calibration.start_frame}")

    def _set_end_frame(self) -> None:
        self._calibration.end_frame = self._current_frame_index
        self.panel.update_range_label(self._calibration.start_frame, self._calibration.end_frame)
        self._log(f"End frame = {self._calibration.end_frame}")

    def _save_calibration(self) -> None:
        self.panel.apply_to_calibration(self._calibration)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save calibration",
            "calibration.json",
            "JSON (*.json)",
        )
        if not path:
            return
        try:
            self._calibration.save_json(path)
            self._log(f"Calibration saved: {path}")
        except OSError as exc:
            logger.exception("Failed to save calibration")
            QMessageBox.critical(self, "Save failed", str(exc))

    def _load_calibration(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load calibration",
            "",
            "JSON (*.json)",
        )
        if not path:
            return
        try:
            self._calibration = Calibration.load_json(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.exception("Failed to load calibration")
            QMessageBox.critical(self, "Load failed", f"Could not load calibration:\n{exc}")
            return
        self.panel.load_from_calibration(self._calibration)
        self.preview.set_calibration(self._calibration)
        self._log(f"Calibration loaded: {path}")

    def _test_current_frame(self) -> None:
        self.panel.apply_to_calibration(self._calibration)
        frame = self.preview.frame_bgr
        if frame is None:
            QMessageBox.warning(self, "No frame", "Open a video and select a frame first.")
            return
        errors = self._calibration.validation_errors()
        if errors:
            QMessageBox.warning(self, "Incomplete calibration", "\n".join(errors))
            self._log("Test aborted: " + "; ".join(errors))
            return
        try:
            config = self.panel.build_processing_config()
            result, _layout = ConversionService().analyze_single_frame(
                frame, self._calibration, config
            )
        except ConversionError as exc:
            logger.exception("Frame test failed")
            QMessageBox.warning(self, "Test failed", str(exc))
            return
        self.preview.set_detection(result)
        self.preview.refresh()
        self._log(
            f"Frame test — left active: {sorted(result.left_active)}; "
            f"right active: {sorted(result.right_active)}"
        )
        self._log(
            f"  mask pixels L={result.left_mask_pixels} R={result.right_mask_pixels} | "
            f"max occupancy L={result.left_max_occupancy:.2f} "
            f"R={result.right_max_occupancy:.2f} | "
            f"threshold={config.min_occupancy:.2f}"
        )
        if self._calibration.left_hand_hsv and self._calibration.right_hand_hsv:
            self._log(
                f"  colours HSV L={self._calibration.left_hand_hsv} "
                f"R={self._calibration.right_hand_hsv} | "
                f"tol H/S/V="
                f"{self._calibration.hue_tolerance}/"
                f"{self._calibration.saturation_tolerance}/"
                f"{self._calibration.value_tolerance}"
            )
        if not result.left_active and not result.right_active:
            if result.left_mask_pixels == 0 and result.right_mask_pixels == 0:
                self._log(
                    "  Hint: no neon colour in the stripe ABOVE the yellow line. "
                    "Move the line a few pixels UP onto the bars (not onto the keys), "
                    "re-pick L/R colours by clicking the bars on that line, "
                    "raise Value± / Hue± first — avoid maxing Saturation± "
                    "(that matches pale key glows)."
                )
            else:
                self._log(
                    "  Hint: colour matched but occupancy stayed below threshold. "
                    "Lower Min occupancy (try 0.15) or check keyboard left/right bounds."
                )
        elif result.left_active and not result.right_active and result.right_mask_pixels == 0:
            self._log(
                "  Hint: right-hand colour never matched. Re-pick Right colour on a "
                "green bar that crosses the yellow line."
            )
        if (
            result.left_mask_pixels > 0
            and result.right_mask_pixels > 0
            and result.left_mask_pixels * 4 < result.right_mask_pixels
        ):
            self._log(
                "  Hint: left-hand mask is much weaker than right. Re-pick the blue "
                "colour on the bar body (avoid the white impact flash), keep the "
                "yellow line on the coloured bar (not the bloom), and use "
                "Min active/inactive frames = 1 for repeated staccato notes."
            )

    # --- Analysis ---

    def _start_analysis(self) -> None:
        if self._reader is None or self._video_path is None:
            QMessageBox.warning(self, "No video", "Open a video file first.")
            return
        self.panel.apply_to_calibration(self._calibration)
        errors = self._calibration.validation_errors()
        config = self.panel.build_processing_config()
        errors += config.validate()
        if errors:
            QMessageBox.warning(self, "Cannot start analysis", "\n".join(errors))
            self._log("Analysis aborted: " + "; ".join(errors))
            return

        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Busy", "Analysis is already running.")
            return

        self._notes = []
        self.panel.set_export_enabled(False)
        self.progress.setValue(0)
        self.panel.set_processing_state(True)
        self._log("Starting analysis…")

        self._worker = ConversionWorker(self._video_path, self._calibration, config, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    def _cancel_analysis(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._log("Cancel requested…")
            self.statusBar().showMessage("Cancelling…")

    def _on_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            self.progress.setMaximum(total)
            self.progress.setValue(min(current, total))
        self.statusBar().showMessage(message)

    def _on_finished(self, notes: list) -> None:
        self.panel.set_processing_state(False)
        self._notes = list(notes)
        self.progress.setValue(self.progress.maximum())
        if not self._notes:
            self._log("Analysis finished: no notes detected.")
            QMessageBox.information(
                self,
                "No notes detected",
                "The analysis completed but no notes were found.\n"
                "Check calibration, colors, occupancy threshold, and the selected range.",
            )
            self.panel.set_export_enabled(False)
        else:
            left = sum(1 for n in self._notes if n.hand == "left")
            right = sum(1 for n in self._notes if n.hand == "right")
            self._log(f"Analysis finished: {len(self._notes)} notes (L={left}, R={right})")
            self._append_note_summary()
            self.panel.set_export_enabled(True)
        self.statusBar().showMessage("Analysis complete")

    def _append_note_summary(self) -> None:
        lines = ["Detected notes (first 50):"]
        for note in self._notes[:50]:
            lines.append(
                f"  {note.hand[0].upper()} MIDI {note.midi_note}  "
                f"{note.start_seconds:.3f}s → {note.end_seconds:.3f}s  "
                f"conf={note.confidence:.2f}"
            )
        if len(self._notes) > 50:
            lines.append(f"  … and {len(self._notes) - 50} more")
        self._log("\n".join(lines))

    def _on_failed(self, message: str) -> None:
        self.panel.set_processing_state(False)
        self._log(f"Error: {message}")
        QMessageBox.critical(self, "Analysis failed", message)
        self.statusBar().showMessage("Analysis failed")

    def _on_cancelled(self) -> None:
        self.panel.set_processing_state(False)
        self._log("Analysis cancelled by user.")
        self.statusBar().showMessage("Cancelled")
        QMessageBox.information(self, "Cancelled", "Processing was cancelled.")

    # --- Export ---

    def _export_midi(self) -> None:
        if not self._notes:
            QMessageBox.warning(self, "Nothing to export", "Run analysis first.")
            return
        default_name = "output.mid"
        if self._video_path is not None:
            default_name = self._video_path.stem + ".mid"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export MIDI",
            default_name,
            "MIDI files (*.mid)",
        )
        if not path:
            return
        song_name = self._video_path.stem if self._video_path else "Untitled"
        try:
            MidiExporter().export(self._notes, path, song_name=song_name)
        except OSError as exc:
            logger.exception("MIDI export failed")
            QMessageBox.critical(self, "Export failed", str(exc))
            self._log(f"Export error: {exc}")
            return
        self._log(f"MIDI exported: {path}")
        QMessageBox.information(self, "Export complete", f"Saved:\n{path}")

    def _log(self, message: str) -> None:
        self.log_view.append(message)
        logger.info("%s", message)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(3000)
        if self._reader is not None:
            self._reader.release()
        super().closeEvent(event)
