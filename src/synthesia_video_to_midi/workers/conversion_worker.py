"""Background worker for video-to-MIDI conversion."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from synthesia_video_to_midi.models.calibration import Calibration
from synthesia_video_to_midi.models.detected_note import DetectedNote
from synthesia_video_to_midi.models.processing_config import ProcessingConfig
from synthesia_video_to_midi.services.conversion_service import (
    ConversionCancelled,
    ConversionError,
    ConversionService,
)

logger = logging.getLogger(__name__)


class ConversionWorker(QThread):
    """Run ConversionService off the UI thread."""

    progress = Signal(int, int, str)
    finished_ok = Signal(list)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        video_path: str | Path,
        calibration: Calibration,
        config: ProcessingConfig,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.video_path = Path(video_path)
        self.calibration = calibration
        self.config = config
        self._cancel_requested = False
        self._service = ConversionService()

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        try:
            notes: list[DetectedNote] = self._service.convert(
                video_path=self.video_path,
                calibration=self.calibration,
                config=self.config,
                progress_callback=self._on_progress,
                cancel_callback=lambda: self._cancel_requested,
            )
            if self._cancel_requested:
                self.cancelled.emit()
                return
            self.finished_ok.emit(notes)
        except ConversionCancelled:
            self.cancelled.emit()
        except ConversionError as exc:
            logger.exception("Conversion failed")
            self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001 — surface unexpected errors to UI
            logger.exception("Unexpected conversion error")
            self.failed.emit(f"Unexpected error: {exc}")

    def _on_progress(self, current: int, total: int, message: str) -> None:
        self.progress.emit(current, total, message)
