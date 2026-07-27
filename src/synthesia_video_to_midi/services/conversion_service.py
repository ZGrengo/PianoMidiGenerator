"""Orchestrates video analysis into DetectedNote lists."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from synthesia_video_to_midi.keyboard.keyboard_layout import KeyboardLayout
from synthesia_video_to_midi.models.calibration import Calibration
from synthesia_video_to_midi.models.detected_note import DetectedNote
from synthesia_video_to_midi.models.processing_config import ProcessingConfig
from synthesia_video_to_midi.video.bar_tracker import BarBlobTracker
from synthesia_video_to_midi.video.frame_processor import FrameProcessor
from synthesia_video_to_midi.video.video_reader import VideoReader, VideoReaderError

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]
CancelCallback = Callable[[], bool]


class ConversionError(Exception):
    """Raised when conversion cannot proceed."""


class ConversionCancelled(Exception):
    """Raised when the user cancels conversion."""


class ConversionService:
    """Run calibrated frame analysis over a video interval."""

    def convert(
        self,
        video_path: str | Path,
        calibration: Calibration,
        config: ProcessingConfig | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_callback: CancelCallback | None = None,
    ) -> list[DetectedNote]:
        config = config or ProcessingConfig()
        errors = calibration.validation_errors() + config.validate()
        if errors:
            raise ConversionError("; ".join(errors))

        assert calibration.keyboard_x_start is not None
        assert calibration.keyboard_x_end is not None
        assert calibration.detection_y is not None

        layout = KeyboardLayout(
            x_start=calibration.keyboard_x_start,
            x_end=calibration.keyboard_x_end,
            lowest_midi_note=calibration.lowest_midi_note,
            key_count=calibration.key_count,
        )
        processor = FrameProcessor(calibration, layout, config, lookback_px=200)

        try:
            reader = VideoReader(video_path)
        except VideoReaderError as exc:
            logger.exception("Failed to open video for conversion")
            raise ConversionError(str(exc)) from exc

        try:
            info = reader.info
            assert info is not None
            start = max(0, calibration.start_frame)
            end = calibration.end_frame
            if end is None:
                end = max(0, info.frame_count - 1)
            end = min(end, info.frame_count - 1)
            if end < start:
                raise ConversionError("End frame must be greater than or equal to start frame.")

            total = end - start + 1
            tracker = BarBlobTracker(
                layout=layout,
                config=config,
                fps=info.fps,
                strike_y=int(calibration.detection_y),
            )
            processed = 0
            last_frame = start

            if progress_callback:
                progress_callback(0, total, "Starting analysis…")

            for frame_index, frame in reader.iter_frames(
                start_frame=start,
                end_frame=end,
                stride=config.frame_stride,
            ):
                if cancel_callback and cancel_callback():
                    logger.info("Conversion cancelled by user at frame %d", frame_index)
                    raise ConversionCancelled("Conversion cancelled by user.")

                left_mask, right_mask, y_offset = processor.get_hand_masks(frame)
                tracker.update(frame_index, left_mask, right_mask, y_offset)
                last_frame = frame_index
                processed += 1
                if progress_callback and (processed % 5 == 0 or frame_index == end):
                    done = min(total, frame_index - start + 1)
                    progress_callback(done, total, f"Frame {frame_index}/{end}")

            notes = tracker.finalize(last_frame)
            if progress_callback:
                progress_callback(total, total, "Analysis complete.")

            if not notes:
                logger.warning("No notes detected in selected range.")
            else:
                logger.info("Detected %d notes (blob tracker)", len(notes))
            return notes
        finally:
            reader.release()

    def analyze_single_frame(
        self,
        frame_bgr,
        calibration: Calibration,
        config: ProcessingConfig | None = None,
    ):
        """Test detection on one frame (for calibration preview)."""
        config = config or ProcessingConfig()
        errors = calibration.validation_errors()
        if errors:
            raise ConversionError("; ".join(errors))
        assert calibration.keyboard_x_start is not None
        assert calibration.keyboard_x_end is not None
        layout = KeyboardLayout(
            x_start=calibration.keyboard_x_start,
            x_end=calibration.keyboard_x_end,
            lowest_midi_note=calibration.lowest_midi_note,
            key_count=calibration.key_count,
        )
        processor = FrameProcessor(calibration, layout, config)
        return processor.process_frame(frame_bgr), layout
