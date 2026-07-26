"""Sequential video reading without loading the full file into memory."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float

    @property
    def resolution_label(self) -> str:
        return f"{self.width}x{self.height}"


class VideoReaderError(Exception):
    """Raised when a video cannot be opened or read."""


class VideoReader:
    """OpenCV-backed sequential / random-access frame reader."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(Path(path))
        self._cap: cv2.VideoCapture | None = None
        self.info: VideoInfo | None = None
        self.open()

    def open(self) -> VideoInfo:
        if self._cap is not None:
            self.release()
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise VideoReaderError(f"Could not open video file: {self.path}")

        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or not np.isfinite(fps):
            logger.warning("Invalid FPS reported by OpenCV (%.3f); defaulting to 30.", fps)
            fps = 30.0

        if frame_count < 0:
            frame_count = 0

        duration = frame_count / fps if fps > 0 else 0.0
        self.info = VideoInfo(
            path=self.path,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_seconds=duration,
        )
        logger.info(
            "Opened video %s (%s, %.2f fps, %d frames, %.2fs)",
            self.path,
            self.info.resolution_label,
            fps,
            frame_count,
            duration,
        )
        return self.info

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.release()

    def seek(self, frame_index: int) -> None:
        if self._cap is None:
            raise VideoReaderError("Video is not open.")
        frame_index = max(0, frame_index)
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    def read_frame(self, frame_index: int | None = None) -> tuple[int, np.ndarray] | None:
        """Read a frame. If frame_index is given, seek first."""
        if self._cap is None:
            raise VideoReaderError("Video is not open.")
        if frame_index is not None:
            self.seek(frame_index)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        idx = int(self._cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        return idx, frame

    def iter_frames(
        self,
        start_frame: int = 0,
        end_frame: int | None = None,
        stride: int = 1,
    ):
        """Yield (frame_index, BGR frame) sequentially without loading all frames."""
        if self.info is None:
            raise VideoReaderError("Video is not open.")
        if end_frame is None:
            end_frame = self.info.frame_count - 1
        end_frame = min(end_frame, self.info.frame_count - 1)
        stride = max(1, stride)

        self.seek(start_frame)
        current = start_frame
        while current <= end_frame:
            result = self.read_frame()
            if result is None:
                break
            _idx, frame = result
            # Prefer our sequential counter: OpenCV POS_FRAMES can be imprecise after seek.
            yield current, frame
            for _ in range(stride - 1):
                current += 1
                if current > end_frame:
                    return
                if self.read_frame() is None:
                    return
            current += 1
