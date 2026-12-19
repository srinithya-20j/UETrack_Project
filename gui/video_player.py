"""Media loading and frame-accurate navigation for video and photo inputs."""

from pathlib import Path
from typing import Dict, Optional
import cv2
import numpy as np


class MediaSource:
    """Provides frame-by-frame access to either a video file or a single image."""

    def __init__(self) -> None:
        self.path: Optional[Path] = None
        self.is_photo: bool = False
        self.fps: float = 30.0
        self.total_frames: int = 0
        self.width: int = 0
        self.height: int = 0
        self._photo_frame: Optional[np.ndarray] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._cache: Dict[int, np.ndarray] = {}

    def close(self) -> None:
        """Release any open video capture resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._photo_frame = None
        self._cache.clear()
        self.total_frames = 0

    def load_photo(self, file_path: Path) -> None:
        """Load a single image file as a 1-frame media source."""
        self.close()
        img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Could not read image: {file_path}")
        self.path = file_path
        self.is_photo = True
        self.fps = 1.0
        self.total_frames = 1
        self.height, self.width = img.shape[:2]
        self._photo_frame = img
        self._cache[0] = img

    def load_video(self, file_path: Path) -> None:
        """Load a video file and inspect its frame count, FPS, and resolution."""
        self.close()
        cap = cv2.VideoCapture(str(file_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {file_path}")

        self._cap = cap
        self.path = file_path
        self.is_photo = False
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if fps > 1.0 else 30.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # Pre-index up to 1500 frames cleanly for exact Prev/Next stepping, or fall back to reported count
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if 0 < reported <= 600:
            frames = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            for idx, frame in enumerate(frames):
                self._cache[idx] = frame
            self.total_frames = len(frames)
            if self.total_frames > 0:
                self.height, self.width = frames[0].shape[:2]
        else:
            self.total_frames = max(0, reported)
            ok, frame = cap.read()
            if ok:
                self._cache[0] = frame
                self.height, self.width = frame.shape[:2]
                if self.total_frames == 0:
                    self.total_frames = 1

        if self.total_frames == 0:
            self.close()
            raise ValueError(f"Video contains no readable frames: {file_path}")

    def get_frame(self, index: int) -> Optional[np.ndarray]:
        """Return the BGR frame at `index` (0-based), using cache or sequential seek."""
        if self.total_frames <= 0 or index < 0 or index >= self.total_frames:
            return None
        if index in self._cache:
            return self._cache[index]
        if self.is_photo:
            return self._photo_frame
        if self._cap is None:
            return None

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self._cap.read()
        if not ok:
            return None
        # Cap cache size for very long videos while keeping recent frames snappy
        if len(self._cache) > 600:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[index] = frame
        return frame
