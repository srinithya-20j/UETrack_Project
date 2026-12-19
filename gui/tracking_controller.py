"""Controller connecting the PyQt5 GUI to the official UETrack inference pipeline."""

from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
UETRACK_ROOT = PROJECT_ROOT / "UETrack"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

VARIANT_CONFIGS = {
    "UETrack-T (uetrack_tiny)": ("uetrack_tiny", "uetrack_tiny.tar"),
    "UETrack-S (uetrack_small)": ("uetrack_small", "uetrack_small.tar"),
    "UETrack-B (uetrack_base)": ("uetrack_base", "uetrack_base.tar"),
}

BBox = Tuple[float, float, float, float]


def ensure_uetrack_ready() -> None:
    """Ensure UETrack is importable and local.py environment configs exist."""
    if str(UETRACK_ROOT) not in sys.path:
        sys.path.insert(0, str(UETRACK_ROOT))

    test_local = UETRACK_ROOT / "lib" / "test" / "evaluation" / "local.py"
    train_local = UETRACK_ROOT / "lib" / "train" / "admin" / "local.py"
    if not test_local.exists() or not train_local.exists():
        from lib.train.admin import create_default_local_file_ITP_train
        from lib.test.evaluation import create_default_local_file_ITP_test

        ws = str(UETRACK_ROOT.resolve())
        data_dir = str((UETRACK_ROOT / "data").resolve())
        create_default_local_file_ITP_train(ws, data_dir)
        create_default_local_file_ITP_test(ws, data_dir, ws)


class UETrackController:
    """Manages UETrack model loading, initialization, and per-frame tracking state."""

    def __init__(self) -> None:
        self.tracker = None
        self.loaded_variant: Optional[str] = None
        self.loaded_checkpoint: Optional[Path] = None
        self.device_label: str = "CUDA" if torch.cuda.is_available() else "CPU"

        self.init_frame_idx: Optional[int] = None
        self.last_tracked_idx: Optional[int] = None
        self.boxes: Dict[int, BBox] = {}
        self.scores: Dict[int, float] = {}
        self.last_fps: float = 0.0

    @staticmethod
    def available_variants() -> List[str]:
        """Return variant labels, preferring those whose checkpoint file already exists."""
        existing = [
            label
            for label, (_, ckpt_name) in VARIANT_CONFIGS.items()
            if (CHECKPOINTS_DIR / ckpt_name).exists()
        ]
        missing = [label for label in VARIANT_CONFIGS if label not in existing]
        return existing + missing

    @staticmethod
    def default_checkpoint_for(variant_label: str) -> Path:
        _, ckpt_name = VARIANT_CONFIGS[variant_label]
        return CHECKPOINTS_DIR / ckpt_name

    def load_model(self, variant_label: str, checkpoint_path: Optional[Path] = None) -> None:
        """Load or reuse the requested UETrack model variant and checkpoint."""
        yaml_name, ckpt_name = VARIANT_CONFIGS[variant_label]
        ckpt = checkpoint_path or (CHECKPOINTS_DIR / ckpt_name)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {ckpt}\n"
                f"Run: python scripts/download_checkpoints.py --variant {yaml_name.split('_')[1]}"
            )

        if (
            self.tracker is not None
            and self.loaded_variant == variant_label
            and self.loaded_checkpoint == ckpt
        ):
            return

        ensure_uetrack_ready()
        from lib.test.parameter.uetrack import parameters
        from lib.test.tracker.uetrack import UETrack

        params = parameters(yaml_name)
        params.checkpoint = str(ckpt)
        params.debug = 0

        self.tracker = UETrack(params, dataset_name="lasot")
        self.loaded_variant = variant_label
        self.loaded_checkpoint = ckpt
        self.device_label = str(self.tracker.device).upper()

    def reset_tracking(self) -> None:
        """Clear all initialized/tracked bounding boxes while keeping loaded weights."""
        self.init_frame_idx = None
        self.last_tracked_idx = None
        self.boxes.clear()
        self.scores.clear()
        self.last_fps = 0.0

    def initialize_box(self, frame_idx: int, frame_bgr: np.ndarray, bbox: BBox) -> None:
        """Initialize UETrack on `frame_idx` with an [x, y, w, h] bounding box."""
        if self.tracker is None:
            raise RuntimeError("UETrack model is not loaded yet.")

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        box_list = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
        self.tracker.initialize(rgb, {"init_bbox": box_list})

        self.init_frame_idx = frame_idx
        self.last_tracked_idx = frame_idx
        # Clear any downstream predictions after the new initialization frame
        for k in list(self.boxes.keys()):
            if k >= frame_idx:
                del self.boxes[k]
                self.scores.pop(k, None)
        self.boxes[frame_idx] = (box_list[0], box_list[1], box_list[2], box_list[3])
        self.scores[frame_idx] = 1.0

    def has_box(self, frame_idx: int) -> bool:
        return frame_idx in self.boxes

    def get_box(self, frame_idx: int) -> Tuple[Optional[BBox], Optional[float], bool]:
        """Return (bbox, score, is_tracked_prediction) for a frame if available."""
        bbox = self.boxes.get(frame_idx)
        score = self.scores.get(frame_idx)
        is_tracked = bbox is not None and frame_idx != self.init_frame_idx
        return bbox, score, is_tracked

    def track_next(self, frame_idx: int, frame_bgr: np.ndarray) -> Tuple[BBox, float, float]:
        """Run one UETrack step on `frame_idx` and cache the result."""
        if self.tracker is None:
            raise RuntimeError("UETrack model is not loaded yet.")
        if self.init_frame_idx is None:
            raise RuntimeError("Draw a bounding box on the first frame before tracking.")

        if frame_idx in self.boxes:
            return self.boxes[frame_idx], self.scores.get(frame_idx, 1.0), self.last_fps

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        out = self.tracker.track(rgb)
        dt = max(1e-6, time.perf_counter() - t0)
        self.last_fps = 1.0 / dt

        raw_box = out["target_bbox"]
        bbox: BBox = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
        raw_score = out.get("best_score", 1.0)
        score = float(raw_score.item()) if hasattr(raw_score, "item") else float(raw_score)

        self.boxes[frame_idx] = bbox
        self.scores[frame_idx] = score
        self.last_tracked_idx = frame_idx
        return bbox, score, self.last_fps
