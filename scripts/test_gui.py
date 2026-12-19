"""Automated verification of all GUI controls (video, photo, bbox draw, next, prev)."""

import os
from pathlib import Path
import sys
import cv2
from PyQt5.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.main import UETrackMainWindow


def main() -> None:
    app = QApplication(sys.argv)
    win = UETrackMainWindow()

    # 1. Verify sample video auto-loaded
    assert win.media.total_frames == 150, f"Expected 150 frames, got {win.media.total_frames}"
    assert not win.media.is_photo

    # 2. Test photo mode + drawing a bounding box
    photo_path = PROJECT_ROOT / "outputs" / "_test_photo.png"
    photo_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(photo_path), win.media.get_frame(0))
    win.media.load_photo(photo_path)
    win.controller.reset_tracking()
    win._show_frame(0)
    win.on_bbox_drawn(40.0, 220.0, 84.0, 46.0)
    assert win.controller.has_box(0), "Photo bounding box was not recorded"
    photo_path.unlink(missing_ok=True)

    # 3. Reload sample video, draw box, load UETrack, and test Next / Prev Frame
    video_path = PROJECT_ROOT / "test_videos" / "sample_tracking.mp4"
    win._open_video_path(video_path)
    win.on_bbox_drawn(43.0, 222.0, 84.0, 46.0)
    while win._is_loading():
        app.processEvents()

    assert win.controller.tracker is not None, "Tracker failed to load"
    assert win.controller.init_frame_idx == 0

    for _ in range(3):
        win.on_next_frame()
    assert win.current_idx == 3, f"Expected frame 3, got {win.current_idx}"
    assert win.controller.has_box(3), "Expected tracked box on frame 3"

    win.on_prev_frame()
    win.on_prev_frame()
    assert win.current_idx == 1, f"Expected frame 1 after Prev, got {win.current_idx}"
    box1, score1, is_tracked1 = win.controller.get_box(1)
    assert box1 is not None and is_tracked1 and score1 is not None

    print(
        f"GUI_TEST_OK: photo+video+draw+next+prev passed; "
        f"frame 1 box=({box1[0]:.1f}, {box1[1]:.1f}, {box1[2]:.1f}, {box1[3]:.1f}) score={score1:.3f}"
    )
    win.close()


if __name__ == "__main__":
    main()
