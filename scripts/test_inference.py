"""Headless smoke test verifying UETrack inference on the sample test video."""

from pathlib import Path
import sys
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.tracking_controller import UETrackController


def main() -> None:
    video_path = PROJECT_ROOT / "test_videos" / "sample_tracking.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Sample video missing: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    for _ in range(15):
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if len(frames) < 5:
        raise RuntimeError("Could not read enough frames from sample video.")

    controller = UETrackController()
    controller.load_model("UETrack-T (uetrack_tiny)")
    print(f"Loaded model on {controller.device_label}")

    # Initial target position in frame 0 of sample_tracking.mp4: car centered near (85, 245), ~84x46
    init_bbox = (43.0, 222.0, 84.0, 46.0)
    controller.initialize_box(0, frames[0], init_bbox)
    print(f"Frame 000 init: {init_bbox}")

    for idx in range(1, len(frames)):
        bbox, score, fps = controller.track_next(idx, frames[idx])
        print(
            f"Frame {idx:03d}: bbox=({bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}) "
            f"score={score:.3f} fps={fps:.2f}"
        )


if __name__ == "__main__":
    main()
