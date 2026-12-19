"""Generate a textured sample RGB video for testing UETrack single-object tracking."""

import argparse
from pathlib import Path
import cv2
import numpy as np


def generate_sample_video(output_path: Path, num_frames: int = 150, fps: int = 30) -> Path:
    """Create a 640x360 MP4 video with a moving textured target over a textured scene."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 640, 360

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {output_path}")

    # Precompute static textured background (sky + road + lane markers + pillars)
    rng = np.random.default_rng(42)
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        if y < 180:
            t = y / 180.0
            bg[y, :] = [int(220 - 60 * t), int(180 - 30 * t), int(120 - 20 * t)]
        else:
            t = (y - 180) / 180.0
            val = int(75 - 20 * t)
            bg[y, :] = [val, val + 3, val + 5]

    # Subtle background texture
    noise = rng.integers(-8, 9, size=(height, width, 3), dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Background landmarks (trees/poles & dashed lane)
    for x in range(40, width, 110):
        cv2.rectangle(bg, (x, 120), (x + 14, 180), (60, 80, 50), -1)
        cv2.circle(bg, (x + 7, 110), 24, (45, 115, 55), -1)
    for x in range(20, width, 70):
        cv2.rectangle(bg, (x, 265), (x + 36, 273), (210, 210, 210), -1)

    for idx in range(num_frames):
        frame = bg.copy()
        progress = idx / max(1, num_frames - 1)

        # Smooth curved motion across the road with slight scale variation
        cx = int(85 + progress * 465)
        cy = int(245 + 32 * np.sin(progress * 2.4 * np.pi))
        scale = 1.0 + 0.12 * np.sin(progress * np.pi)
        box_w = int(84 * scale)
        box_h = int(46 * scale)
        x1 = cx - box_w // 2
        y1 = cy - box_h // 2
        x2 = x1 + box_w
        y2 = y1 + box_h

        # Draw a distinct red/orange toy car / vehicle target
        cv2.rectangle(frame, (x1, y1 + 12), (x2, y2 - 6), (35, 70, 225), -1)
        cv2.rectangle(frame, (x1 + 14, y1), (x2 - 16, y1 + 16), (60, 105, 240), -1)
        # Windshield & side stripe
        cv2.rectangle(frame, (x1 + 18, y1 + 3), (x2 - 20, y1 + 13), (210, 235, 250), -1)
        cv2.rectangle(frame, (x1 + 6, y1 + 20), (x2 - 6, y1 + 25), (245, 245, 245), -1)
        # Wheels
        wheel_r = max(6, int(9 * scale))
        cv2.circle(frame, (x1 + int(18 * scale), y2 - 4), wheel_r, (25, 25, 25), -1)
        cv2.circle(frame, (x2 - int(18 * scale), y2 - 4), wheel_r, (25, 25, 25), -1)
        cv2.circle(frame, (x1 + int(18 * scale), y2 - 4), max(2, wheel_r // 2), (180, 180, 180), -1)
        cv2.circle(frame, (x2 - int(18 * scale), y2 - 4), max(2, wheel_r // 2), (180, 180, 180), -1)

        # Subtle moving distractor dot in sky so tracker proves target discrimination
        dx = int(580 - progress * 480)
        cv2.circle(frame, (dx, 65), 8, (230, 230, 240), -1)

        writer.write(frame)

    writer.release()
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a sample RGB tracking video.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "test_videos" / "sample_tracking.mp4",
        help="Destination MP4 file path",
    )
    args = parser.parse_args()
    out = generate_sample_video(args.output)
    print(f"Generated sample video: {out}")


if __name__ == "__main__":
    main()
