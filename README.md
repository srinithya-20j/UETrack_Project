# UETrack Project — Setup & Interactive Tracking GUI

A complete, reproducible implementation of **UETrack** (*UETrack: A Unified and Efficient Framework for Single Object Tracking*, CVPR 2026) from [`kangben258/UETrack`](https://github.com/kangben258/UETrack), paired with a cross-platform **PyQt5 desktop GUI** for video/photo selection, bounding-box drawing, and frame-by-frame tracking playback.

---

## Project Structure

```text
UETrack_Project/
├── UETrack/                     # Official UETrack repository (with CPU/GPU & Windows path compatibility fixes)
├── checkpoints/                 # Pretrained model weights (not committed to Git; downloaded separately)
├── gui/                         # Custom PyQt5 Desktop GUI
│   ├── main.py                  # Application entry point & playback/tracking window
│   ├── bbox_selector.py         # Interactive frame canvas for drawing bounding boxes
│   ├── video_player.py          # Video & photo frame loader with frame-accurate Prev/Next navigation
│   └── tracking_controller.py   # UETrack inference controller
├── scripts/
│   ├── download_checkpoints.py  # Downloads UETrack-T / S / B weights from Hugging Face
│   ├── generate_sample_video.py # Generates a synthetic RGB tracking test video
│   └── test_inference.py        # Headless inference verification script
├── test_videos/                 # Sample videos for testing
├── outputs/                     # Exported tracked videos & annotated images
├── requirements.txt             # Portable Python 3.10 dependencies
├── environment.yml              # Conda environment specification
└── README.md
```

---

## 1. Prerequisites

- **Python 3.10** (or **Miniconda / Anaconda**)
- **VS Code** (optional, recommended)
- **Git** (for cloning / pushing to GitHub)

---

## 2. Environment Setup (Reproducible on Any Computer)

### Option A: Using Python `venv` (No Conda Required)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> If `python` launches a different Python version on Windows, use `py -3.10 -m venv .venv`.

**Linux / macOS:**
```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option B: Using Conda

```bash
conda env create -f environment.yml
conda activate uetrack
```

### Optional: Enable NVIDIA GPU (CUDA) Acceleration

`requirements.txt` installs CPU PyTorch by default so it runs on any computer. If you have an NVIDIA GPU with CUDA 11.7, reinstall PyTorch with CUDA support after activating your environment:

```bash
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
```

The tracker automatically uses `cuda` when available and falls back to `cpu` otherwise.

---

## 3. Configure UETrack Paths

Generate UETrack's local path configuration files (also created automatically by the GUI on first run):

```bash
cd UETrack
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir .
cd ..
```

---

## 4. Download Pretrained Checkpoints

Download a pretrained checkpoint from the official [Hugging Face Model Zoo](https://huggingface.co/kangben258/UETrack/tree/main/uetrack/checkpoints):

```bash
# Fastest for CPU / lightweight testing (~1.0 GB)
python scripts/download_checkpoints.py --variant tiny

# Optional larger variants
python scripts/download_checkpoints.py --variant small
python scripts/download_checkpoints.py --variant base
```

Checkpoints are saved under `checkpoints/` (`uetrack_tiny.tar`, `uetrack_small.tar`, `uetrack_base.tar`).

---

## 5. Generate a Sample Test Video & Verify Inference

A sample video is included/generated via:

```bash
python scripts/generate_sample_video.py
```

Run the headless inference test to verify UETrack runs end-to-end:

```bash
python scripts/test_inference.py
```

---

## 6. Launch the GUI

```bash
python gui/main.py
```

### GUI Controls
- **Select Video**: Open any `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` video (auto-loads `test_videos/sample_tracking.mp4` on startup if present).
- **Select Photo**: Open a single image (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`) to draw and inspect a bounding box.
- **Draw Bounding Box**: Toggle draw mode, then click and drag a rectangle around the target object on the current/first frame.
- **Play / Pause (`Space`)**: Continuously run UETrack tracking across subsequent frames (or pause at any time).
- **Next Frame (`Right Arrow`)**: Step forward one frame (runs UETrack on the next frame if not yet tracked).
- **Prev Frame (`Left Arrow`)**: Step backward one frame and inspect the recorded bounding box.
- **Reset Box**: Clear the current box and tracking history to select a new target.
- **Save Result**: Export the tracked video or annotated photo into `outputs/`.
