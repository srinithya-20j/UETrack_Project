"""PyQt5 desktop application for UETrack single-object tracking."""

from pathlib import Path
import sys
from typing import Optional
import cv2
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gui.bbox_selector import BBox, BBoxCanvas
from gui.tracking_controller import UETrackController
from gui.video_player import MediaSource


class ModelLoadWorker(QThread):
    """Loads UETrack model weights in the background so the UI stays responsive."""

    loaded = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, controller: UETrackController, variant: str, ckpt_path: Optional[Path]) -> None:
        super().__init__()
        self.controller = controller
        self.variant = variant
        self.ckpt_path = ckpt_path

    def run(self) -> None:
        try:
            self.controller.load_model(self.variant, self.ckpt_path)
            self.loaded.emit(self.controller.device_label)
        except Exception as exc:
            self.failed.emit(str(exc))


class PlayTrackingWorker(QThread):
    """Continuously tracks frames forward until paused or reaching the end of the video."""

    frame_ready = pyqtSignal(int, object, object, bool, object, float)
    finished_playback = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        media: MediaSource,
        controller: UETrackController,
        start_idx: int,
    ) -> None:
        super().__init__()
        self.media = media
        self.controller = controller
        self.start_idx = start_idx
        self._stop_requested = False

    def request_stop(self) -> None:
        self._stop_requested = True

    def run(self) -> None:
        idx = self.start_idx
        total = self.media.total_frames
        try:
            while not self._stop_requested and idx < total:
                frame = self.media.get_frame(idx)
                if frame is None:
                    break

                if self.controller.has_box(idx):
                    bbox, score, is_tracked = self.controller.get_box(idx)
                    fps = self.controller.last_fps
                elif (
                    self.controller.init_frame_idx is not None
                    and idx > self.controller.init_frame_idx
                    and self.controller.tracker is not None
                ):
                    last_idx = (
                        self.controller.last_tracked_idx
                        if self.controller.last_tracked_idx is not None
                        else self.controller.init_frame_idx
                    )
                    for step_idx in range(last_idx + 1, idx):
                        if not self.controller.has_box(step_idx):
                            step_frame = self.media.get_frame(step_idx)
                            if step_frame is not None:
                                self.controller.track_next(step_idx, step_frame)
                    bbox, score, fps = self.controller.track_next(idx, frame)
                    is_tracked = True
                else:
                    bbox, score, is_tracked, fps = None, None, False, 0.0

                self.frame_ready.emit(idx, frame, bbox, is_tracked, score, fps)
                idx += 1
                # Pace playback gently when replaying cached frames
                if not is_tracked and self.media.fps > 0:
                    self.msleep(max(10, int(1000 / min(self.media.fps, 60.0))))

            if self._stop_requested:
                self.finished_playback.emit("Paused")
            else:
                self.finished_playback.emit("Reached end of video")
        except Exception as exc:
            self.failed.emit(str(exc))


class UETrackMainWindow(QMainWindow):
    """Main desktop GUI window implementing video/photo selection, box drawing, and playback."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("UETrack — Unified Single Object Tracking")
        self.resize(1040, 720)

        self.media = MediaSource()
        self.controller = UETrackController()
        self.current_idx: int = 0
        self.custom_checkpoint: Optional[Path] = None

        self._load_worker: Optional[ModelLoadWorker] = None
        self._play_worker: Optional[PlayTrackingWorker] = None
        self._pending_init_bbox: Optional[BBox] = None

        self._build_ui()
        self._apply_theme()
        self._update_controls()

        # Auto-load sample video if present so the user can test immediately
        sample_video = PROJECT_ROOT / "test_videos" / "sample_tracking.mp4"
        if sample_video.exists():
            self._open_video_path(sample_video)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Top toolbar: Media & Model
        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)

        self.btn_video = QPushButton("Select Video")
        self.btn_video.clicked.connect(self.on_select_video)
        top_bar.addWidget(self.btn_video)

        self.btn_photo = QPushButton("Select Photo")
        self.btn_photo.clicked.connect(self.on_select_photo)
        top_bar.addWidget(self.btn_photo)

        self.btn_draw = QPushButton("Draw Bounding Box")
        self.btn_draw.setCheckable(True)
        self.btn_draw.toggled.connect(self.on_toggle_draw)
        top_bar.addWidget(self.btn_draw)

        self.btn_reset = QPushButton("Reset Box")
        self.btn_reset.clicked.connect(self.on_reset_box)
        top_bar.addWidget(self.btn_reset)

        top_bar.addStretch(1)

        top_bar.addWidget(QLabel("Model:"))
        self.combo_model = QComboBox()
        self.combo_model.addItems(self.controller.available_variants())
        self.combo_model.currentTextChanged.connect(self.on_variant_changed)
        top_bar.addWidget(self.combo_model)

        self.btn_load_ckpt = QPushButton("Load Checkpoint...")
        self.btn_load_ckpt.clicked.connect(self.on_choose_checkpoint)
        top_bar.addWidget(self.btn_load_ckpt)

        self.btn_export = QPushButton("Save Result")
        self.btn_export.clicked.connect(self.on_export_result)
        top_bar.addWidget(self.btn_export)

        root.addLayout(top_bar)

        # Center frame canvas
        self.canvas = BBoxCanvas()
        self.canvas.bbox_drawn.connect(self.on_bbox_drawn)
        root.addWidget(self.canvas, stretch=1)

        # Timeline slider
        slider_row = QHBoxLayout()
        self.lbl_frame = QLabel("Frame: 0 / 0")
        self.lbl_frame.setMinimumWidth(120)
        slider_row.addWidget(self.lbl_frame)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(0)
        self.slider.sliderMoved.connect(self.on_slider_moved)
        slider_row.addWidget(self.slider, stretch=1)

        self.lbl_bbox = QLabel("BBox: —")
        self.lbl_bbox.setMinimumWidth(220)
        self.lbl_bbox.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        slider_row.addWidget(self.lbl_bbox)

        root.addLayout(slider_row)

        # Bottom playback controls
        nav_bar = QHBoxLayout()
        nav_bar.setSpacing(10)

        self.btn_prev = QPushButton("◀ Prev Frame")
        self.btn_prev.setShortcut("Left")
        self.btn_prev.clicked.connect(self.on_prev_frame)
        nav_bar.addWidget(self.btn_prev)

        self.btn_play = QPushButton("▶ Play / Track")
        self.btn_play.setShortcut("Space")
        self.btn_play.clicked.connect(self.on_play_pause)
        nav_bar.addWidget(self.btn_play)

        self.btn_next = QPushButton("Next Frame ▶")
        self.btn_next.setShortcut("Right")
        self.btn_next.clicked.connect(self.on_next_frame)
        nav_bar.addWidget(self.btn_next)

        nav_bar.addStretch(1)

        self.lbl_metrics = QLabel("Device: Ready | FPS: — | Score: —")
        nav_bar.addWidget(self.lbl_metrics)

        root.addLayout(nav_bar)

        self.statusBar().showMessage("Load a video or photo, click 'Draw Bounding Box', and drag on the frame.")

    def _apply_theme(self) -> None:
        self.setFont(QFont("Segoe UI", 9))
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0f172a;
                color: #e2e8f0;
            }
            QPushButton {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 7px 14px;
                font-weight: 600;
            }
            QPushButton:hover {
                background-color: #334155;
            }
            QPushButton:disabled {
                color: #64748b;
                background-color: #131c2e;
            }
            QPushButton:checked {
                background-color: #0284c7;
                border-color: #38bdf8;
                color: #ffffff;
            }
            QComboBox {
                background-color: #1e293b;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 6px 10px;
                min-width: 190px;
            }
            QSlider::groove:horizontal {
                height: 6px;
                background: #1e293b;
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #38bdf8;
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }
            QStatusBar {
                background-color: #0b1120;
                color: #94a3b8;
            }
            """
        )

    def _is_playing(self) -> bool:
        return self._play_worker is not None and self._play_worker.isRunning()

    def _is_loading(self) -> bool:
        return self._load_worker is not None and self._load_worker.isRunning()

    def _update_controls(self) -> None:
        has_media = self.media.total_frames > 0
        is_video = has_media and not self.media.is_photo
        playing = self._is_playing()
        loading = self._is_loading()
        has_init = self.controller.init_frame_idx is not None

        self.btn_video.setEnabled(not playing and not loading)
        self.btn_photo.setEnabled(not playing and not loading)
        self.btn_draw.setEnabled(has_media and not playing and not loading)
        self.btn_reset.setEnabled(has_media and has_init and not playing and not loading)
        self.combo_model.setEnabled(not playing and not loading)
        self.btn_load_ckpt.setEnabled(not playing and not loading)
        self.btn_export.setEnabled(has_media and has_init and not playing and not loading)

        self.btn_prev.setEnabled(is_video and not playing and not loading and self.current_idx > 0)
        self.btn_next.setEnabled(
            is_video and not playing and not loading and self.current_idx < self.media.total_frames - 1
        )
        self.btn_play.setEnabled(is_video and not loading and has_init)
        self.btn_play.setText("⏸ Pause" if playing else "▶ Play / Track")
        self.slider.setEnabled(is_video and not playing and not loading)

    def _show_frame(self, idx: int) -> None:
        frame = self.media.get_frame(idx)
        if frame is None:
            return
        self.current_idx = idx
        bbox, score, is_tracked = self.controller.get_box(idx)
        self.canvas.set_frame(frame, bbox=bbox, is_tracked=is_tracked, score=score)
        self._update_readouts(bbox, score)
        self._update_controls()

    def _update_readouts(self, bbox: Optional[BBox], score: Optional[float]) -> None:
        total = self.media.total_frames
        display_idx = self.current_idx + 1 if total > 0 else 0
        self.lbl_frame.setText(f"Frame: {display_idx} / {total}")
        self.slider.blockSignals(True)
        self.slider.setMaximum(max(0, total - 1))
        self.slider.setValue(self.current_idx)
        self.slider.blockSignals(False)

        if bbox is not None:
            self.lbl_bbox.setText(
                f"BBox: ({bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}×{bbox[3]:.0f})"
            )
        else:
            self.lbl_bbox.setText("BBox: —")

        fps_str = f"{self.controller.last_fps:.1f}" if self.controller.last_fps > 0 else "—"
        score_str = f"{score:.2f}" if score is not None else "—"
        self.lbl_metrics.setText(f"Device: {self.controller.device_label} | FPS: {fps_str} | Score: {score_str}")

    def on_select_video(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            str(PROJECT_ROOT / "test_videos"),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if path_str:
            self._open_video_path(Path(path_str))

    def _open_video_path(self, path: Path) -> None:
        try:
            self.media.load_video(path)
        except Exception as exc:
            QMessageBox.critical(self, "Video Load Error", str(exc))
            return
        self.controller.reset_tracking()
        self.current_idx = 0
        self.btn_draw.setChecked(True)
        self._show_frame(0)
        self.statusBar().showMessage(
            f"Loaded video: {path.name} ({self.media.width}×{self.media.height}, {self.media.total_frames} frames). "
            "Draw a bounding box on the frame to start tracking."
        )

    def on_select_photo(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select Photo",
            str(PROJECT_ROOT),
            "Image Files (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)",
        )
        if not path_str:
            return
        path = Path(path_str)
        try:
            self.media.load_photo(path)
        except Exception as exc:
            QMessageBox.critical(self, "Image Load Error", str(exc))
            return
        self.controller.reset_tracking()
        self.current_idx = 0
        self.btn_draw.setChecked(True)
        self._show_frame(0)
        self.statusBar().showMessage(
            f"Loaded photo: {path.name} ({self.media.width}×{self.media.height}). "
            "Draw a bounding box around the object."
        )

    def on_toggle_draw(self, checked: bool) -> None:
        self.canvas.set_draw_mode(checked)
        if checked:
            self.statusBar().showMessage("Draw Mode active: click and drag on the image to select the target.")

    def on_variant_changed(self, _text: str) -> None:
        self.custom_checkpoint = None
        self.controller.tracker = None
        self.controller.loaded_variant = None
        self.controller.reset_tracking()
        if self.media.total_frames > 0:
            self._show_frame(self.current_idx)

    def on_choose_checkpoint(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select UETrack Checkpoint (.tar / .pth)",
            str(PROJECT_ROOT / "checkpoints"),
            "Checkpoint Files (*.tar *.pth *.pt);;All Files (*)",
        )
        if path_str:
            self.custom_checkpoint = Path(path_str)
            self.controller.tracker = None
            self.statusBar().showMessage(f"Selected checkpoint: {self.custom_checkpoint.name}")

    def on_bbox_drawn(self, x: float, y: float, w: float, h: float) -> None:
        bbox: BBox = (x, y, w, h)
        self.btn_draw.setChecked(False)

        if self.media.is_photo:
            # For a single photo, display the drawn box directly without needing video tracking
            self.controller.init_frame_idx = self.current_idx
            self.controller.boxes[self.current_idx] = bbox
            self.controller.scores[self.current_idx] = 1.0
            self._show_frame(self.current_idx)
            self.statusBar().showMessage(
                f"Bounding box drawn on photo: ({x:.0f}, {y:.0f}, {w:.0f}×{h:.0f})."
            )
            return

        if self.controller.tracker is None:
            self._pending_init_bbox = bbox
            self._start_model_load()
        else:
            self._apply_init_bbox(bbox)

    def _start_model_load(self) -> None:
        variant = self.combo_model.currentText()
        self.statusBar().showMessage(f"Loading {variant} weights... (first load may take a moment)")
        self._load_worker = ModelLoadWorker(self.controller, variant, self.custom_checkpoint)
        self._load_worker.loaded.connect(self._on_model_loaded)
        self._load_worker.failed.connect(self._on_model_load_failed)
        self._load_worker.start()
        self._update_controls()

    def _on_model_loaded(self, device_label: str) -> None:
        if self._load_worker is not None:
            self._load_worker.wait(5000)
            self._load_worker = None
        if self._pending_init_bbox is not None:
            bbox = self._pending_init_bbox
            self._pending_init_bbox = None
            self._apply_init_bbox(bbox)
        else:
            self._update_controls()
        self.statusBar().showMessage(f"UETrack loaded on {device_label}. Press Play or Next Frame to track.")

    def _on_model_load_failed(self, err: str) -> None:
        if self._load_worker is not None:
            self._load_worker.wait(5000)
            self._load_worker = None
        self._pending_init_bbox = None
        self._update_controls()
        QMessageBox.critical(self, "Model Load Error", err)
        self.statusBar().showMessage("Failed to load UETrack model.")

    def _apply_init_bbox(self, bbox: BBox) -> None:
        frame = self.media.get_frame(self.current_idx)
        if frame is None:
            return
        try:
            self.controller.initialize_box(self.current_idx, frame, bbox)
        except Exception as exc:
            QMessageBox.critical(self, "Initialization Error", str(exc))
            return
        self._show_frame(self.current_idx)
        self.statusBar().showMessage(
            f"Initialized UETrack at frame {self.current_idx + 1}. Click Play or Next Frame to track."
        )

    def on_reset_box(self) -> None:
        self.controller.reset_tracking()
        self.btn_draw.setChecked(True)
        self._show_frame(self.current_idx)
        self.statusBar().showMessage("Tracking reset. Draw a new bounding box.")

    def on_prev_frame(self) -> None:
        if self.current_idx > 0:
            self._show_frame(self.current_idx - 1)

    def on_next_frame(self) -> None:
        if self.current_idx >= self.media.total_frames - 1:
            return
        next_idx = self.current_idx + 1
        frame = self.media.get_frame(next_idx)
        if frame is None:
            return

        if (
            not self.controller.has_box(next_idx)
            and self.controller.init_frame_idx is not None
            and next_idx > self.controller.init_frame_idx
        ):
            # Ensure intermediate frames from last_tracked_idx+1..next_idx are tracked sequentially
            last_idx = (
                self.controller.last_tracked_idx
                if self.controller.last_tracked_idx is not None
                else self.controller.init_frame_idx
            )
            start = last_idx + 1
            for step_idx in range(start, next_idx + 1):
                step_frame = self.media.get_frame(step_idx)
                if step_frame is not None:
                    self.controller.track_next(step_idx, step_frame)

        self._show_frame(next_idx)

    def on_slider_moved(self, value: int) -> None:
        if not self._is_playing():
            self._show_frame(value)

    def on_play_pause(self) -> None:
        if self._is_playing():
            assert self._play_worker is not None
            self._play_worker.request_stop()
            self.statusBar().showMessage("Pausing...")
            return

        if self.controller.init_frame_idx is None:
            QMessageBox.information(self, "Draw Box First", "Please draw a bounding box before playing.")
            return

        start_idx = self.current_idx
        if self.current_idx >= self.media.total_frames - 1:
            start_idx = self.controller.init_frame_idx

        self._play_worker = PlayTrackingWorker(self.media, self.controller, start_idx)
        self._play_worker.frame_ready.connect(self._on_playback_frame)
        self._play_worker.finished_playback.connect(self._on_playback_finished)
        self._play_worker.failed.connect(self._on_playback_failed)
        self._play_worker.start()
        self._update_controls()
        self.statusBar().showMessage("Tracking and playing...")

    def _on_playback_frame(
        self,
        idx: int,
        frame: object,
        bbox: object,
        is_tracked: bool,
        score: object,
        fps: float,
    ) -> None:
        self.current_idx = idx
        if fps > 0:
            self.controller.last_fps = fps
        self.canvas.set_frame(frame, bbox=bbox, is_tracked=is_tracked, score=score)
        self._update_readouts(bbox, score)

    def _on_playback_finished(self, reason: str) -> None:
        if self._play_worker is not None:
            self._play_worker.wait(5000)
            self._play_worker = None
        self._update_controls()
        self.statusBar().showMessage(reason)

    def _on_playback_failed(self, err: str) -> None:
        if self._play_worker is not None:
            self._play_worker.wait(5000)
            self._play_worker = None
        self._update_controls()
        QMessageBox.critical(self, "Tracking Error", err)
        self.statusBar().showMessage("Tracking stopped due to an error.")

    def on_export_result(self) -> None:
        if self.media.total_frames == 0:
            return
        outputs_dir = PROJECT_ROOT / "outputs"
        outputs_dir.mkdir(parents=True, exist_ok=True)

        if self.media.is_photo:
            default_name = outputs_dir / "annotated_photo.png"
            out_str, _ = QFileDialog.getSaveFileName(
                self, "Save Annotated Photo", str(default_name), "PNG Image (*.png);;JPEG Image (*.jpg)"
            )
            if not out_str:
                return
            frame = self.media.get_frame(0)
            if frame is None:
                return
            vis = frame.copy()
            bbox, _, _ = self.controller.get_box(0)
            if bbox is not None:
                x, y, w, h = [int(round(v)) for v in bbox]
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 210, 90), 2)
            cv2.imwrite(out_str, vis)
            self.statusBar().showMessage(f"Saved annotated photo to {out_str}")
            return

        default_name = outputs_dir / "tracked_output.mp4"
        out_str, _ = QFileDialog.getSaveFileName(
            self, "Save Tracked Video", str(default_name), "MP4 Video (*.mp4)"
        )
        if not out_str:
            return
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_str, fourcc, self.media.fps, (self.media.width, self.media.height))
        saved_count = 0
        for idx in range(self.media.total_frames):
            frame = self.media.get_frame(idx)
            if frame is None:
                continue
            vis = frame.copy()
            bbox, score, _ = self.controller.get_box(idx)
            if bbox is not None:
                x, y, w, h = [int(round(v)) for v in bbox]
                cv2.rectangle(vis, (x, y), (x + w, y + h), (34, 197, 94), 2)
                if score is not None:
                    cv2.putText(
                        vis,
                        f"{score:.2f}",
                        (x, max(16, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (34, 197, 94),
                        2,
                    )
                saved_count += 1
            writer.write(vis)
        writer.release()
        self.statusBar().showMessage(f"Saved video ({saved_count} boxed frames) to {out_str}")

    def closeEvent(self, event) -> None:
        if self._play_worker is not None and self._play_worker.isRunning():
            self._play_worker.request_stop()
            self._play_worker.wait(5000)
        if self._load_worker is not None and self._load_worker.isRunning():
            self._load_worker.wait(15000)
        self.media.close()
        super().closeEvent(event)


def main() -> None:
    app = QApplication(sys.argv)
    window = UETrackMainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
