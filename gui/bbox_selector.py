"""Interactive frame canvas with mouse-drag bounding-box drawing."""

from typing import Optional, Tuple
import cv2
import numpy as np
from PyQt5.QtCore import QPoint, QRect, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QSizePolicy, QWidget


BBox = Tuple[float, float, float, float]


class BBoxCanvas(QWidget):
    """Displays a video/image frame and allows drawing an initial bounding box."""

    bbox_drawn = pyqtSignal(float, float, float, float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

        self._pixmap: Optional[QPixmap] = None
        self._img_w: int = 0
        self._img_h: int = 0

        self._draw_enabled: bool = False
        self._dragging: bool = False
        self._drag_start: Optional[QPoint] = None
        self._drag_end: Optional[QPoint] = None

        self._bbox: Optional[BBox] = None
        self._bbox_is_tracked: bool = False
        self._score: Optional[float] = None

        # Cached display geometry for mapping widget coords <-> image coords
        self._draw_rect: QRect = QRect()

    def set_draw_mode(self, enabled: bool) -> None:
        """Enable or disable interactive bounding-box drawing."""
        self._draw_enabled = enabled
        if not enabled:
            self._dragging = False
            self._drag_start = None
            self._drag_end = None
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
        self.update()

    def set_frame(
        self,
        frame_bgr: Optional[np.ndarray],
        bbox: Optional[BBox] = None,
        is_tracked: bool = False,
        score: Optional[float] = None,
    ) -> None:
        """Update the displayed frame and optional overlay bounding box."""
        if frame_bgr is None:
            self._pixmap = None
            self._img_w = 0
            self._img_h = 0
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
            self._pixmap = QPixmap.fromImage(qimg)
            self._img_w = w
            self._img_h = h

        self._bbox = bbox
        self._bbox_is_tracked = is_tracked
        self._score = score
        self.update()

    def set_bbox_overlay(
        self,
        bbox: Optional[BBox],
        is_tracked: bool = False,
        score: Optional[float] = None,
    ) -> None:
        """Update only the overlay bounding box without re-uploading the frame."""
        self._bbox = bbox
        self._bbox_is_tracked = is_tracked
        self._score = score
        self.update()

    def _compute_draw_rect(self) -> QRect:
        if self._pixmap is None or self._img_w == 0 or self._img_h == 0:
            return QRect()
        avail_w = max(1, self.width() - 16)
        avail_h = max(1, self.height() - 16)
        scale = min(avail_w / self._img_w, avail_h / self._img_h)
        disp_w = max(1, int(round(self._img_w * scale)))
        disp_h = max(1, int(round(self._img_h * scale)))
        x0 = (self.width() - disp_w) // 2
        y0 = (self.height() - disp_h) // 2
        return QRect(x0, y0, disp_w, disp_h)

    def _widget_to_image(self, pt: QPoint) -> Tuple[float, float]:
        r = self._draw_rect
        if r.width() <= 0 or r.height() <= 0 or self._img_w <= 0 or self._img_h <= 0:
            return 0.0, 0.0
        clamped_x = min(max(pt.x(), r.left()), r.right())
        clamped_y = min(max(pt.y(), r.top()), r.bottom())
        ix = (clamped_x - r.left()) * (self._img_w / r.width())
        iy = (clamped_y - r.top()) * (self._img_h / r.height())
        return float(ix), float(iy)

    def _image_rect_to_widget(self, bbox: BBox) -> QRect:
        r = self._draw_rect
        if r.width() <= 0 or r.height() <= 0 or self._img_w <= 0 or self._img_h <= 0:
            return QRect()
        x, y, w, h = bbox
        sx = r.width() / self._img_w
        sy = r.height() / self._img_h
        return QRect(
            int(round(r.left() + x * sx)),
            int(round(r.top() + y * sy)),
            max(1, int(round(w * sx))),
            max(1, int(round(h * sy))),
        )

    def mousePressEvent(self, event) -> None:
        if self._draw_enabled and self._pixmap is not None and event.button() == Qt.LeftButton:
            self._dragging = True
            self._drag_start = event.pos()
            self._drag_end = event.pos()
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            self._drag_end = event.pos()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() == Qt.LeftButton:
            self._dragging = False
            self._drag_end = event.pos()
            if self._drag_start is not None and self._drag_end is not None:
                x1, y1 = self._widget_to_image(self._drag_start)
                x2, y2 = self._widget_to_image(self._drag_end)
                bx = min(x1, x2)
                by = min(y1, y2)
                bw = abs(x2 - x1)
                bh = abs(y2 - y1)
                if bw >= 5.0 and bh >= 5.0:
                    self._bbox = (bx, by, bw, bh)
                    self._bbox_is_tracked = False
                    self._score = None
                    self.bbox_drawn.emit(bx, by, bw, bh)
            self._drag_start = None
            self._drag_end = None
            self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#11161f"))

        if self._pixmap is None:
            painter.setPen(QColor("#8b95a5"))
            painter.setFont(QFont("Segoe UI", 12))
            painter.drawText(
                self.rect(),
                Qt.AlignCenter,
                "Select a Video or Photo to begin.\nThen click 'Draw Box' and drag around the target object.",
            )
            return

        self._draw_rect = self._compute_draw_rect()
        painter.drawPixmap(self._draw_rect, self._pixmap)

        if self._bbox is not None and not self._dragging:
            box_rect = self._image_rect_to_widget(self._bbox)
            color = QColor("#22c55e") if self._bbox_is_tracked else QColor("#f59e0b")
            pen = QPen(color, 3)
            painter.setPen(pen)
            painter.drawRect(box_rect)

            label = (
                f"Tracked ({self._score:.2f})"
                if self._bbox_is_tracked and self._score is not None
                else "Init Box"
            )
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(label) + 12
            th = fm.height() + 6
            tag_y = max(self._draw_rect.top(), box_rect.top() - th)
            tag_rect = QRect(box_rect.left(), tag_y, tw, th)
            painter.fillRect(tag_rect, color)
            painter.setPen(QColor("#0b111a"))
            painter.drawText(tag_rect, Qt.AlignCenter, label)

        if self._dragging and self._drag_start is not None and self._drag_end is not None:
            x1, y1 = self._widget_to_image(self._drag_start)
            x2, y2 = self._widget_to_image(self._drag_end)
            preview_box = (min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            preview_rect = self._image_rect_to_widget(preview_box)
            pen = QPen(QColor("#38bdf8"), 2, Qt.DashLine)
            painter.setPen(pen)
            painter.drawRect(preview_rect)
