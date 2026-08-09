"""UI 공용 위젯 및 테마."""
from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout, QWidget


def ndarray_to_qimage(frame: np.ndarray) -> QImage:
    """BGR numpy 배열 -> QImage (RGB888). 데이터는 복사한다."""
    if frame is None or frame.size == 0:
        return QImage()
    if frame.ndim == 2:
        h, w = frame.shape
        return QImage(frame.data, w, h, w, QImage.Format_Grayscale8).copy()
    frame = np.ascontiguousarray(frame)
    h, w, ch = frame.shape
    if ch == 4:
        return QImage(frame.data, w, h, 4 * w, QImage.Format_ARGB32).copy()
    # BGR -> RGB 는 QImage 의 rgbSwapped 로 처리
    img = QImage(frame.data, w, h, 3 * w, QImage.Format_RGB888)
    return img.rgbSwapped().copy()


class VideoView(QLabel):
    """영상 프레임을 비율 유지하며 표시하는 라벨."""

    def __init__(self, placeholder: str = "영상 없음", parent=None):
        super().__init__(parent)
        self.placeholder = placeholder
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setObjectName("VideoView")
        self.setText(placeholder)
        self._pixmap: Optional[QPixmap] = None

    def show_frame(self, frame: np.ndarray) -> None:
        img = ndarray_to_qimage(frame)
        if img.isNull():
            return
        self._pixmap = QPixmap.fromImage(img)
        self._rescale()

    def clear_frame(self) -> None:
        self._pixmap = None
        self.setPixmap(QPixmap())
        self.setText(self.placeholder)

    def resizeEvent(self, event):  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._pixmap is None:
            return
        scaled = self._pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(scaled)


class ImageTile(QWidget):
    """작은 이미지 + 캡션 (Debug View 용)."""

    def __init__(self, caption: str, size: int = 132, parent=None):
        super().__init__(parent)
        self.tile_size = size
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.image_label = QLabel()
        self.image_label.setFixedSize(size, size)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setObjectName("ImageTile")
        self.image_label.setFrameShape(QFrame.StyledPanel)
        self.image_label.setText("—")

        self.caption_label = QLabel(caption)
        self.caption_label.setAlignment(Qt.AlignCenter)
        self.caption_label.setObjectName("Caption")

        layout.addWidget(self.image_label)
        layout.addWidget(self.caption_label)

    def set_image(self, frame: Optional[np.ndarray]) -> None:
        if frame is None or frame.size == 0:
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("—")
            return
        img = ndarray_to_qimage(frame)
        if img.isNull():
            return
        pix = QPixmap.fromImage(img).scaled(
            self.tile_size, self.tile_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.image_label.setPixmap(pix)


class SectionTitle(QLabel):
    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setObjectName("SectionTitle")


# ------------------------------------------------------------
DARK_QSS = """
* { font-family: "Segoe UI", "Malgun Gothic", sans-serif; font-size: 13px; }

QWidget { background-color: #1e1f22; color: #dcdde0; }

QLabel#AppTitle { font-size: 17px; font-weight: 600; color: #f0f1f3; padding: 4px 2px; }
QLabel#SectionTitle {
    font-size: 14px; font-weight: 600; color: #e8e9ec;
    padding: 3px 0 8px 0; min-height: 20px;
}
QLabel#Caption { color: #8f9296; font-size: 11px; }
QLabel#Hint { color: #8f9296; }
QLabel#VideoView {
    background-color: #141517; border: 1px solid #303236; border-radius: 6px;
    color: #6b6e73;
}
QLabel#ImageTile {
    background-color: #141517; border: 1px solid #303236; border-radius: 4px;
    color: #6b6e73;
}

QLineEdit, QComboBox, QSpinBox, QPlainTextEdit, QTextEdit {
    background-color: #26272b; border: 1px solid #3a3c41; border-radius: 4px;
    padding: 6px 8px; selection-background-color: #3d6ea5;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus { border: 1px solid #5b8cc4; }
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled { color: #6b6e73; }

/* 기본 스핀 버튼은 다크 배경에서 점처럼 보여서 직접 그린다 */
QSpinBox { padding-right: 22px; }
QSpinBox::up-button, QSpinBox::down-button {
    subcontrol-origin: border; width: 18px;
    background-color: #32343a; border-left: 1px solid #3a3c41;
}
QSpinBox::up-button { subcontrol-position: top right; border-top-right-radius: 4px; }
QSpinBox::down-button { subcontrol-position: bottom right; border-bottom-right-radius: 4px; }
QSpinBox::up-button:hover, QSpinBox::down-button:hover { background-color: #3f4148; }
QSpinBox::up-arrow {
    width: 0; height: 0; border-left: 4px solid transparent;
    border-right: 4px solid transparent; border-bottom: 5px solid #c8cace;
}
QSpinBox::down-arrow {
    width: 0; height: 0; border-left: 4px solid transparent;
    border-right: 4px solid transparent; border-top: 5px solid #c8cace;
}

QComboBox::drop-down { border: none; width: 20px; }
QComboBox::down-arrow {
    width: 0; height: 0; border-left: 4px solid transparent;
    border-right: 4px solid transparent; border-top: 5px solid #c8cace;
}
QComboBox QAbstractItemView {
    background-color: #26272b; border: 1px solid #3a3c41;
    selection-background-color: #3d6ea5; outline: none;
}

QPushButton {
    background-color: #32343a; border: 1px solid #43454b; border-radius: 4px;
    padding: 7px 16px; color: #e4e5e8;
}
QPushButton:hover { background-color: #3a3c43; }
QPushButton:pressed { background-color: #2b2d32; }
QPushButton:disabled { background-color: #26272b; color: #626569; border-color: #33353a; }
QPushButton#Primary {
    background-color: #3d6ea5; border-color: #4a7db5; color: #ffffff; font-weight: 600;
}
QPushButton#Primary:hover { background-color: #477cb6; }
QPushButton#Primary:disabled { background-color: #2f3b48; color: #7c8896; }
QPushButton#Danger { background-color: #8c3a3a; border-color: #9d4444; color: #ffffff; }
QPushButton#Danger:hover { background-color: #9c4444; }

QPushButton#NavButton {
    text-align: left; padding: 11px 16px; border: none; border-radius: 0;
    background-color: transparent; font-size: 14px; color: #a8abb0;
}
QPushButton#NavButton:hover { background-color: #26272b; color: #dcdde0; }
QPushButton#NavButton:checked {
    background-color: #2b2d32; color: #ffffff; font-weight: 600;
    border-left: 3px solid #5b8cc4;
}

QWidget#NavPanel { background-color: #191a1c; border-right: 1px solid #2a2b2f; }

QProgressBar {
    background-color: #26272b; border: 1px solid #3a3c41; border-radius: 4px;
    text-align: center; height: 20px; color: #dcdde0;
}
QProgressBar::chunk { background-color: #3d6ea5; border-radius: 3px; }

QTableWidget, QTableView {
    background-color: #212226; alternate-background-color: #26272b;
    gridline-color: #303236; border: 1px solid #303236; border-radius: 4px;
    selection-background-color: #3d6ea5; selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #2a2b30; color: #b9bcc1; padding: 7px 8px;
    border: none; border-right: 1px solid #303236; border-bottom: 1px solid #303236;
    font-weight: 600;
}

QGroupBox {
    border: 1px solid #303236; border-radius: 6px; margin-top: 10px; padding-top: 10px;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: #b9bcc1; }

QScrollBar:vertical { background: #1e1f22; width: 10px; margin: 0; }
QScrollBar::handle:vertical { background: #3d3f45; border-radius: 5px; min-height: 24px; }
QScrollBar::handle:vertical:hover { background: #4a4c53; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
QScrollBar:horizontal { background: #1e1f22; height: 10px; }
QScrollBar::handle:horizontal { background: #3d3f45; border-radius: 5px; min-width: 24px; }

QPlainTextEdit#EventLog {
    font-family: "Consolas", "D2Coding", monospace; font-size: 12px;
    background-color: #17181a;
}
QSplitter::handle { background-color: #2a2b2f; }
QStatusBar { background-color: #191a1c; color: #8f9296; }
QCheckBox { spacing: 7px; }
"""
