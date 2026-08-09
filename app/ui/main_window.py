"""Main window — 좌측 Navigation + QStackedWidget 구성."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from app.common.utils import Config, get_logger
from app.identity.gallery_db import GalleryDB
from app.identity.gallery_matcher import GalleryMatcher
from app.ui.enrollment_page import EnrollmentPage
from app.ui.gallery_page import GalleryPage
from app.ui.inference_page import InferencePage
from app.ui.widgets import DARK_QSS
from app.vision.pipeline import FacePipeline

logger = get_logger(__name__)


class AppContext:
    """설정 / DB / matcher / 모델 파이프라인을 공유하는 컨테이너.

    무거운 모델(YOLO, ONNX)은 처음 필요할 때 한 번만 로딩한다.
    """

    def __init__(self, config: Config):
        self.config = config
        self.db = GalleryDB(config.get("database.path", "data/gallery.db"))
        self.matcher = GalleryMatcher.from_config(config)
        self._pipeline: Optional[FacePipeline] = None
        # 종료 중 뒤늦게 도착한 worker 시그널이 닫힌 DB 를 건드리지 않도록 하는 플래그
        self.closed = False
        self.reload_matcher()

    def get_pipeline(self) -> FacePipeline:
        """모델 파이프라인 반환. 최초 호출 시 로딩(수 초 소요)."""
        if self._pipeline is None:
            QGuiApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                self._pipeline = FacePipeline(self.config)
            finally:
                QGuiApplication.restoreOverrideCursor()
        return self._pipeline

    @property
    def pipeline_loaded(self) -> bool:
        return self._pipeline is not None

    def reload_matcher(self) -> None:
        """Gallery 전체를 메모리에 preload."""
        if self.closed:
            return
        self.matcher.load_from_db(self.db)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.db.close()


class MainWindow(QMainWindow):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.ctx = AppContext(config)

        self.setWindowTitle("Face Recognition PoC — 고정 ID 추적 검증")
        self.resize(1520, 900)
        self._build_ui()

    # ------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ---- 좌측 네비게이션 ----
        nav = QWidget()
        nav.setObjectName("NavPanel")
        nav.setFixedWidth(200)
        nav_layout = QVBoxLayout(nav)
        nav_layout.setContentsMargins(0, 16, 0, 16)
        nav_layout.setSpacing(2)

        title = QLabel("  얼굴 인식 PoC")
        title.setObjectName("AppTitle")
        title.setContentsMargins(12, 0, 0, 12)
        nav_layout.addWidget(title)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        for index, label in enumerate(["인물 등록", "실시간 인식", "등록 인물 관리"]):
            button = QPushButton(label)
            button.setObjectName("NavButton")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            self.nav_group.addButton(button, index)
            nav_layout.addWidget(button)
        nav_layout.addStretch(1)

        self.provider_label = QLabel("")
        self.provider_label.setObjectName("Caption")
        self.provider_label.setContentsMargins(12, 0, 12, 0)
        self.provider_label.setWordWrap(True)
        nav_layout.addWidget(self.provider_label)

        layout.addWidget(nav)

        # ---- 본문 ----
        self.stack = QStackedWidget()
        self.enrollment_page = EnrollmentPage(self.ctx)
        self.inference_page = InferencePage(self.ctx)
        self.gallery_page = GalleryPage(self.ctx)

        self.stack.addWidget(self.enrollment_page)
        self.stack.addWidget(self.inference_page)
        self.stack.addWidget(self.gallery_page)
        layout.addWidget(self.stack, 1)

        self.setCentralWidget(central)

        self.nav_group.idClicked.connect(self._on_nav)
        self.nav_group.button(0).setChecked(True)

        # gallery 변경 시 서로 갱신
        self.enrollment_page.gallery_changed.connect(self._on_gallery_changed)
        self.gallery_page.gallery_changed.connect(self._on_gallery_changed)

        self.setStatusBar(QStatusBar())
        self._update_status()

    # ------------------------------------------------------------
    def _on_nav(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        if index == 2:
            self.gallery_page.refresh()
        elif index == 0:
            self.enrollment_page.refresh()

    def _on_gallery_changed(self) -> None:
        if self.ctx.closed:
            return
        self.ctx.reload_matcher()
        self.gallery_page.refresh()
        self.enrollment_page.refresh()
        self._update_status()

    def _update_status(self) -> None:
        if self.ctx.closed:
            return
        stats = self.ctx.db.stats()
        db_path = self.ctx.db.db_path
        self.statusBar().showMessage(
            f"Gallery: {stats['persons']}명 / embedding {stats['embeddings']}개   |   DB: {db_path}"
        )
        if self.ctx.pipeline_loaded:
            enc = self.ctx._pipeline.encoder  # noqa: SLF001 - 상태 표시 목적
            self.provider_label.setText(f"Encoder provider:\n{enc.provider}")

    # ------------------------------------------------------------
    def closeEvent(self, event):  # noqa: N802 - Qt API
        self.inference_page.shutdown()
        self.enrollment_page.shutdown()
        self.ctx.close()
        super().closeEvent(event)


def apply_theme(app: QApplication, theme: str = "dark") -> None:
    """전체 UI 를 한 가지 테마로 통일한다 (기본 dark)."""
    if theme == "dark":
        app.setStyleSheet(DARK_QSS)
    else:
        app.setStyleSheet("")
