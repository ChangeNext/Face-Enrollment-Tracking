"""등록 인물 관리 화면."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.common.utils import get_logger
from app.ui.widgets import ImageTile, SectionTitle

logger = get_logger(__name__)


class GalleryPage(QWidget):
    """등록된 인물 목록 조회 / 상세 / 삭제."""

    gallery_changed = Signal()

    def __init__(self, app_context, parent=None):
        super().__init__(parent)
        self.ctx = app_context
        self._persons: list = []
        self._build_ui()
        self.refresh()

    # ------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        header = QHBoxLayout()
        header.addWidget(SectionTitle("등록 인물 관리"))
        header.addStretch(1)
        self.reload_button = QPushButton("새로고침")
        self.reload_button.clicked.connect(self.refresh)
        header.addWidget(self.reload_button)
        root.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(16)

        # 왼쪽: 목록
        left = QVBoxLayout()
        left.setSpacing(8)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            ["Target ID", "Person ID", "이름", "Embedding 수", "등록 시각"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.itemSelectionChanged.connect(self._on_selection)
        h = self.table.horizontalHeader()
        h.setSectionResizeMode(QHeaderView.ResizeToContents)
        h.setSectionResizeMode(2, QHeaderView.Stretch)
        left.addWidget(self.table, 1)

        self.summary_label = QLabel("—")
        self.summary_label.setObjectName("Caption")
        left.addWidget(self.summary_label)

        left_widget = QWidget()
        left_widget.setLayout(left)
        body.addWidget(left_widget, 2)

        # 오른쪽: 상세
        detail_box = QGroupBox("인물 상세")
        detail = QVBoxLayout(detail_box)
        detail.setSpacing(10)

        face_row = QHBoxLayout()
        self.face_tile = ImageTile("대표 얼굴", 148)
        face_row.addWidget(self.face_tile)
        face_row.addStretch(1)
        detail.addLayout(face_row)

        self.detail_label = QLabel("목록에서 인물을 선택하세요.")
        self.detail_label.setWordWrap(True)
        self.detail_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.detail_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        detail.addWidget(self.detail_label, 1)

        self.delete_button = QPushButton("삭제")
        self.delete_button.setObjectName("Danger")
        self.delete_button.setEnabled(False)
        self.delete_button.clicked.connect(self._delete_selected)
        detail.addWidget(self.delete_button)

        detail_box.setFixedWidth(320)
        body.addWidget(detail_box)

        root.addLayout(body, 1)

    # ------------------------------------------------------------
    def refresh(self) -> None:
        if self.ctx.closed:
            return
        self._persons = self.ctx.db.list_persons()
        self.table.setRowCount(len(self._persons))
        for row, p in enumerate(self._persons):
            values = [
                str(p.target_id),
                p.person_id,
                p.name,
                str(p.embedding_count),
                p.created_at,
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                if col == 0:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(row, col, item)

        stats = self.ctx.db.stats()
        self.summary_label.setText(
            f"총 {stats['persons']}명 / embedding {stats['embeddings']}개"
        )
        self._clear_detail()

    # ------------------------------------------------------------
    def _selected_person(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._persons):
            return self._persons[idx]
        return None

    def _on_selection(self) -> None:
        person = self._selected_person()
        if person is None:
            self._clear_detail()
            return

        self.delete_button.setEnabled(True)
        embeddings = self.ctx.db.get_embeddings(person.person_id)

        # 대표 얼굴: FRONTAL 우선, 품질 점수가 가장 높은 것
        best = None
        for rec in embeddings:
            if not rec.preview_path or not Path(rec.preview_path).exists():
                continue
            score = rec.quality_score + (0.5 if rec.pose == "FRONTAL" else 0.0)
            if best is None or score > best[0]:
                best = (score, rec.preview_path)

        if best is not None:
            img = cv2.imread(best[1])
            self.face_tile.set_image(img)
        else:
            self.face_tile.set_image(None)

        self.detail_label.setText(
            f"이름: {person.name}\n"
            f"Target ID (고정 ID): {person.target_id}\n"
            f"Person ID: {person.person_id}\n"
            f"등록 시각: {person.created_at}\n\n"
            f"LEFT: {person.left_count}\n"
            f"FRONTAL: {person.frontal_count}\n"
            f"RIGHT: {person.right_count}\n"
            f"전체 embedding: {person.embedding_count}\n\n"
            f"원본 영상:\n{person.source_video or '—'}"
        )

    def _clear_detail(self) -> None:
        self.delete_button.setEnabled(False)
        self.face_tile.set_image(None)
        self.detail_label.setText("목록에서 인물을 선택하세요.")

    # ------------------------------------------------------------
    def _delete_selected(self) -> None:
        person = self._selected_person()
        if person is None:
            return

        reply = QMessageBox.question(
            self,
            "인물 삭제 확인",
            f"다음 인물을 Gallery 에서 삭제할까요?\n\n"
            f"    이름      : {person.name}\n"
            f"    Target ID : {person.target_id}\n"
            f"    Person ID : {person.person_id}\n"
            f"    Embedding : {person.embedding_count}개\n\n"
            f"삭제하면 되돌릴 수 없습니다.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        if self.ctx.db.delete_person(person.person_id):
            # preview 파일도 정리
            preview_dir = Path(self.ctx.config.get("database.preview_dir", "data/previews"))
            target = preview_dir / person.person_id
            if not target.is_absolute():
                from app.common.utils import resolve_path

                target = resolve_path(target)
            if target.exists():
                for f in target.glob("*.jpg"):
                    try:
                        f.unlink()
                    except OSError:
                        pass
                try:
                    target.rmdir()
                except OSError:
                    pass

            self.refresh()
            self.gallery_changed.emit()
            QMessageBox.information(self, "삭제 완료", f"'{person.name}' 을(를) 삭제했습니다.")
        else:
            QMessageBox.warning(self, "삭제 실패", "해당 인물을 찾을 수 없습니다.")
