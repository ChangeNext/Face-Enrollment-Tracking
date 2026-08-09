"""인물 등록 화면."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.common.types import EnrollmentProgress, EnrollmentResult
from app.common.utils import get_logger
from app.ui.widgets import ImageTile, SectionTitle, VideoView
from app.workers.enrollment_worker import EnrollmentWorker

logger = get_logger(__name__)

VIDEO_FILTER = "영상 파일 (*.mp4 *.avi *.mov *.mkv *.wmv *.m4v);;모든 파일 (*.*)"


class EnrollmentPage(QWidget):
    """영상 1개로 한 사람을 Gallery 에 등록한다."""

    gallery_changed = Signal()

    def __init__(self, app_context, parent=None):
        super().__init__(parent)
        self.ctx = app_context
        self.worker: Optional[EnrollmentWorker] = None
        self._build_ui()

    # ------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(16)

        # ---------------- 왼쪽: 입력 + 진행 상황 ----------------
        left = QVBoxLayout()
        left.setSpacing(12)

        left.addWidget(SectionTitle("인물 등록"))
        hint = QLabel(
            "약 10초 분량의 얼굴 영상을 등록합니다.\n\n"
            "촬영 요령\n"
            "  · 왼쪽 → 정면 → 오른쪽 순서로 10초에 걸쳐 천천히 한 번만 돌립니다\n"
            "  · 좌우 각각 30~45도까지, 눈이 카메라에서 벗어나지 않을 만큼\n"
            "  · 얼굴이 화면 높이의 1/3 이상 되도록 가까이\n"
            "  · 밝고 고른 조명, 화면에는 한 사람만\n"
            "  · 안경 반사·머리카락으로 눈이 가리지 않게"
        )
        hint.setObjectName("Hint")
        hint.setWordWrap(True)
        left.addWidget(hint)

        # 입력 폼
        form_box = QGroupBox("등록 정보")
        form = QFormLayout(form_box)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setSpacing(10)

        file_row = QHBoxLayout()
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("등록할 얼굴 영상을 선택하세요")
        self.browse_button = QPushButton("파일 선택")
        self.browse_button.clicked.connect(self._browse)
        file_row.addWidget(self.video_edit, 1)
        file_row.addWidget(self.browse_button)
        file_widget = QWidget()
        file_widget.setLayout(file_row)
        file_row.setContentsMargins(0, 0, 0, 0)
        form.addRow("영상 파일", file_widget)

        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("예: 유재석")
        form.addRow("이름", self.name_edit)

        self.target_spin = QSpinBox()
        self.target_spin.setRange(1, 999_999)
        self.target_spin.setValue(1)
        self.target_spin.setToolTip(
            "이 사람에게 영구적으로 부여할 고정 ID 입니다.\n"
            "추적 중 track_id 가 바뀌어도 이 ID 는 유지됩니다. 중복될 수 없습니다."
        )
        form.addRow("고정 ID (target_id)", self.target_spin)

        left.addWidget(form_box)

        button_row = QHBoxLayout()
        self.start_button = QPushButton("등록 시작")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self._start)
        self.cancel_button = QPushButton("중단")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._cancel)
        button_row.addWidget(self.start_button, 1)
        button_row.addWidget(self.cancel_button)
        left.addLayout(button_row)

        # 진행 상황
        stats_box = QGroupBox("진행 상황")
        grid = QGridLayout(stats_box)
        grid.setSpacing(8)
        self.stat_labels: dict[str, QLabel] = {}
        entries = [
            ("frames", "처리 프레임"),
            ("faces", "검출된 얼굴"),
            ("valid", "유효 얼굴"),
            ("selected", "선택된 embedding"),
            ("left", "LEFT"),
            ("frontal", "FRONTAL"),
            ("right", "RIGHT"),
        ]
        for i, (key, label) in enumerate(entries):
            r, c = divmod(i, 2)
            cap = QLabel(label)
            cap.setObjectName("Caption")
            val = QLabel("0")
            val.setStyleSheet("font-size: 15px; font-weight: 600;")
            holder = QVBoxLayout()
            holder.setSpacing(1)
            holder.addWidget(cap)
            holder.addWidget(val)
            w = QWidget()
            w.setLayout(holder)
            grid.addWidget(w, r, c)
            self.stat_labels[key] = val

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        grid.addWidget(self.progress_bar, (len(entries) + 1) // 2, 0, 1, 2)
        left.addWidget(stats_box)

        # 결과 요약
        self.summary_box = QGroupBox("등록 결과")
        summary_layout = QVBoxLayout(self.summary_box)
        self.summary_label = QLabel("아직 등록된 결과가 없습니다.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        summary_layout.addWidget(self.summary_label)
        left.addWidget(self.summary_box)

        left.addStretch(1)

        left_widget = QWidget()
        left_widget.setLayout(left)
        left_widget.setFixedWidth(430)
        root.addWidget(left_widget)

        # ---------------- 오른쪽: 미리보기 + 로그 ----------------
        right = QVBoxLayout()
        right.setSpacing(10)
        right.addWidget(SectionTitle("영상 미리보기"))

        self.preview = VideoView("영상을 선택하고 [등록 시작]을 누르세요")
        right.addWidget(self.preview, 3)

        aligned_row = QHBoxLayout()
        aligned_row.addStretch(1)
        self.aligned_tile = ImageTile("정렬된 얼굴 112x112", 120)
        aligned_row.addWidget(self.aligned_tile)
        aligned_row.addStretch(1)
        right.addLayout(aligned_row)

        right.addWidget(SectionTitle("로그"))
        self.log_view = QPlainTextEdit()
        self.log_view.setObjectName("EventLog")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(500)
        right.addWidget(self.log_view, 1)

        right_widget = QWidget()
        right_widget.setLayout(right)
        root.addWidget(right_widget, 1)

    # ------------------------------------------------------------
    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "등록할 영상 선택", "", VIDEO_FILTER)
        if path:
            self.video_edit.setText(path)
            self._show_first_frame(path)

    def _show_first_frame(self, path: str) -> None:
        import cv2

        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            self.preview.show_frame(frame)

    # ------------------------------------------------------------
    def _start(self) -> None:
        name = self.name_edit.text().strip()
        target_id = int(self.target_spin.value())
        video = self.video_edit.text().strip()

        if not name:
            QMessageBox.warning(self, "입력 확인", "이름을 입력하세요.")
            return
        if not video or not Path(video).exists():
            QMessageBox.warning(self, "입력 확인", "유효한 영상 파일을 선택하세요.")
            return

        db = self.ctx.db
        if db.target_id_exists(target_id):
            existing = db.get_person_by_target_id(target_id)
            QMessageBox.critical(
                self,
                "고정 ID 중복",
                f"고정 ID {target_id} 는 이미 사용 중입니다.\n\n"
                f"    이름      : {existing.name}\n"
                f"    Person ID : {existing.person_id}\n\n"
                f"다른 고정 ID 를 입력하거나, [등록 인물 관리]에서 기존 인물을 삭제하세요.",
            )
            return

        if db.name_exists(name):
            reply = QMessageBox.question(
                self,
                "이름 중복",
                f"'{name}' 이름이 이미 등록되어 있습니다.\n"
                f"동명이인일 수 있으니 그대로 진행할까요?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        try:
            pipeline = self.ctx.get_pipeline()
        except Exception as exc:  # noqa: BLE001 - 모델 파일 문제를 그대로 노출
            QMessageBox.critical(self, "모델 로딩 실패", str(exc))
            return

        self.log_view.clear()
        self.summary_label.setText("등록 진행 중...")
        self._reset_stats()
        self._set_running(True)

        self.worker = EnrollmentWorker(
            self.ctx.config, pipeline, db, video, name, target_id
        )
        self.worker.progress_changed.connect(self._on_progress)
        self.worker.preview_ready.connect(self.preview.show_frame)
        self.worker.aligned_ready.connect(self.aligned_tile.set_image)
        self.worker.log_message.connect(self._append_log)
        self.worker.finished_result.connect(self._on_finished)
        self.worker.start()

    def _cancel(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self._append_log("중단 요청...")

    # ------------------------------------------------------------
    def _set_running(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.browse_button.setEnabled(not running)
        self.name_edit.setEnabled(not running)
        self.target_spin.setEnabled(not running)
        self.video_edit.setEnabled(not running)

    def _reset_stats(self) -> None:
        for label in self.stat_labels.values():
            label.setText("0")
        self.progress_bar.setValue(0)
        self.aligned_tile.set_image(None)

    def _on_progress(self, progress: EnrollmentProgress) -> None:
        self.stat_labels["frames"].setText(
            f"{progress.current_frame} / {progress.total_frames}"
        )
        self.stat_labels["faces"].setText(str(progress.faces_detected))
        self.stat_labels["valid"].setText(str(progress.valid_faces))
        self.stat_labels["selected"].setText(str(progress.selected_embeddings))
        self.stat_labels["left"].setText(str(progress.left_count))
        self.stat_labels["frontal"].setText(str(progress.frontal_count))
        self.stat_labels["right"].setText(str(progress.right_count))
        self.progress_bar.setValue(progress.percent)

    def _append_log(self, message: str) -> None:
        self.log_view.appendPlainText(message)

    # ------------------------------------------------------------
    def _on_finished(self, result: EnrollmentResult) -> None:
        self.worker = None
        if self.ctx.closed:
            # 앱 종료 중에 뒤늦게 도착한 시그널 — DB 가 이미 닫혀 있다
            return
        self._set_running(False)

        if not result.success:
            self.summary_label.setText(f"등록 실패\n\n{result.message}")
            QMessageBox.critical(self, "등록 실패", result.message)
            return

        self.progress_bar.setValue(100)
        # 촬영 품질 진단 — 다시 찍어야 할지 사용자가 바로 판단할 수 있게
        if result.yaw_spread >= 0.30:
            grade = "좋음 — 고개를 충분히 돌렸습니다"
        elif result.yaw_spread >= 0.18:
            grade = "보통 — 조금 더 크게 돌리면 좋습니다"
        else:
            grade = "부족 — 좌/우로 더 크게 돌려 다시 촬영하세요"

        balanced = min(result.left_count, result.frontal_count, result.right_count) >= 3
        pose_line = "3방향 균형: 양호" if balanced else "3방향 균형: 부족 (한 방향이 3개 미만)"

        summary = (
            f"이름: {result.name}\n"
            f"Target ID: {result.target_id}\n"
            f"Person ID: {result.person_id}\n"
            f"Embedding: {result.embedding_count}개\n\n"
            f"LEFT: {result.left_count}\n"
            f"FRONTAL: {result.frontal_count}\n"
            f"RIGHT: {result.right_count}\n\n"
            f"촬영 품질\n"
            f"  고개 회전 폭: {result.yaw_spread:.3f} ({grade})\n"
            f"  {pose_line}\n\n"
            f"Gallery 등록 완료"
        )
        self.summary_label.setText(summary)
        for w in result.warnings[:10]:
            self._append_log(w)

        # ----------------------------------------------------------
        # DB 를 건드리는 작업은 반드시 modal dialog 를 띄우기 *전에* 끝낸다.
        # QMessageBox 는 중첩 이벤트 루프를 돌리기 때문에, 대화상자가 떠 있는 동안
        # 사용자가 메인 창을 닫으면 closeEvent -> ctx.close() 로 DB 가 닫힌다.
        # 그 뒤에 DB 를 다시 만지면 'Cannot operate on a closed database' 로 죽는다.
        # ----------------------------------------------------------
        self.gallery_changed.emit()
        next_target_id = self._suggest_next_target_id()

        QMessageBox.information(self, "등록 완료", summary)

        if self.ctx.closed:
            return
        # 다음 등록을 위해 고정 ID 를 하나 올려둔다
        self.target_spin.setValue(next_target_id)
        self.name_edit.clear()

    def _suggest_next_target_id(self) -> int:
        persons = self.ctx.db.list_persons()
        used = {p.target_id for p in persons}
        candidate = 1
        while candidate in used:
            candidate += 1
        return candidate

    # ------------------------------------------------------------
    def refresh(self) -> None:
        """다른 화면에서 gallery 가 바뀌었을 때 호출."""
        if self.worker is None and not self.ctx.closed:
            self.target_spin.setValue(self._suggest_next_target_id())

    def shutdown(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)
