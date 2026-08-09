"""실시간 인식 화면.

이 화면이 PoC 의 핵심 Acceptance Test 를 눈으로 확인하는 곳이다.
    등록된 사람이 화면을 나갔다 다시 들어와 track_id 가 7 -> 21 로 바뀌어도
    Fixed ID(target_id)는 1 로 유지되는가?
"""
from __future__ import annotations

import queue
import time
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.common.types import (
    EventType,
    LatencyStats,
    RecognitionResponse,
    RecognitionState,
)
from app.common.utils import get_logger
from app.ui.widgets import ImageTile, SectionTitle, VideoView
from app.vision.face_alignment import draw_landmarks
from app.workers.inference_worker import InferenceWorker
from app.workers.recognition_worker import RecognitionWorker

logger = get_logger(__name__)

VIDEO_FILTER = "영상 파일 (*.mp4 *.avi *.mov *.mkv *.wmv *.m4v);;모든 파일 (*.*)"

STATE_COLORS = {
    RecognitionState.CONFIRMED: QColor(90, 170, 90),
    RecognitionState.CANDIDATE: QColor(200, 170, 60),
    RecognitionState.SUSPECT: QColor(200, 170, 60),
    RecognitionState.UNKNOWN: QColor(140, 140, 140),
    RecognitionState.EXPIRED: QColor(100, 100, 100),
    RecognitionState.CONFLICT: QColor(200, 80, 80),
}

EVENT_COLORS = {
    EventType.IDENTITY_CONFIRMED: "#6fbf6f",
    EventType.REIDENTIFIED: "#7fc8ff",
    EventType.IDENTITY_CONFLICT: "#e07070",
    EventType.TRACK_EXPIRED: "#9a9da2",
    EventType.NEW_TRACK: "#d8d9dc",
    EventType.IDENTITY_CANDIDATE: "#d6b04a",
    EventType.UNKNOWN: "#9a9da2",
}


class InferencePage(QWidget):
    """영상/웹캠 추적 + 비동기 얼굴 인식."""

    gallery_reload_requested = Signal()

    def __init__(self, app_context, parent=None):
        super().__init__(parent)
        self.ctx = app_context
        self.inference_worker: Optional[InferenceWorker] = None
        self.recognition_worker: Optional[RecognitionWorker] = None
        self.request_queue: Optional[queue.Queue] = None
        self.result_queue: Optional[queue.Queue] = None
        self._row_by_uid: dict[str, int] = {}
        self._build_ui()

    # ------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        root.addWidget(SectionTitle("실시간 인식"))

        # ---------------- 상단 컨트롤 ----------------
        controls = QHBoxLayout()
        controls.setSpacing(8)

        self.source_combo = QComboBox()
        self.source_combo.addItems(["영상 파일", "웹캠"])
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        controls.addWidget(QLabel("입력"))
        controls.addWidget(self.source_combo)

        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("추적할 영상 파일을 선택하세요")
        controls.addWidget(self.path_edit, 1)

        self.browse_button = QPushButton("영상 선택")
        self.browse_button.clicked.connect(self._browse)
        controls.addWidget(self.browse_button)

        self.camera_combo = QComboBox()
        self.camera_combo.addItems([f"카메라 {i}" for i in range(4)])
        self.camera_combo.setVisible(False)
        controls.addWidget(self.camera_combo)

        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("Primary")
        self.start_button.clicked.connect(self._start)
        self.pause_button = QPushButton("Pause")
        self.pause_button.setEnabled(False)
        self.pause_button.clicked.connect(self._toggle_pause)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self._stop)
        controls.addWidget(self.start_button)
        controls.addWidget(self.pause_button)
        controls.addWidget(self.stop_button)

        self.debug_check = QCheckBox("Debug View")
        self.debug_check.setChecked(bool(self.ctx.config.get("debug.show_debug_panel", True)))
        self.debug_check.toggled.connect(self._toggle_debug)
        controls.addWidget(self.debug_check)

        root.addLayout(controls)

        # ---------------- 본문 ----------------
        splitter = QSplitter(Qt.Horizontal)

        # 왼쪽: 영상
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)
        self.video_view = VideoView("[Start] 를 누르면 추적이 시작됩니다")
        left_layout.addWidget(self.video_view, 1)

        self.latency_label = QLabel("—")
        self.latency_label.setObjectName("Caption")
        left_layout.addWidget(self.latency_label)
        splitter.addWidget(left)

        # 오른쪽: track 표 + 이벤트 로그 + debug
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(10)

        right_layout.addWidget(SectionTitle("Track 상태"))
        self.track_table = QTableWidget(0, 6)
        self.track_table.setHorizontalHeaderLabels(
            ["Track ID", "Target ID", "Name", "State", "Similarity", "Last Seen"]
        )
        self.track_table.verticalHeader().setVisible(False)
        self.track_table.setAlternatingRowColors(True)
        self.track_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.track_table.setSelectionBehavior(QTableWidget.SelectRows)
        header = self.track_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        self.track_table.setMinimumHeight(160)
        right_layout.addWidget(self.track_table, 2)

        # Debug View
        self.debug_box = QGroupBox("Debug View")
        debug_layout = QVBoxLayout(self.debug_box)
        tiles = QHBoxLayout()
        self.raw_tile = ImageTile("Raw Face Crop", 110)
        self.landmark_tile = ImageTile("5-point Landmark", 110)
        self.aligned_tile = ImageTile("Aligned 112x112", 110)
        tiles.addWidget(self.raw_tile)
        tiles.addWidget(self.landmark_tile)
        tiles.addWidget(self.aligned_tile)
        tiles.addStretch(1)
        debug_layout.addLayout(tiles)

        self.debug_scores = QPlainTextEdit()
        self.debug_scores.setObjectName("EventLog")
        self.debug_scores.setReadOnly(True)
        self.debug_scores.setMaximumBlockCount(80)
        self.debug_scores.setFixedHeight(120)
        debug_layout.addWidget(self.debug_scores)
        right_layout.addWidget(self.debug_box)

        right_layout.addWidget(SectionTitle("이벤트 로그"))
        self.event_log = QPlainTextEdit()
        self.event_log.setObjectName("EventLog")
        self.event_log.setReadOnly(True)
        self.event_log.setMaximumBlockCount(1000)
        right_layout.addWidget(self.event_log, 1)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([900, 520])
        root.addWidget(splitter, 1)

        self.debug_box.setVisible(self.debug_check.isChecked())

    # ------------------------------------------------------------
    def _on_source_changed(self, index: int) -> None:
        is_webcam = index == 1
        self.path_edit.setVisible(not is_webcam)
        self.browse_button.setVisible(not is_webcam)
        self.camera_combo.setVisible(is_webcam)

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "추적할 영상 선택", "", VIDEO_FILTER)
        if path:
            self.path_edit.setText(path)

    def _toggle_debug(self, checked: bool) -> None:
        self.debug_box.setVisible(checked)

    # ------------------------------------------------------------
    def _start(self) -> None:
        if self.inference_worker is not None:
            return

        is_webcam = self.source_combo.currentIndex() == 1
        if is_webcam:
            source = self.camera_combo.currentIndex()
            session_id = f"cam{source}"
        else:
            path = self.path_edit.text().strip()
            if not path or not Path(path).exists():
                QMessageBox.warning(self, "입력 확인", "유효한 영상 파일을 선택하세요.")
                return
            source = path
            session_id = Path(path).stem[:24] or "video"

        try:
            pipeline = self.ctx.get_pipeline()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "모델 로딩 실패", str(exc))
            return

        # Gallery 를 메모리에 preload (시작 시 1회)
        self.ctx.reload_matcher()
        if self.ctx.matcher.is_empty:
            reply = QMessageBox.question(
                self,
                "Gallery 비어 있음",
                "등록된 인물이 없습니다. 모든 얼굴이 Unknown 으로 표시됩니다.\n"
                "그래도 추적을 시작할까요?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return
            # 대화상자는 중첩 이벤트 루프를 돌린다. 그 사이 창이 닫혔을 수 있다.
            if self.ctx.closed:
                return

        cfg = self.ctx.config
        qsize = int(cfg.get("recognition.queue_size", 16))
        self.request_queue = queue.Queue(maxsize=qsize)
        self.result_queue = queue.Queue(maxsize=qsize * 4)

        self.recognition_worker = RecognitionWorker(
            cfg, pipeline, self.ctx.matcher, self.request_queue, self.result_queue
        )
        self.inference_worker = InferenceWorker(
            cfg,
            pipeline,
            self.request_queue,
            self.result_queue,
            source,
            is_webcam=is_webcam,
            session_id=f"{session_id}_{int(time.time()) % 100000}",
        )
        self.inference_worker.recognition_worker = self.recognition_worker

        self.inference_worker.frame_ready.connect(self._on_frame)
        self.inference_worker.tracks_updated.connect(self._on_tracks)
        self.inference_worker.events_ready.connect(self._on_events)
        self.inference_worker.latency_updated.connect(self._on_latency)
        self.inference_worker.debug_ready.connect(self._on_debug)
        self.inference_worker.log_message.connect(self._append_event_text)
        self.inference_worker.finished_run.connect(self._on_finished)

        self._row_by_uid.clear()
        self.track_table.setRowCount(0)
        self.event_log.clear()
        self.debug_scores.clear()

        self.recognition_worker.start()
        self.inference_worker.start()

        self.start_button.setEnabled(False)
        self.pause_button.setEnabled(True)
        self.pause_button.setText("Pause")
        self.stop_button.setEnabled(True)
        self.source_combo.setEnabled(False)
        self.browse_button.setEnabled(False)

    def _toggle_pause(self) -> None:
        if self.inference_worker is None:
            return
        if self.inference_worker.is_paused:
            self.inference_worker.resume()
            self.pause_button.setText("Pause")
        else:
            self.inference_worker.pause()
            self.pause_button.setText("Resume")

    def _stop(self) -> None:
        if self.inference_worker is not None:
            self.inference_worker.stop()

    # ------------------------------------------------------------
    def _on_finished(self, reason: str) -> None:
        self._append_event_text(f"[종료] {reason}")
        if self.recognition_worker is not None:
            self.recognition_worker.stop()
            self.recognition_worker.wait(3000)
        if self.inference_worker is not None:
            self.inference_worker.wait(3000)
        self.recognition_worker = None
        self.inference_worker = None

        self.start_button.setEnabled(True)
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)
        self.source_combo.setEnabled(True)
        self.browse_button.setEnabled(True)

    # ------------------------------------------------------------
    def _on_frame(self, frame, frame_index: int) -> None:
        self.video_view.show_frame(frame)

    def _on_tracks(self, identities: list) -> None:
        for identity in identities:
            row = self._row_by_uid.get(identity.track_uid)
            if row is None:
                row = self.track_table.rowCount()
                self.track_table.insertRow(row)
                self._row_by_uid[identity.track_uid] = row
                for col in range(6):
                    self.track_table.setItem(row, col, QTableWidgetItem(""))

            color = STATE_COLORS.get(identity.state, QColor(150, 150, 150))
            values = [
                str(identity.track_id),
                "—" if identity.target_id is None else str(identity.target_id),
                identity.name or ("Unknown" if identity.state != RecognitionState.CANDIDATE
                                  else "확인 중"),
                identity.state.value,
                f"{identity.similarity:.3f}" if identity.similarity else "—",
                str(identity.last_seen_frame),
            ]
            for col, text in enumerate(values):
                item = self.track_table.item(row, col)
                if item.text() != text:
                    item.setText(text)
                item.setForeground(color)
            # Target ID 를 강조
            tid_item = self.track_table.item(row, 1)
            font = tid_item.font()
            font.setBold(identity.target_id is not None)
            font.setPointSize(11 if identity.target_id is not None else 9)
            tid_item.setFont(font)

    def _on_events(self, events: list) -> None:
        for ev in events:
            color = EVENT_COLORS.get(ev.event, "#d8d9dc")
            text = f"[{ev.frame_index:>6}] {ev.to_text()}"
            self.event_log.appendHtml(
                f'<span style="color:{color}">{_escape(text)}</span>'
            )

    def _append_event_text(self, message: str) -> None:
        self.event_log.appendHtml(f'<span style="color:#9a9da2">{_escape(message)}</span>')

    def _on_latency(self, latency: LatencyStats) -> None:
        self.latency_label.setText(
            f"decode {latency.decode_ms:5.1f} | yolo {latency.yolo_ms:5.1f} | "
            f"tracker {latency.tracker_ms:4.1f} | overlay {latency.overlay_ms:4.1f} "
            f"|| landmark {latency.landmark_ms:4.1f} | align {latency.alignment_ms:4.1f} | "
            f"encoder {latency.encoder_ms:5.1f} | match {latency.matching_ms:4.1f} | "
            f"recognition {latency.recognition_total_ms:5.1f}  (ms) "
            f"|| processing {latency.processing_fps:5.1f} fps"
        )

    def _on_debug(self, resp: RecognitionResponse) -> None:
        if not self.debug_check.isChecked():
            return
        self.raw_tile.set_image(resp.debug_raw_crop)
        if resp.debug_raw_crop is not None and resp.debug_landmarks is not None:
            try:
                self.landmark_tile.set_image(
                    draw_landmarks(resp.debug_raw_crop, resp.debug_landmarks)
                )
            except (ValueError, IndexError):
                self.landmark_tile.set_image(None)
        else:
            self.landmark_tile.set_image(None)
        self.aligned_tile.set_image(resp.debug_aligned)

        lines = [f"Track {resp.track_id}  (frame {resp.frame_index})"]
        if not resp.ok:
            lines.append(f"  실패: {resp.reason}")
        elif resp.match is not None:
            for pid, name, score in resp.match.all_scores[:5]:
                lines.append(f"  {pid} ({name}): {score:.3f}")
            if resp.match.accepted:
                lines.append(
                    f"  Winner: {resp.match.person_id}  ->  Fixed ID: {resp.match.target_id}"
                )
            else:
                lines.append(
                    f"  Winner 없음 (best={resp.match.score:.3f}, "
                    f"margin={resp.match.margin:.3f})"
                )
        self.debug_scores.setPlainText("\n".join(lines))

    # ------------------------------------------------------------
    def shutdown(self) -> None:
        if self.inference_worker is not None:
            self.inference_worker.stop()
            self.inference_worker.wait(3000)
        if self.recognition_worker is not None:
            self.recognition_worker.stop()
            self.recognition_worker.wait(3000)


def _escape(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
