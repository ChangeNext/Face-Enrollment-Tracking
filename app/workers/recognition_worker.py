"""Recognition worker (QThread).

역할:
    RecognitionRequest Queue 에서 요청을 꺼내
        Landmark -> Alignment -> Face Encoder -> Gallery Matching
    을 수행하고 RecognitionResult Queue 로 결과를 돌려준다.

*** 중요 ***
이 워커는 IdentityManager 를 절대 직접 수정하지 않는다.
결과는 오직 result queue 를 통해 InferenceWorker 에게 전달되고,
IdentityManager 의 상태 변경은 InferenceWorker 한 곳에서만 일어난다.
(Single Writer -> race condition 없음)

또한 Recognition 은 Inference 루프를 block 하지 않는다.
"""
from __future__ import annotations

import queue
import time

import numpy as np
from PySide6.QtCore import QThread, Signal

from app.common.types import RecognitionRequest, RecognitionResponse
from app.common.utils import Config, get_logger, timed
from app.identity.gallery_matcher import GalleryMatcher
from app.vision.face_alignment import save_aligned_debug
from app.vision.pipeline import FacePipeline

logger = get_logger(__name__)


class RecognitionWorker(QThread):
    """비동기 얼굴 인식 워커."""

    log_message = Signal(str)

    def __init__(
        self,
        config: Config,
        pipeline: FacePipeline,
        matcher: GalleryMatcher,
        request_queue: "queue.Queue[RecognitionRequest]",
        result_queue: "queue.Queue[RecognitionResponse]",
        parent=None,
    ):
        super().__init__(parent)
        self.config = config
        self.pipeline = pipeline
        self.matcher = matcher
        self.request_queue = request_queue
        self.result_queue = result_queue

        rec = config.section("recognition")
        self.max_lag = int(rec.get("max_request_lag_frames", 45))

        self.debug_save = bool(config.get("debug.save_recognition_faces", False))
        self.debug_dir = config.get("debug.recognition_dir", "data/debug/recognition")
        self.collect_debug = bool(config.get("debug.show_debug_panel", True))

        # InferenceWorker 가 매 프레임 갱신한다. (int 대입은 GIL 하에서 원자적)
        self.current_frame_index = 0

        self._running = False
        self.processed = 0
        self.dropped = 0

    # ------------------------------------------------------------
    def stop(self) -> None:
        self._running = False

    def run(self) -> None:
        self._running = True
        logger.info("RecognitionWorker 시작")
        while self._running:
            try:
                req = self.request_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if req is None:      # sentinel
                break
            try:
                self._handle(req)
            except Exception as exc:  # noqa: BLE001 - 한 요청 실패로 워커가 죽지 않게
                logger.exception("Recognition 처리 중 오류")
                self._respond(req, ok=False, reason=f"내부 오류: {exc}")
        logger.info(
            "RecognitionWorker 종료 (처리=%d, drop=%d)", self.processed, self.dropped
        )

    # ------------------------------------------------------------
    def _handle(self, req: RecognitionRequest) -> None:
        # 1) 오래된 요청은 처리하지 않고 버린다 (latest-first 정책)
        lag = self.current_frame_index - req.frame_index
        if lag > self.max_lag:
            self.dropped += 1
            self._respond(req, ok=False, reason=f"오래된 요청 drop (lag={lag} frames)")
            return

        # 2) Gallery 가 비어 있으면 인식 자체가 무의미
        if self.matcher.is_empty:
            self._respond(req, ok=False, reason="Gallery 가 비어 있습니다")
            return

        latency: dict = {}
        t0 = time.perf_counter()

        # 3) Landmark -> Alignment -> Encoder
        result = self.pipeline.embed(
            req.face_crop, req.bbox_in_crop, req.detector_landmarks
        )
        latency.update(result.latency)

        if not result.ok:
            latency["recognition_total_ms"] = (time.perf_counter() - t0) * 1000.0
            self._respond(req, ok=False, reason=result.reason, latency=latency,
                          landmarks=result.landmarks)
            return

        # 4) Gallery matching (NumPy dot product)
        with timed(latency, "matching_ms"):
            match = self.matcher.match(result.embedding)

        latency["recognition_total_ms"] = (time.perf_counter() - t0) * 1000.0
        self.processed += 1

        if self.debug_save and result.aligned is not None:
            save_aligned_debug(
                result.aligned, self.debug_dir,
                f"{req.track_uid}_f{req.frame_index}",
            )

        response = RecognitionResponse(
            track_uid=req.track_uid,
            track_id=req.track_id,
            frame_index=req.frame_index,
            request_id=req.request_id,
            ok=True,
            match=match,
            latency=latency,
        )
        if self.collect_debug:
            response.debug_raw_crop = req.face_crop
            response.debug_aligned = result.aligned
            response.debug_landmarks = result.landmarks
        self._put(response)

    # ------------------------------------------------------------
    def _respond(
        self,
        req: RecognitionRequest,
        ok: bool,
        reason: str = "",
        latency: dict | None = None,
        landmarks: np.ndarray | None = None,
    ) -> None:
        resp = RecognitionResponse(
            track_uid=req.track_uid,
            track_id=req.track_id,
            frame_index=req.frame_index,
            request_id=req.request_id,
            ok=ok,
            reason=reason,
            latency=latency or {},
        )
        if self.collect_debug and not ok:
            resp.debug_raw_crop = req.face_crop
            resp.debug_landmarks = landmarks
        self._put(resp)

    def _put(self, resp: RecognitionResponse) -> None:
        try:
            self.result_queue.put_nowait(resp)
        except queue.Full:
            # 결과 큐가 막히면 가장 오래된 것을 버리고 최신을 넣는다
            try:
                self.result_queue.get_nowait()
                self.result_queue.put_nowait(resp)
            except (queue.Empty, queue.Full):
                logger.warning("Recognition 결과 큐가 가득 찼습니다. 결과를 버립니다.")
