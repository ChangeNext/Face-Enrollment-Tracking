"""Inference worker (QThread).

역할:
    영상 decode -> YOLO26 Face -> ByteTrack -> Overlay 프레임 생성
    그리고 IdentityManager 를 *단독으로* 갱신한다.

데이터 흐름:
    InferenceWorker
        -> RecognitionRequest Queue
        -> RecognitionWorker (별도 스레드)
        -> RecognitionResult Queue
        -> InferenceWorker
        -> IdentityManager 업데이트          <- 이 파일에서만 일어난다

Recognition 은 비동기이므로 이 루프를 절대 block 하지 않는다.
"""
from __future__ import annotations

import queue
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QThread, Signal

from app.common.types import (
    CSV_HEADER,
    EventType,
    FaceDetection,
    LatencyStats,
    RecognitionRequest,
    RecognitionResponse,
    RecognitionState,
)
from app.common.utils import (
    Config,
    CsvEventWriter,
    EMA,
    crop_bbox,
    expand_bbox,
    get_logger,
    resolve_path,
)
from app.identity.identity_manager import IdentityConfig, IdentityManager
from app.vision.overlay import draw_hud, draw_track_overlay
from app.vision.pipeline import FacePipeline
from app.vision.quality import laplacian_variance
from app.vision.tracker import FrameRateLimiter, VideoSource, VideoSourceError

logger = get_logger(__name__)


class InferenceWorker(QThread):
    """추적 + identity 관리 워커. Single writer of IdentityManager."""

    frame_ready = Signal(object, int)          # (BGR frame, frame_index)
    tracks_updated = Signal(object)            # list[TrackIdentity]
    events_ready = Signal(object)              # list[InferenceEvent]
    latency_updated = Signal(object)           # LatencyStats
    debug_ready = Signal(object)               # RecognitionResponse
    log_message = Signal(str)
    finished_run = Signal(str)                 # 종료 사유

    def __init__(
        self,
        config: Config,
        pipeline: FacePipeline,
        request_queue: "queue.Queue[RecognitionRequest]",
        result_queue: "queue.Queue[RecognitionResponse]",
        source,
        is_webcam: bool = False,
        session_id: str = "session",
        parent=None,
    ):
        super().__init__(parent)
        self.config = config
        self.pipeline = pipeline
        self.request_queue = request_queue
        self.result_queue = result_queue
        self.source_spec = source
        self.is_webcam = is_webcam
        self.session_id = session_id

        rec = config.section("recognition")
        self.rec_min_face = float(rec.get("min_face_size", 60))
        self.rec_min_blur = float(rec.get("min_blur_var", 25.0))
        self.max_requests_per_frame = int(rec.get("max_requests_per_frame", 3))

        det = config.section("detection")
        self.roi_margin = float(det.get("roi_margin", 0.30))

        self.preview_max_width = int(config.get("ui.preview_max_width", 1280))
        self.realtime_pacing = not is_webcam    # 파일은 원본 FPS 로 재생

        self.identity_manager: Optional[IdentityManager] = None
        self.latency = LatencyStats()
        self._ema = {
            k: EMA(0.15)
            for k in (
                "decode_ms", "yolo_ms", "tracker_ms", "overlay_ms",
                "landmark_ms", "alignment_ms", "encoder_ms",
                "matching_ms", "recognition_total_ms",
            )
        }
        self._fps_ema = EMA(0.10)

        self._stop = False
        self._paused = False
        self._csv: Optional[CsvEventWriter] = None
        self.recognition_worker = None      # RecognitionWorker (frame index 공유용)

    # ------------------------------------------------------------
    def stop(self) -> None:
        self._stop = True
        self._paused = False

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    @property
    def is_paused(self) -> bool:
        return self._paused

    def _log(self, msg: str) -> None:
        logger.info(msg)
        self.log_message.emit(msg)

    # ------------------------------------------------------------
    def run(self) -> None:
        reason = "정상 종료"
        source = None
        try:
            source = VideoSource(self.source_spec, is_webcam=self.is_webcam)
            self._setup(source)
            reason = self._loop(source)
        except VideoSourceError as exc:
            reason = str(exc)
            self._log(f"[오류] {reason}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Inference 실패")
            reason = f"오류: {exc}"
            self._log(f"[오류] {reason}")
        finally:
            if source is not None:
                source.release()
            if self._csv is not None:
                self._csv.close()
        self.finished_run.emit(reason)

    # ------------------------------------------------------------
    def _setup(self, source: VideoSource) -> None:
        id_cfg = IdentityConfig.from_config(self.config, fps=source.fps)
        self.identity_manager = IdentityManager(id_cfg, session_id=self.session_id)

        if self.pipeline.detector is not None:
            self.pipeline.detector.reset_tracker()

        if bool(self.config.get("logging.enable_event_csv", True)):
            try:
                self._csv = CsvEventWriter(
                    self.config.get("logging.event_csv", "data/events.csv"), CSV_HEADER
                )
            except OSError as exc:
                logger.warning("이벤트 CSV 를 열 수 없습니다: %s", exc)

        self._log(
            f"추적 시작: session={self.session_id} | "
            f"expire_after={id_cfg.expire_after_frames} frames | "
            f"revalidation={'ON' if id_cfg.enable_periodic_revalidation else 'OFF'} "
            f"({id_cfg.revalidation_interval_frames} frames)"
        )

    # ------------------------------------------------------------
    def _loop(self, source: VideoSource) -> str:   # noqa: C901
        detector = self.pipeline.detector
        if detector is None:
            return "Face detector 가 준비되지 않았습니다."

        pacer = FrameRateLimiter(source.fps if self.realtime_pacing else 0.0)
        pacer.reset()
        frame_index = -1
        last_ui = 0.0
        loop_t0 = time.perf_counter()

        while not self._stop:
            if self._paused:
                self.msleep(40)
                pacer.reset()
                continue

            t_decode = time.perf_counter()
            if self.is_webcam:
                ok, frame = source.read_latest()
            else:
                ok, frame = source.read()
            if not ok or frame is None:
                return "영상이 끝났습니다."
            decode_ms = (time.perf_counter() - t_decode) * 1000.0

            frame_index += 1
            if self.recognition_worker is not None:
                self.recognition_worker.current_frame_index = frame_index

            # ---- YOLO + ByteTrack ----
            t_yolo = time.perf_counter()
            detections = detector.track(frame, persist=True)
            yolo_ms = (time.perf_counter() - t_yolo) * 1000.0

            # ---- IdentityManager 갱신 (Single Writer) ----
            t_track = time.perf_counter()
            seen_ids: list[int] = []
            det_by_track: dict[int, FaceDetection] = {}
            for det in detections:
                if det.track_id is None:
                    continue
                seen_ids.append(det.track_id)
                det_by_track[det.track_id] = det
                self.identity_manager.observe(det.track_id, frame_index, det.bbox)

            # 비동기 결과 먼저 반영 (최신 상태로 overlay 를 그리기 위해)
            self._drain_results(frame_index)

            # 새 track / 재시도 대상에 대해 Recognition 요청
            self._dispatch_requests(frame, frame_index, det_by_track)

            self.identity_manager.update_frame(frame_index, seen_ids)
            tracker_ms = (time.perf_counter() - t_track) * 1000.0

            # ---- Overlay ----
            t_overlay = time.perf_counter()
            display = frame if self.preview_max_width <= 0 else self._maybe_resize(frame)
            scale = display.shape[1] / float(frame.shape[1])
            for track_id, det in det_by_track.items():
                identity = self.identity_manager.get(track_id)
                if identity is None:
                    continue
                bbox = det.bbox * scale if scale != 1.0 else det.bbox
                draw_track_overlay(display, identity, bbox)
            overlay_ms = (time.perf_counter() - t_overlay) * 1000.0

            # ---- latency / fps ----
            elapsed = time.perf_counter() - loop_t0
            loop_t0 = time.perf_counter()
            if elapsed > 0:
                self.latency.processing_fps = self._fps_ema.update(1.0 / elapsed)

            t_hud = time.perf_counter()
            draw_hud(display, self._hud_lines(frame_index, source))
            overlay_ms += (time.perf_counter() - t_hud) * 1000.0
            self._update_latency(decode_ms, yolo_ms, tracker_ms, overlay_ms)

            # ---- 이벤트 방출 ----
            events = self.identity_manager.drain_events()
            if events:
                if self._csv is not None:
                    for ev in events:
                        self._csv.write(ev.to_row())
                    self._csv.flush()
                self.events_ready.emit(events)

            # ---- UI 갱신 (과도한 신호 방출 방지: 최대 ~33fps) ----
            now = time.perf_counter()
            if now - last_ui >= 0.030:
                self.frame_ready.emit(display, frame_index)
                self.tracks_updated.emit(self._snapshot_tracks())
                self.latency_updated.emit(self.latency)
                last_ui = now
                self.latency.render_fps = self.latency.processing_fps

            if self.realtime_pacing:
                pacer.wait()

        return "사용자가 중지했습니다."

    # ------------------------------------------------------------
    def _maybe_resize(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[1] <= self.preview_max_width:
            return frame.copy()
        import cv2

        scale = self.preview_max_width / float(frame.shape[1])
        return cv2.resize(
            frame,
            (self.preview_max_width, max(1, int(round(frame.shape[0] * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    # ------------------------------------------------------------
    def _dispatch_requests(
        self, frame: np.ndarray, frame_index: int, det_by_track: dict
    ) -> None:
        """Recognition 이 필요한 track 에 대해서만 요청을 큐에 넣는다.

        - track 별 pending flag 로 같은 track 의 요청이 쌓이지 않게 한다
        - 한 프레임에서 넣을 수 있는 요청 수를 제한한다
        - 품질이 낮은 얼굴은 요청 자체를 하지 않는다 (encoder 낭비 방지)
        """
        sent = 0
        im = self.identity_manager
        h, w = frame.shape[:2]

        # 새 track 을 우선 처리 (PoC 의 핵심 조건: NEW TRACK 에서 Recognition)
        ordered = sorted(
            det_by_track.items(),
            key=lambda kv: (
                0 if (im.get(kv[0]) and im.get(kv[0]).state == RecognitionState.UNKNOWN
                      and im.get(kv[0]).attempts == 0) else 1,
                -float(kv[1].area),
            ),
        )

        for track_id, det in ordered:
            if sent >= self.max_requests_per_frame:
                break
            identity = im.get(track_id)
            if identity is None:
                continue
            if not im.should_request_recognition(identity, frame_index):
                continue

            face_w = det.width
            face_h = det.height
            if min(face_w, face_h) < self.rec_min_face:
                continue

            roi_box = expand_bbox(det.bbox, self.roi_margin, w, h)
            crop, (ox, oy) = crop_bbox(frame, roi_box)
            if crop.size == 0:
                continue

            # 흐린 얼굴은 인식 정확도가 낮으므로 요청하지 않는다
            import cv2

            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if laplacian_variance(gray) < self.rec_min_blur:
                continue

            bbox_in_crop = np.array(
                [det.bbox[0] - ox, det.bbox[1] - oy, det.bbox[2] - ox, det.bbox[3] - oy],
                dtype=np.float32,
            )
            lm_in_crop = None
            if det.landmarks is not None:
                lm_in_crop = det.landmarks.copy()
                lm_in_crop[:, 0] -= ox
                lm_in_crop[:, 1] -= oy

            request_id = im.mark_requested(identity, frame_index)
            req = RecognitionRequest(
                track_uid=identity.track_uid,
                track_id=track_id,
                frame_index=frame_index,
                request_id=request_id,
                face_crop=crop,
                crop_origin=(ox, oy),
                bbox_in_crop=bbox_in_crop,
                detector_landmarks=lm_in_crop,
                detection_confidence=det.confidence,
                enqueued_at=time.perf_counter(),
            )
            try:
                self.request_queue.put_nowait(req)
                sent += 1
            except queue.Full:
                # 큐가 가득 차면 요청을 포기하고 pending 을 되돌린다
                identity.recognition_pending = False
                logger.debug("Recognition 요청 큐가 가득 찼습니다 (track %d)", track_id)
                break

    # ------------------------------------------------------------
    def _drain_results(self, frame_index: int) -> None:
        """RecognitionWorker 결과를 모두 반영한다. IdentityManager 는 여기서만 수정."""
        im = self.identity_manager
        while True:
            try:
                resp: RecognitionResponse = self.result_queue.get_nowait()
            except queue.Empty:
                break

            if resp.latency:
                for k, v in resp.latency.items():
                    if k in self._ema:
                        setattr(self.latency, k, self._ema[k].update(float(v)))

            if not resp.ok:
                im.clear_pending(resp.track_uid)
                if resp.reason:
                    logger.debug("track_uid=%s recognition 실패: %s",
                                 resp.track_uid, resp.reason)
                if resp.debug_raw_crop is not None:
                    self.debug_ready.emit(resp)
                continue

            im.apply_recognition(resp.track_uid, frame_index, resp.match, ok=True)
            if resp.debug_aligned is not None or resp.debug_raw_crop is not None:
                self.debug_ready.emit(resp)

    # ------------------------------------------------------------
    def _update_latency(
        self, decode_ms: float, yolo_ms: float, tracker_ms: float, overlay_ms: float = 0.0
    ) -> None:
        self.latency.decode_ms = self._ema["decode_ms"].update(decode_ms)
        self.latency.yolo_ms = self._ema["yolo_ms"].update(yolo_ms)
        self.latency.tracker_ms = self._ema["tracker_ms"].update(tracker_ms)
        self.latency.overlay_ms = self._ema["overlay_ms"].update(overlay_ms)

    def _hud_lines(self, frame_index: int, source: VideoSource) -> list[str]:
        im = self.identity_manager
        summary = im.summary() if im else {}
        total = f"/{source.total_frames}" if source.total_frames else ""
        return [
            f"frame {frame_index}{total}   {self.latency.processing_fps:5.1f} fps",
            f"yolo {self.latency.yolo_ms:5.1f}ms   enc {self.latency.encoder_ms:5.1f}ms"
            f"   rec {self.latency.recognition_total_ms:5.1f}ms",
            f"tracks {summary.get('active', 0)}   confirmed {summary.get('confirmed', 0)}",
        ]

    def _snapshot_tracks(self) -> list:
        """UI 로 넘길 track 상태 스냅샷 (얕은 복사)."""
        im = self.identity_manager
        if im is None:
            return []
        return sorted(
            im.all_identities(),
            key=lambda i: (i.state == RecognitionState.EXPIRED, i.track_id),
        )
