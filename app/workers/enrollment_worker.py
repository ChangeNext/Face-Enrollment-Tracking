"""Enrollment worker (QThread).

Enrollment 은 *training 이 아니다*. 어떤 weight 도 수정하지 않는다.

    영상 -> Face Detection -> Quality gate -> Landmark -> Alignment
         -> Face Encoder -> Embedding -> Pose 분류 -> Candidate 선택 -> Gallery DB

UI 스레드에서는 YOLO/ONNX 를 절대 실행하지 않는다.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from app.common.types import (
    EnrollmentCandidate,
    EnrollmentProgress,
    EnrollmentResult,
    Pose,
)
from app.common.utils import Config, crop_bbox, ensure_dir, get_logger, resolve_path
from app.identity.gallery_db import DuplicateTargetIdError, GalleryDB
from app.vision.face_alignment import (
    classify_pose_range,
    compute_pose_thresholds,
    save_aligned_debug,
)
from app.vision.pipeline import FacePipeline
from app.vision.quality import QualityThresholds, evaluate_face_quality
from app.vision.tracker import VideoSource, VideoSourceError

logger = get_logger(__name__)


class EnrollmentWorker(QThread):
    """영상 1개로부터 한 인물을 등록한다."""

    progress_changed = Signal(object)      # EnrollmentProgress
    preview_ready = Signal(object)         # np.ndarray (BGR)
    aligned_ready = Signal(object)         # np.ndarray (112x112 BGR)
    log_message = Signal(str)
    finished_result = Signal(object)       # EnrollmentResult

    def __init__(
        self,
        config: Config,
        pipeline: FacePipeline,
        db: GalleryDB,
        video_path: str,
        name: str,
        target_id: int,
        parent=None,
    ):
        super().__init__(parent)
        self.config = config
        self.pipeline = pipeline
        self.db = db
        self.video_path = str(video_path)
        self.name = name.strip()
        self.target_id = int(target_id)

        enr = config.section("enrollment")
        self.sample_fps = float(enr.get("sample_fps", 5))
        self.per_pose_min = int(enr.get("embeddings_per_pose_min", 3))
        self.per_pose_max = int(enr.get("embeddings_per_pose_max", 5))
        self.min_frame_gap = int(enr.get("min_frame_gap", 3))
        self.max_cos_sim = float(enr.get("max_cosine_similarity", 0.985))
        self.skip_multi_face = bool(enr.get("skip_multi_face_frames", True))
        self.thresholds = QualityThresholds.from_config(enr)

        pose_cfg = config.section("pose")
        self.adaptive_pose = bool(pose_cfg.get("adaptive", True))
        self.min_yaw_spread = float(pose_cfg.get("min_yaw_spread", 0.18))

        self.preview_dir = ensure_dir(config.get("database.preview_dir", "data/previews"))
        self.debug_aligned = bool(config.get("debug.save_aligned_faces", False))
        self.debug_dir = config.get("debug.aligned_dir", "data/debug/aligned")

        self._stop = False
        self._progress = EnrollmentProgress()
        self._warnings: list[str] = []

    # ------------------------------------------------------------
    def stop(self) -> None:
        self._stop = True

    def _log(self, msg: str) -> None:
        logger.info(msg)
        self.log_message.emit(msg)

    def _emit_progress(self, message: str = "") -> None:
        if message:
            self._progress.message = message
        self.progress_changed.emit(self._progress)

    # ------------------------------------------------------------
    def run(self) -> None:   # noqa: C901 - 파이프라인 절차상 길다
        try:
            result = self._run_enrollment()
        except DuplicateTargetIdError as exc:
            result = EnrollmentResult(success=False, message=str(exc))
        except VideoSourceError as exc:
            result = EnrollmentResult(success=False, message=str(exc))
        except Exception as exc:  # noqa: BLE001 - UI 에 원인을 그대로 보여준다
            logger.exception("Enrollment 실패")
            result = EnrollmentResult(success=False, message=f"등록 중 오류: {exc}")
        self.finished_result.emit(result)

    # ------------------------------------------------------------
    def _validate(self) -> Optional[str]:
        if not self.name:
            return "이름을 입력하세요."
        if self.target_id <= 0:
            return "고정 ID 는 1 이상의 정수여야 합니다."
        if self.db.target_id_exists(self.target_id):
            existing = self.db.get_person_by_target_id(self.target_id)
            return (
                f"고정 ID {self.target_id} 는 이미 '{existing.name}'"
                f"({existing.person_id}) 에게 사용 중입니다. 다른 ID 를 입력하세요."
            )
        if not self.video_path:
            return "영상 파일을 선택하세요."
        if not Path(self.video_path).exists():
            return f"영상 파일이 존재하지 않습니다: {self.video_path}"
        return None

    # ------------------------------------------------------------
    def _run_enrollment(self) -> EnrollmentResult:
        error = self._validate()
        if error:
            return EnrollmentResult(success=False, message=error)

        if self.db.name_exists(self.name):
            warn = f"경고: '{self.name}' 이름이 이미 등록되어 있습니다 (등록은 계속 진행)."
            self._warnings.append(warn)
            self._log(warn)

        detector = self.pipeline.detector
        if detector is None:
            return EnrollmentResult(success=False, message="Face detector 가 준비되지 않았습니다.")

        source = VideoSource(self.video_path)
        try:
            interval = max(1, int(round(source.fps / max(1e-3, self.sample_fps))))
            total = source.total_frames
            self._progress = EnrollmentProgress(total_frames=total)
            self._log(
                f"영상: {Path(self.video_path).name} | {source.width}x{source.height} "
                f"| {source.fps:.1f} fps | {total} frames"
            )
            self._log(
                f"샘플링: {interval} 프레임마다 처리 (목표 {self.sample_fps:.0f} fps, "
                f"예상 후보 {max(1, total // interval)} 장)"
            )

            # pose 분류는 스캔이 끝난 뒤 '전체 yaw_proxy 분포' 를 보고 한다.
            # 사람마다 정면 기준값이 달라서 고정 임계값만으로는 한쪽 pose 가 0개가 된다.
            collected: list[EnrollmentCandidate] = []
            pose_counts: dict[Pose, int] = {}
            frame_index = -1
            last_preview = 0.0

            while not self._stop:
                ok, frame = source.read()
                if not ok:
                    break
                frame_index += 1
                self._progress.current_frame = frame_index

                if frame_index % interval != 0:
                    continue

                detections = detector.detect(frame)
                self._progress.faces_detected += len(detections)

                if not detections:
                    self._maybe_preview(frame, None, last_preview)
                    self._emit_progress()
                    continue

                if len(detections) > 1:
                    if self.skip_multi_face:
                        # Enrollment contamination 방지: 다른 사람이 섞이면 그냥 버린다
                        self._warn_once(
                            f"프레임 {frame_index}: 얼굴 {len(detections)}개 검출 -> 건너뜀 "
                            f"(다른 사람 얼굴이 Gallery 에 들어가는 것을 막기 위함)"
                        )
                        self._emit_progress()
                        continue
                    detection = detector.largest_face(detections)
                else:
                    detection = detections[0]

                # ---- Quality gate ----
                crop, _ = crop_bbox(frame, detection.bbox)
                quality = evaluate_face_quality(
                    crop, detection.confidence, self.thresholds, detection.bbox
                )
                if not quality.ok:
                    self._emit_progress()
                    continue

                # ---- Landmark -> Alignment -> Encoder ----
                res = self.pipeline.embed(frame, detection.bbox, detection.landmarks)
                if not res.ok:
                    self._warn_once(f"프레임 {frame_index}: {res.reason}")
                    self._emit_progress()
                    continue

                self._progress.valid_faces += 1
                cand = EnrollmentCandidate(
                    frame_index=frame_index,
                    embedding=res.embedding,
                    pose=res.pose,       # 임시값. 스캔이 끝난 뒤 전체 분포로 다시 정한다.
                    yaw_proxy=res.yaw_proxy,
                    quality_score=quality.score,
                    detection_confidence=detection.confidence,
                    aligned_face=res.aligned,
                )
                collected.append(cand)
                # 진행 표시는 임시 분류 기준으로 보여준다 (최종값은 등록 완료 시 갱신)
                pose_counts[res.pose] = pose_counts.get(res.pose, 0) + 1
                self._progress.left_count = pose_counts.get(Pose.LEFT, 0)
                self._progress.frontal_count = pose_counts.get(Pose.FRONTAL, 0)
                self._progress.right_count = pose_counts.get(Pose.RIGHT, 0)

                now = time.perf_counter()
                if now - last_preview > 0.08:
                    self._maybe_preview(frame, detection.bbox, last_preview, force=True)
                    self.aligned_ready.emit(res.aligned)
                    last_preview = now

                self._emit_progress()

            if self._stop:
                return EnrollmentResult(success=False, message="사용자가 등록을 중단했습니다.")
        finally:
            source.release()

        # ---- Pose 재분류 (전체 분포 기준) ----
        thresholds = compute_pose_thresholds(
            [c.yaw_proxy for c in collected],
            fixed_threshold=self.pipeline.yaw_threshold,
            min_spread=self.min_yaw_spread,
            adaptive=self.adaptive_pose,
        )
        for c in collected:
            c.pose = classify_pose_range(c.yaw_proxy, thresholds.low, thresholds.high)

        candidates: dict[Pose, list[EnrollmentCandidate]] = {
            Pose.LEFT: [], Pose.FRONTAL: [], Pose.RIGHT: []
        }
        for c in collected:
            candidates[c.pose].append(c)

        if thresholds.adaptive:
            self._log(
                f"Pose 경계: 적응형 [{thresholds.low:+.3f}, {thresholds.high:+.3f}] "
                f"(정면 기준 {thresholds.center:+.3f}, 회전 폭 {thresholds.spread:.3f})"
            )
        else:
            self._log(
                f"Pose 경계: 고정 [{thresholds.low:+.3f}, {thresholds.high:+.3f}] "
                f"— {thresholds.reason}"
            )
            if "회전 폭 부족" in thresholds.reason:
                warn = (
                    f"경고: 고개 회전이 부족합니다 (회전 폭 {thresholds.spread:.3f}, "
                    f"권장 {self.min_yaw_spread:.2f} 이상).\n"
                    f"      왼쪽 → 정면 → 오른쪽으로 더 크게, 더 천천히 돌린 영상을 쓰면 "
                    f"인식률이 올라갑니다."
                )
                self._warnings.append(warn)
                self._log(warn)

        # ---- Candidate 선택 ----
        selected: list[EnrollmentCandidate] = []
        per_pose_counts: dict[Pose, int] = {}
        for pose in (Pose.LEFT, Pose.FRONTAL, Pose.RIGHT):
            picked = self._select_candidates(candidates[pose])
            per_pose_counts[pose] = len(picked)
            selected.extend(picked)
            if len(picked) < self.per_pose_min:
                warn = (
                    f"경고: {pose.value} 방향 embedding 이 {len(picked)}개뿐입니다 "
                    f"(목표 {self.per_pose_min}개). "
                    f"영상에서 해당 방향을 더 오래 촬영하면 인식률이 올라갑니다."
                )
                self._warnings.append(warn)
                self._log(warn)

        if not selected:
            return EnrollmentResult(
                success=False,
                message=(
                    "유효한 얼굴 embedding 을 하나도 추출하지 못했습니다.\n"
                    f"검출된 얼굴: {self._progress.faces_detected}개, "
                    f"품질 통과: {self._progress.valid_faces}개\n"
                    "영상이 너무 어둡거나 흐리거나, 얼굴이 너무 작지 않은지 확인하세요. "
                    "(config.yaml 의 enrollment.min_face_size / min_blur_var 조정 가능)"
                ),
                warnings=self._warnings,
            )

        self._progress.selected_embeddings = len(selected)
        self._progress.left_count = per_pose_counts[Pose.LEFT]
        self._progress.frontal_count = per_pose_counts[Pose.FRONTAL]
        self._progress.right_count = per_pose_counts[Pose.RIGHT]
        self._emit_progress("Gallery DB 저장 중...")

        # ---- preview 저장 ----
        person_id = self.db.next_person_id()
        person_dir = ensure_dir(Path(self.preview_dir) / person_id)
        for i, cand in enumerate(selected):
            if cand.aligned_face is None:
                continue
            path = person_dir / f"{cand.pose.value.lower()}_{i:02d}.jpg"
            try:
                cv2.imwrite(str(path), cand.aligned_face)
                cand.preview_path = str(path)
            except cv2.error as exc:
                logger.warning("preview 저장 실패: %s", exc)
            if self.debug_aligned:
                save_aligned_debug(
                    cand.aligned_face, self.debug_dir,
                    f"{person_id}_{cand.pose.value}_{cand.frame_index}",
                )

        # ---- DB 저장 ----
        record = self.db.add_person_with_embeddings(
            person_id=person_id,
            target_id=self.target_id,
            name=self.name,
            candidates=selected,
            source_video=self.video_path,
        )

        self._log(
            f"Gallery 등록 완료: {record.name} / target_id={record.target_id} / "
            f"{record.person_id} / embedding {len(selected)}개"
        )
        return EnrollmentResult(
            success=True,
            message="Gallery 등록 완료",
            person_id=record.person_id,
            target_id=record.target_id,
            name=record.name,
            embedding_count=len(selected),
            left_count=per_pose_counts[Pose.LEFT],
            frontal_count=per_pose_counts[Pose.FRONTAL],
            right_count=per_pose_counts[Pose.RIGHT],
            warnings=self._warnings,
            yaw_spread=thresholds.spread,
            yaw_center=thresholds.center,
            adaptive_pose=thresholds.adaptive,
            pose_note=thresholds.reason,
        )

    # ------------------------------------------------------------
    def _select_candidates(
        self, pool: list[EnrollmentCandidate]
    ) -> list[EnrollmentCandidate]:
        """한 pose 안에서 최대 per_pose_max 개를 고른다.

        기준:
          1) 품질 점수가 높은 것 우선
          2) 이미 고른 것과 프레임 간격이 min_frame_gap 이상 (시간 다양성)
          3) 이미 고른 것과 cosine similarity 가 max_cos_sim 미만 (embedding 다양성)

        조건을 만족하는 것이 부족하면 다양성 조건을 완화해서 채운다.
        """
        if not pool:
            return []

        ranked = sorted(pool, key=lambda c: c.quality_score, reverse=True)
        picked: list[EnrollmentCandidate] = []

        def try_fill(frame_gap: int, cos_limit: float) -> None:
            for cand in ranked:
                if len(picked) >= self.per_pose_max:
                    return
                if cand in picked:
                    continue
                if any(abs(cand.frame_index - p.frame_index) < frame_gap for p in picked):
                    continue
                if any(
                    float(np.dot(cand.embedding, p.embedding)) > cos_limit for p in picked
                ):
                    continue
                picked.append(cand)

        try_fill(self.min_frame_gap, self.max_cos_sim)
        if len(picked) < self.per_pose_min:
            # 다양성 조건을 단계적으로 완화
            try_fill(1, 0.995)
        if len(picked) < self.per_pose_min:
            try_fill(0, 1.1)

        picked.sort(key=lambda c: c.frame_index)
        return picked

    # ------------------------------------------------------------
    def _maybe_preview(
        self,
        frame: np.ndarray,
        bbox: Optional[np.ndarray],
        last: float,
        force: bool = False,
    ) -> None:
        if not force and time.perf_counter() - last < 0.08:
            return
        preview = frame.copy()
        if bbox is not None:
            x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
            cv2.rectangle(preview, (x1, y1), (x2, y2), (90, 200, 90), 2)
        self.preview_ready.emit(preview)

    def _warn_once(self, msg: str) -> None:
        if len(self._warnings) < 40:
            self._warnings.append(msg)
        logger.debug(msg)
