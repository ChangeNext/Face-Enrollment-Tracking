"""Detection -> Landmark -> Alignment -> Encoder 를 묶은 공용 파이프라인.

Enrollment 와 Recognition 이 동일한 전처리를 쓰도록 한 곳에 모은다.
무거운 모델(YOLO / ONNX)을 여러 번 로딩하지 않기 위한 컨테이너 역할도 한다.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.common.types import Pose
from app.common.utils import Config, get_logger, timed
from app.vision.face_alignment import (
    ALIGNED_SIZE,
    align_face,
    classify_pose,
    compute_yaw_proxy,
    landmarks_are_valid,
)
from app.vision.face_detector import FaceDetector
from app.vision.face_encoder import FaceEncoder, build_encoder
from app.vision.landmark_provider import CompositeLandmarkProvider

logger = get_logger(__name__)


@dataclass
class EmbedResult:
    ok: bool
    reason: str = ""
    embedding: Optional[np.ndarray] = None      # (512,) L2 normalized
    aligned: Optional[np.ndarray] = None        # (112,112,3) BGR
    landmarks: Optional[np.ndarray] = None      # (5,2) 입력 이미지 좌표계
    yaw_proxy: float = 0.0
    pose: Pose = Pose.FRONTAL
    latency: dict = None                        # landmark_ms / alignment_ms / encoder_ms

    def __post_init__(self):
        if self.latency is None:
            self.latency = {}


class FacePipeline:
    """모델들을 한 번만 로딩해서 보관하는 컨테이너 + 공용 처리 함수."""

    def __init__(self, config: Config, load_detector: bool = True):
        self.config = config
        self.detector: Optional[FaceDetector] = None
        if load_detector:
            self.detector = FaceDetector(config)

        has_lm = bool(self.detector.has_landmarks) if self.detector else False
        self.landmark_provider = CompositeLandmarkProvider(has_lm, config)
        self.encoder: FaceEncoder = build_encoder(config)

        pose_cfg = config.section("pose")
        self.yaw_threshold = float(pose_cfg.get("yaw_threshold", 0.15))
        self.min_eye_dist_ratio = float(pose_cfg.get("min_eye_dist_ratio", 0.15))

        logger.info("FacePipeline 준비 완료")
        if self.detector:
            logger.info("  detector: %s", self.detector.describe())
        logger.info("  landmark: %s", self.landmark_provider.name)
        logger.info("  encoder : %s", self.encoder.describe())

    # ------------------------------------------------------------
    def embed(
        self,
        image: np.ndarray,
        bbox: np.ndarray,
        detector_landmarks: Optional[np.ndarray] = None,
    ) -> EmbedResult:
        """image(BGR) 안의 bbox 얼굴 -> 512-D embedding.

        image 는 전체 프레임이어도 되고 ROI crop 이어도 된다.
        bbox / detector_landmarks 는 image 와 동일한 좌표계여야 한다.
        """
        latency: dict = {}

        with timed(latency, "landmark_ms"):
            landmarks = self.landmark_provider.get_landmarks(
                image, bbox, detector_landmarks
            )

        if landmarks is None:
            return EmbedResult(False, "landmark 검출 실패", latency=latency)

        if not landmarks_are_valid(landmarks, bbox, self.min_eye_dist_ratio):
            return EmbedResult(False, "landmark 형상이 비정상", latency=latency,
                               landmarks=landmarks)

        yaw_proxy = compute_yaw_proxy(landmarks)
        pose = classify_pose(yaw_proxy, self.yaw_threshold)

        with timed(latency, "alignment_ms"):
            try:
                aligned = align_face(image, landmarks, ALIGNED_SIZE)
            except (ValueError, np.linalg.LinAlgError) as exc:
                return EmbedResult(False, f"alignment 실패: {exc}", latency=latency,
                                   landmarks=landmarks)

        with timed(latency, "encoder_ms"):
            try:
                embedding = self.encoder.encode(aligned)
            except (ValueError, RuntimeError) as exc:
                return EmbedResult(False, f"encoding 실패: {exc}", latency=latency,
                                   landmarks=landmarks, aligned=aligned)

        return EmbedResult(
            ok=True,
            embedding=embedding,
            aligned=aligned,
            landmarks=landmarks,
            yaw_proxy=float(yaw_proxy),
            pose=pose,
            latency=latency,
        )

    # ------------------------------------------------------------
    def close(self) -> None:
        self.detector = None
        self.encoder = None  # type: ignore[assignment]
