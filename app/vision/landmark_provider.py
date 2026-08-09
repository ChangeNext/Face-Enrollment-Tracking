"""5-point landmark 공급자.

두 가지 구현을 같은 인터페이스로 제공한다.

  1) DetectorLandmarkProvider
     YOLO 결과에 5-point keypoint 가 있으면 그대로 반환.

  2) YuNetLandmarkProvider
     YOLO 가 bbox-only 일 때 사용.
     *YOLO 를 대체하는 detector 가 아니다.*
     이미 YOLO 가 찾아둔 face bbox 에 margin 을 붙여 ROI 를 자르고,
     그 ROI 안에서만 YuNet 을 돌려 5-point landmark 만 얻어온다.

landmark 순서는 반드시 내부 표준으로 통일한다:
    left_eye, right_eye, nose, left_mouth, right_mouth
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np

from app.common.utils import (
    Config,
    clip_bbox,
    expand_bbox,
    get_logger,
    require_model_file,
)

logger = get_logger(__name__)

_YUNET_HINT = (
    "https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet "
    "에서 face_detection_yunet_*.onnx 를 받아 models/ 에 넣으세요."
)


class LandmarkProvider(ABC):
    """공통 인터페이스."""

    @abstractmethod
    def get_landmarks(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        detector_landmarks: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """frame 좌표계 기준 (5,2) landmark 또는 None 을 반환."""

    @property
    def name(self) -> str:
        return type(self).__name__


class DetectorLandmarkProvider(LandmarkProvider):
    """YOLO 가 직접 준 landmark 를 그대로 사용."""

    def get_landmarks(self, frame, bbox, detector_landmarks=None):
        if detector_landmarks is None:
            return None
        lm = np.asarray(detector_landmarks, dtype=np.float32).reshape(-1, 2)
        if lm.shape[0] != 5 or not np.all(np.isfinite(lm)):
            return None
        return lm


class YuNetLandmarkProvider(LandmarkProvider):
    """OpenCV YuNet 을 ROI 에만 돌려 5-point landmark 를 얻는다.

    YuNet 출력 포맷 (cv2.FaceDetectorYN.detect -> (N,15)):
        [0:4]   x, y, w, h
        [4:6]   right eye   (x, y)   <- '이미지 상 오른쪽' 눈
        [6:8]   left eye    (x, y)
        [8:10]  nose tip
        [10:12] right mouth corner
        [12:14] left mouth corner
        [14]    score

    내부 표준 순서(left_eye, right_eye, nose, left_mouth, right_mouth)로
    반드시 재배열한다.
    """

    # YuNet 원본 index -> 내부 표준 index 매핑
    _YUNET_ORDER = [1, 0, 2, 4, 3]   # [left_eye, right_eye, nose, left_mouth, right_mouth]

    def __init__(self, config: Config):
        self.config = config
        model_raw = config.get(
            "models.landmark_fallback", "models/face_detection_yunet_2026may.onnx"
        )
        self.model_path = require_model_file(
            model_raw, "YuNet 5-point landmark fallback", _YUNET_HINT
        )

        det = config.section("detection")
        self.margin = float(det.get("roi_margin", 0.30))
        # ROI 안에서만 돌리므로 conf 를 조금 낮춰도 안전하다
        self.score_threshold = max(0.2, float(det.get("conf", 0.40)) * 0.6)
        self.nms_threshold = 0.30
        self.top_k = 50

        if not hasattr(cv2, "FaceDetectorYN"):
            raise RuntimeError(
                "cv2.FaceDetectorYN 을 사용할 수 없습니다. "
                "opencv-contrib-python>=4.10 을 설치하세요."
            )

        # 입력 크기는 detect 직전에 setInputSize 로 바꾼다
        self._detector = cv2.FaceDetectorYN.create(
            model=str(self.model_path),
            config="",
            input_size=(320, 320),
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
        )
        logger.info("YuNet landmark provider 로딩 완료: %s", self.model_path.name)

    # ------------------------------------------------------------
    def get_landmarks(self, frame, bbox, detector_landmarks=None):
        # detector 가 이미 유효한 landmark 를 줬으면 그대로 사용 (YuNet 생략)
        if detector_landmarks is not None:
            lm = np.asarray(detector_landmarks, dtype=np.float32).reshape(-1, 2)
            if lm.shape[0] == 5 and np.all(np.isfinite(lm)):
                return lm

        h, w = frame.shape[:2]
        roi_box = expand_bbox(bbox, self.margin, w, h)
        x1, y1, x2, y2 = roi_box
        ix1, iy1 = int(np.floor(x1)), int(np.floor(y1))
        ix2, iy2 = int(np.ceil(x2)), int(np.ceil(y2))
        if ix2 - ix1 < 12 or iy2 - iy1 < 12:
            return None

        roi = frame[iy1:iy2, ix1:ix2]
        if roi.size == 0:
            return None

        landmarks_roi = self._detect_in_roi(roi, bbox_in_roi=clip_bbox(
            (bbox[0] - ix1, bbox[1] - iy1, bbox[2] - ix1, bbox[3] - iy1),
            roi.shape[1], roi.shape[0]
        ))
        if landmarks_roi is None:
            return None

        # ROI 좌표 -> 원본 프레임 좌표
        landmarks = landmarks_roi.copy()
        landmarks[:, 0] += ix1
        landmarks[:, 1] += iy1
        return landmarks.astype(np.float32)

    # ------------------------------------------------------------
    def _detect_in_roi(
        self, roi: np.ndarray, bbox_in_roi: np.ndarray
    ) -> Optional[np.ndarray]:
        """ROI 안에서 YuNet 실행 후, YOLO bbox 와 가장 잘 겹치는 얼굴의 landmark 반환."""
        rh, rw = roi.shape[:2]

        # YuNet 은 너무 작은 입력에서 정확도가 떨어지므로 최소 크기로 업스케일
        scale = 1.0
        min_side = 96
        if min(rh, rw) < min_side:
            scale = min_side / float(min(rh, rw))
            roi_in = cv2.resize(
                roi, (max(1, int(round(rw * scale))), max(1, int(round(rh * scale)))),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            roi_in = roi

        try:
            self._detector.setInputSize((roi_in.shape[1], roi_in.shape[0]))
            _, faces = self._detector.detect(roi_in)
        except cv2.error as exc:
            logger.debug("YuNet detect 실패: %s", exc)
            return None

        if faces is None or len(faces) == 0:
            return None

        # YOLO bbox 와 IoU 가 가장 높은 얼굴 선택 (ROI 안에 다른 얼굴이 섞일 수 있음)
        from app.common.utils import iou as iou_fn

        best = None
        best_score = -1.0
        for f in faces:
            fx, fy, fw, fh = f[0:4] / scale
            cand_box = (fx, fy, fx + fw, fy + fh)
            overlap = iou_fn(cand_box, bbox_in_roi)
            det_score = float(f[14])
            # IoU 우선, 동률이면 detection score
            combined = overlap * 2.0 + det_score
            if combined > best_score:
                best_score = combined
                best = f

        if best is None:
            return None

        pts = best[4:14].reshape(5, 2).astype(np.float32) / scale
        # YuNet 순서 -> 내부 표준 순서
        ordered = pts[self._YUNET_ORDER].copy()

        # 좌/우 일관성 보정 (weight 에 따라 뒤집힌 경우 대비)
        if ordered[0, 0] > ordered[1, 0]:
            ordered[[0, 1]] = ordered[[1, 0]]
        if ordered[3, 0] > ordered[4, 0]:
            ordered[[3, 4]] = ordered[[4, 3]]
        return ordered


# ------------------------------------------------------------
class CompositeLandmarkProvider(LandmarkProvider):
    """detector landmark 우선, 없으면 YuNet fallback.

    실제 파이프라인에서는 이 클래스를 쓴다.
    """

    def __init__(self, detector_has_landmarks: bool, config: Config):
        self.detector_provider = DetectorLandmarkProvider()
        self.detector_has_landmarks = detector_has_landmarks
        self._fallback: Optional[YuNetLandmarkProvider] = None
        self._fallback_failed = False
        self._config = config

        if detector_has_landmarks:
            logger.info("Landmark: YOLO detector keypoint 사용 (YuNet 은 필요 시에만 로딩)")
        else:
            # detector 가 landmark 를 못 주면 YuNet 은 필수다. 즉시 로딩해서
            # 파일이 없으면 시작 시점에 명확히 실패시킨다.
            self._fallback = YuNetLandmarkProvider(config)
            logger.info("Landmark: YuNet fallback 사용")

    def _get_fallback(self) -> Optional[YuNetLandmarkProvider]:
        if self._fallback is not None or self._fallback_failed:
            return self._fallback
        try:
            self._fallback = YuNetLandmarkProvider(self._config)
        except Exception as exc:  # noqa: BLE001
            self._fallback_failed = True
            logger.warning("YuNet fallback 로딩 실패 (detector landmark 만 사용): %s", exc)
        return self._fallback

    def get_landmarks(self, frame, bbox, detector_landmarks=None):
        lm = self.detector_provider.get_landmarks(frame, bbox, detector_landmarks)
        if lm is not None:
            return lm
        fb = self._get_fallback()
        if fb is None:
            return None
        return fb.get_landmarks(frame, bbox, None)

    @property
    def name(self) -> str:
        return "detector+yunet" if self.detector_has_landmarks else "yunet"
