"""Face quality gate.

Enrollment 와 Recognition 양쪽에서 사용한다.
모든 threshold 는 config.yaml 에서 온다. 하드코딩 금지.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from app.common.types import QualityResult
from app.common.utils import get_logger

logger = get_logger(__name__)


@dataclass
class QualityThresholds:
    min_face_size: float = 80.0
    min_detection_conf: float = 0.50
    min_blur_var: float = 40.0
    brightness_min: float = 40.0
    brightness_max: float = 225.0

    @classmethod
    def from_config(cls, section: dict) -> "QualityThresholds":
        return cls(
            min_face_size=float(section.get("min_face_size", 80)),
            min_detection_conf=float(section.get("min_detection_conf", 0.50)),
            min_blur_var=float(section.get("min_blur_var", 40.0)),
            brightness_min=float(section.get("brightness_min", 40.0)),
            brightness_max=float(section.get("brightness_max", 225.0)),
        )


def laplacian_variance(gray: np.ndarray) -> float:
    """Blur 지표. 값이 낮을수록 흐릿하다."""
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def brightness_mean(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return float(np.mean(gray))


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def evaluate_face_quality(
    face_image: np.ndarray,
    detection_conf: float,
    thresholds: QualityThresholds,
    bbox: Optional[np.ndarray] = None,
) -> QualityResult:
    """얼굴 crop 의 품질을 평가한다.

    face_image : 얼굴 영역 BGR crop (aligned 이전, raw crop 권장)
    bbox       : 원본 좌표계 bbox. 주면 face_size 를 bbox 기준으로 계산한다.
    """
    if face_image is None or face_image.size == 0:
        return QualityResult(ok=False, reason="빈 이미지")

    if bbox is not None:
        w = float(bbox[2]) - float(bbox[0])
        h = float(bbox[3]) - float(bbox[1])
    else:
        h, w = float(face_image.shape[0]), float(face_image.shape[1])
    face_size = min(w, h)

    gray = _to_gray(face_image)
    blur = laplacian_variance(gray)
    bright = brightness_mean(gray)

    result = QualityResult(
        ok=True,
        score=0.0,
        face_size=face_size,
        blur_var=blur,
        brightness=bright,
        detection_conf=float(detection_conf),
    )

    if face_size < thresholds.min_face_size:
        result.ok = False
        result.reason = f"얼굴이 너무 작음 ({face_size:.0f}px < {thresholds.min_face_size:.0f}px)"
        return result

    if detection_conf < thresholds.min_detection_conf:
        result.ok = False
        result.reason = f"검출 신뢰도 낮음 ({detection_conf:.2f} < {thresholds.min_detection_conf:.2f})"
        return result

    if blur < thresholds.min_blur_var:
        result.ok = False
        result.reason = f"흐릿함 (blur={blur:.1f} < {thresholds.min_blur_var:.1f})"
        return result

    if bright < thresholds.brightness_min:
        result.ok = False
        result.reason = f"너무 어두움 (brightness={bright:.0f})"
        return result

    if bright > thresholds.brightness_max:
        result.ok = False
        result.reason = f"너무 밝음/과노출 (brightness={bright:.0f})"
        return result

    result.score = compute_quality_score(result, thresholds)
    return result


def compute_quality_score(q: QualityResult, t: QualityThresholds) -> float:
    """0~1 종합 품질 점수. candidate 선택 시 정렬 기준으로 사용한다.

    구성: 얼굴 크기(40%) + 선명도(35%) + 검출신뢰도(15%) + 밝기 적정성(10%)
    """
    # 얼굴 크기: min_face_size ~ min_face_size*3 구간을 0~1 로
    size_span = max(1.0, t.min_face_size * 2.0)
    size_score = np.clip((q.face_size - t.min_face_size) / size_span, 0.0, 1.0)

    # 선명도: min_blur_var ~ min_blur_var*8 구간
    blur_span = max(1.0, t.min_blur_var * 7.0)
    blur_score = np.clip((q.blur_var - t.min_blur_var) / blur_span, 0.0, 1.0)

    conf_score = np.clip(q.detection_conf, 0.0, 1.0)

    # 밝기: 중앙(=범위 한가운데)에 가까울수록 좋다
    mid = (t.brightness_min + t.brightness_max) * 0.5
    half = max(1.0, (t.brightness_max - t.brightness_min) * 0.5)
    bright_score = np.clip(1.0 - abs(q.brightness - mid) / half, 0.0, 1.0)

    score = (
        0.40 * size_score
        + 0.35 * blur_score
        + 0.15 * conf_score
        + 0.10 * bright_score
    )
    return float(np.clip(score, 0.0, 1.0))
