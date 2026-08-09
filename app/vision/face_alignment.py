"""ArcFace 표준 112x112 face alignment.

중요:
  얼굴 사진끼리 서로 정렬하는 것이 아니다.
  *모든* 얼굴을 동일한 ArcFace reference template(112x112)에 정렬하는 것이다.

  Similarity Transform(회전 + 균일 스케일 + 이동)만 사용하므로
  위치 / scale / roll 은 정규화되지만 yaw 는 강제로 정면화되지 않는다.
  (그래서 enrollment 에서 LEFT / FRONTAL / RIGHT 를 따로 모으는 것이 의미가 있다.)

별도의 딥러닝 alignment 모델은 사용하지 않는다. NumPy + cv2.warpAffine 만 사용.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.common.types import LandmarkIndex
from app.common.utils import ensure_dir, get_logger

logger = get_logger(__name__)

ALIGNED_SIZE = 112

# ------------------------------------------------------------
# ArcFace 표준 5-point reference (112x112 기준)
# InsightFace 의 arcface_dst 와 동일한 값이다.
# 순서: left_eye, right_eye, nose, left_mouth, right_mouth
# (여기서 left/right 는 '이미지 상의' 좌/우 — 관찰자 기준)
# ------------------------------------------------------------
ARCFACE_REFERENCE_112 = np.array(
    [
        [38.2946, 51.6963],   # left eye
        [73.5318, 51.5014],   # right eye
        [56.0252, 71.7366],   # nose
        [41.5493, 92.3655],   # left mouth corner
        [70.7299, 92.2041],   # right mouth corner
    ],
    dtype=np.float32,
)


def get_reference_landmarks(size: int = ALIGNED_SIZE) -> np.ndarray:
    """출력 크기에 맞게 스케일된 reference landmark 반환."""
    if size == ALIGNED_SIZE:
        return ARCFACE_REFERENCE_112.copy()
    return ARCFACE_REFERENCE_112 * (float(size) / ALIGNED_SIZE)


def estimate_similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Umeyama similarity transform 추정. (2x3 affine matrix 반환)

    src : (N,2) 현재 얼굴의 landmark
    dst : (N,2) reference template landmark

    cv2.estimateAffinePartial2D 는 RANSAC 기반이라 점이 5개뿐일 때
    불안정할 수 있으므로 closed-form Umeyama 로 직접 계산한다.
    """
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if src.shape != dst.shape or src.shape[0] < 2:
        raise ValueError(f"landmark shape 불일치: src={src.shape}, dst={dst.shape}")

    n = src.shape[0]
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    # 공분산 행렬
    cov = dst_demean.T @ src_demean / n

    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(cov) < 0:
        d[1] = -1.0

    U, S, Vt = np.linalg.svd(cov)
    rank = np.linalg.matrix_rank(cov)

    if rank == 0:
        raise ValueError("landmark 가 한 점으로 축퇴되어 transform 을 계산할 수 없습니다.")
    if rank == 1:
        if np.linalg.det(U) * np.linalg.det(Vt) > 0:
            R = U @ Vt
        else:
            s_last = d[1]
            d[1] = -1.0
            R = U @ np.diag(d) @ Vt
            d[1] = s_last
    else:
        R = U @ np.diag(d) @ Vt

    src_var = src_demean.var(axis=0).sum()
    if src_var < 1e-12:
        raise ValueError("landmark 분산이 0 입니다. alignment 불가.")
    scale = (S * d).sum() / src_var

    M = np.zeros((2, 3), dtype=np.float64)
    M[:, :2] = scale * R
    M[:, 2] = dst_mean - scale * R @ src_mean
    return M.astype(np.float32)


def align_face(
    image: np.ndarray,
    landmarks: np.ndarray,
    size: int = ALIGNED_SIZE,
) -> np.ndarray:
    """landmark 5점을 ArcFace template 에 맞춰 warp 한 112x112 BGR 이미지 반환.

    image     : 원본(또는 ROI) BGR 이미지
    landmarks : (5,2) — image 와 같은 좌표계, 내부 표준 순서
    """
    lm = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    if lm.shape[0] != 5:
        raise ValueError(f"5-point landmark 가 필요합니다. 현재: {lm.shape}")

    ref = get_reference_landmarks(size)
    M = estimate_similarity_transform(lm, ref)
    aligned = cv2.warpAffine(
        image, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    return aligned


def align_face_with_matrix(
    image: np.ndarray,
    landmarks: np.ndarray,
    size: int = ALIGNED_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """align_face 와 동일하지만 변환행렬도 함께 반환 (디버그용)."""
    lm = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    ref = get_reference_landmarks(size)
    M = estimate_similarity_transform(lm, ref)
    aligned = cv2.warpAffine(
        image, M, (size, size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    return aligned, M


# ------------------------------------------------------------
# yaw_proxy
# ------------------------------------------------------------
def compute_yaw_proxy(landmarks: np.ndarray) -> float:
    """5-point landmark 로부터 좌우 회전 정도를 나타내는 proxy 값 계산.

    !!! 이 값은 실제 yaw 각도(degree)가 아니다. 절대 각도로 표시하지 말 것. !!!

    정의:
        eye_mid   = (left_eye + right_eye) / 2
        mouth_mid = (left_mouth + right_mouth) / 2
        face_axis = eye_mid -> mouth_mid 를 잇는 얼굴 세로축
        코가 이 세로축에서 좌/우로 얼마나 벗어났는지를
        양 눈 사이 거리로 정규화한 값.

    반환:
        음수  -> 얼굴이 이미지 기준 왼쪽을 향함 (코가 왼쪽으로 치우침) -> LEFT
        0 근처 -> 정면 (FRONTAL)
        양수  -> RIGHT

    roll(고개 기울임)의 영향을 줄이기 위해 단순 x 차이가 아니라
    얼굴 세로축에 수직인 방향으로 투영한 거리를 사용한다.
    """
    lm = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    if lm.shape[0] != 5:
        raise ValueError("yaw_proxy 계산에는 5-point landmark 가 필요합니다.")

    left_eye = lm[LandmarkIndex.LEFT_EYE]
    right_eye = lm[LandmarkIndex.RIGHT_EYE]
    nose = lm[LandmarkIndex.NOSE]
    left_mouth = lm[LandmarkIndex.LEFT_MOUTH]
    right_mouth = lm[LandmarkIndex.RIGHT_MOUTH]

    eye_mid = (left_eye + right_eye) * 0.5
    mouth_mid = (left_mouth + right_mouth) * 0.5

    eye_dist = float(np.linalg.norm(right_eye - left_eye))
    if eye_dist < 1e-6:
        return 0.0

    axis = mouth_mid - eye_mid                      # 얼굴 세로축 (아래 방향)
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-6:
        # 세로축이 축퇴된 경우 단순 x 편차로 fallback
        return float((nose[0] - eye_mid[0]) / eye_dist)

    axis_unit = axis / axis_norm
    # 세로축에 수직인 단위벡터.
    # 이미지 좌표계는 y 가 아래로 증가하므로 axis 가 아래(0,1)를 향할 때
    # perp = (axis.y, -axis.x) = (1,0) 즉 이미지 오른쪽을 가리킨다.
    perp = np.array([axis_unit[1], -axis_unit[0]], dtype=np.float32)

    # 얼굴 중심선 위의 기준점(눈-입 중점의 중간)에서 코까지의 수직 편차
    center = (eye_mid + mouth_mid) * 0.5
    offset = float(np.dot(nose - center, perp))

    # 코가 오른쪽으로 치우칠수록 양수 -> RIGHT
    return float(offset / eye_dist)


def classify_pose(yaw_proxy: float, threshold: float = 0.15):
    """yaw_proxy 를 LEFT / FRONTAL / RIGHT 로 분류 (고정 임계값)."""
    from app.common.types import Pose

    if yaw_proxy < -threshold:
        return Pose.LEFT
    if yaw_proxy > threshold:
        return Pose.RIGHT
    return Pose.FRONTAL


def classify_pose_range(yaw_proxy: float, low: float, high: float):
    """구간 임계값으로 분류. low 미만이면 LEFT, high 초과면 RIGHT."""
    from app.common.types import Pose

    if yaw_proxy < low:
        return Pose.LEFT
    if yaw_proxy > high:
        return Pose.RIGHT
    return Pose.FRONTAL


@dataclass
class PoseThresholds:
    """등록 영상 한 편에서 결정된 pose 분류 경계."""

    low: float
    high: float
    adaptive: bool          # 관측 분포로 정했는가 (False 면 고정 임계값)
    center: float           # 이 사람의 '정면' 기준값 (yaw_proxy 중앙값)
    spread: float           # p90 - p10. 고개를 얼마나 돌렸는지
    reason: str = ""        # 고정 임계값으로 되돌아간 이유


def compute_pose_thresholds(
    yaw_values,
    fixed_threshold: float = 0.15,
    min_spread: float = 0.18,
    adaptive: bool = True,
    low_pct: float = 33.0,
    high_pct: float = 67.0,
) -> PoseThresholds:
    """등록 영상 전체의 yaw_proxy 분포를 보고 pose 경계를 정한다.

    왜 고정 임계값만으로는 부족한가
    --------------------------------
    yaw_proxy 는 5-point landmark 의 기하 비율이라 **사람마다 '정면' 값이 다르다**.
    얼굴 비대칭, 코 높이, 카메라 각도에 따라 중앙값이 통째로 치우친다.

    실측 예 (동일한 좌->정면->우 스윕 영상 2편):
        인물A  yaw 범위 -0.364 ~ +0.131, 중앙값 -0.083
               고정 ±0.15 -> LEFT 20 / FRONTAL 30 / RIGHT 0   (RIGHT 를 못 만듦)
        인물B  yaw 범위 -0.123 ~ +0.214, 중앙값 +0.013
               고정 ±0.15 -> LEFT 0 / FRONTAL 41 / RIGHT 9    (LEFT 를 못 만듦)
    두 경우 모두 33/67 분위수로 자르면 17/16/17 로 고르게 나뉜다.

    그래서 분포가 충분히 넓을 때는 분위수로 경계를 잡는다.

    안전장치
    --------
    고개를 거의 안 돌린 영상(전부 정면)에 분위수를 적용하면
    정면 프레임을 LEFT/RIGHT 로 잘못 라벨링하게 된다. 이건 Gallery 를 오염시킨다.
    그래서 spread(p90-p10)가 min_spread 미만이면 고정 임계값으로 되돌아가고,
    사용자에게 '고개를 더 돌려서 다시 찍으라' 고 알린다.
    """
    y = np.asarray(list(yaw_values), dtype=np.float32)
    if y.size == 0:
        return PoseThresholds(-fixed_threshold, fixed_threshold, False, 0.0, 0.0,
                              "유효 프레임 없음")

    center = float(np.median(y))
    spread = float(np.percentile(y, 90) - np.percentile(y, 10))

    if not adaptive:
        return PoseThresholds(center - fixed_threshold, center + fixed_threshold,
                              False, center, spread, "adaptive 비활성화")

    if y.size < 9:
        return PoseThresholds(center - fixed_threshold, center + fixed_threshold,
                              False, center, spread, "유효 프레임이 너무 적음")

    if spread < min_spread:
        # 고개를 충분히 돌리지 않았다 -> 억지로 3분할하지 않는다
        return PoseThresholds(
            center - fixed_threshold, center + fixed_threshold, False, center, spread,
            f"고개 회전 폭 부족 (spread={spread:.3f} < {min_spread:.3f})",
        )

    low = float(np.percentile(y, low_pct))
    high = float(np.percentile(y, high_pct))
    if high - low < 1e-3:
        return PoseThresholds(center - fixed_threshold, center + fixed_threshold,
                              False, center, spread, "분포가 한 점에 몰림")

    return PoseThresholds(low, high, True, center, spread)


def landmarks_are_valid(
    landmarks: Optional[np.ndarray],
    bbox: Optional[np.ndarray] = None,
    min_eye_dist_ratio: float = 0.15,
) -> bool:
    """landmark 기본 sanity check.

    - 5점인가
    - NaN/Inf 없는가
    - 눈 사이 거리가 얼굴 폭 대비 충분한가 (너무 작으면 검출 오류)
    - 눈이 입보다 위에 있는가
    """
    if landmarks is None:
        return False
    lm = np.asarray(landmarks, dtype=np.float32)
    if lm.shape != (5, 2) or not np.all(np.isfinite(lm)):
        return False

    left_eye = lm[LandmarkIndex.LEFT_EYE]
    right_eye = lm[LandmarkIndex.RIGHT_EYE]
    mouth_mid = (lm[LandmarkIndex.LEFT_MOUTH] + lm[LandmarkIndex.RIGHT_MOUTH]) * 0.5

    eye_dist = float(np.linalg.norm(right_eye - left_eye))
    if eye_dist < 2.0:
        return False

    eye_mid_y = (left_eye[1] + right_eye[1]) * 0.5
    if mouth_mid[1] <= eye_mid_y:
        # 입이 눈보다 위 -> 순서가 뒤바뀌었거나 오검출
        return False

    if bbox is not None:
        face_w = float(bbox[2]) - float(bbox[0])
        if face_w > 1.0 and eye_dist / face_w < min_eye_dist_ratio:
            return False

    return True


# ------------------------------------------------------------
# Debug 저장
# ------------------------------------------------------------
def save_aligned_debug(
    aligned: np.ndarray, directory: str | Path, stem: str
) -> Optional[str]:
    """debug 모드에서 aligned face 를 저장. 실패해도 파이프라인을 막지 않는다."""
    try:
        out_dir = ensure_dir(directory)
        path = out_dir / f"{stem}.jpg"
        cv2.imwrite(str(path), aligned)
        return str(path)
    except (OSError, cv2.error) as exc:
        logger.debug("aligned face 저장 실패: %s", exc)
        return None


def draw_landmarks(image: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Debug View 용 — landmark 5점을 그린 복사본 반환."""
    out = image.copy()
    colors = [
        (255, 128, 0),   # left eye  - blue-ish
        (0, 200, 255),   # right eye - yellow-ish
        (0, 255, 0),     # nose      - green
        (255, 0, 255),   # left mouth
        (0, 0, 255),     # right mouth
    ]
    lm = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
    radius = max(1, int(round(min(out.shape[:2]) / 60)))
    for i, (x, y) in enumerate(lm):
        cv2.circle(out, (int(round(x)), int(round(y))), radius,
                   colors[i % len(colors)], -1, lineType=cv2.LINE_AA)
    return out
