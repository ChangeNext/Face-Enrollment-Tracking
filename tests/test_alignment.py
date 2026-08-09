"""Face alignment / yaw_proxy 테스트."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.common.types import LandmarkIndex, Pose
from app.vision.face_alignment import (
    ALIGNED_SIZE,
    ARCFACE_REFERENCE_112,
    align_face,
    classify_pose,
    classify_pose_range,
    compute_pose_thresholds,
    compute_yaw_proxy,
    estimate_similarity_transform,
    get_reference_landmarks,
    landmarks_are_valid,
)


def apply_affine(M: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homo = np.hstack([pts, np.ones((pts.shape[0], 1))])
    return (homo @ np.asarray(M, dtype=np.float64).T).astype(np.float32)


def similarity(scale: float, degrees: float, tx: float, ty: float) -> np.ndarray:
    theta = np.deg2rad(degrees)
    c, s = np.cos(theta), np.sin(theta)
    return np.array(
        [[scale * c, -scale * s, tx], [scale * s, scale * c, ty]], dtype=np.float64
    )


# ------------------------------------------------------------
def test_reference_landmarks_scale():
    ref = get_reference_landmarks(224)
    np.testing.assert_allclose(ref, ARCFACE_REFERENCE_112 * 2.0, rtol=1e-6)


def test_transform_recovers_known_similarity():
    """알려진 similarity 변환을 정확히 되돌리는지 확인."""
    M_true = similarity(1.7, 23.0, 40.0, -15.0)
    src = apply_affine(M_true, ARCFACE_REFERENCE_112)

    M_est = estimate_similarity_transform(src, ARCFACE_REFERENCE_112)
    recovered = apply_affine(M_est, src)
    np.testing.assert_allclose(recovered, ARCFACE_REFERENCE_112, atol=1e-3)


@pytest.mark.parametrize("degrees", [-40.0, -12.0, 0.0, 17.0, 35.0])
@pytest.mark.parametrize("scale", [0.6, 1.0, 2.4])
def test_alignment_is_invariant_to_scale_and_roll(scale, degrees):
    """위치 / scale / roll 이 달라도 항상 같은 template 으로 정렬되어야 한다."""
    M_true = similarity(scale, degrees, 130.0, 90.0)
    landmarks = apply_affine(M_true, ARCFACE_REFERENCE_112)

    M_est = estimate_similarity_transform(landmarks, ARCFACE_REFERENCE_112)
    aligned_pts = apply_affine(M_est, landmarks)
    np.testing.assert_allclose(aligned_pts, ARCFACE_REFERENCE_112, atol=1e-2)


def test_align_face_output_shape_and_content():
    """실제 warpAffine 결과가 112x112 이고, 눈 위치에 표식이 오는지 확인."""
    img = np.zeros((400, 400, 3), dtype=np.uint8)
    M_true = similarity(2.0, 10.0, 90.0, 60.0)
    landmarks = apply_affine(M_true, ARCFACE_REFERENCE_112)

    # 각 landmark 위치에 흰 점을 찍어둔다
    for x, y in landmarks:
        cv2.circle(img, (int(round(x)), int(round(y))), 4, (255, 255, 255), -1)

    aligned = align_face(img, landmarks)
    assert aligned.shape == (ALIGNED_SIZE, ALIGNED_SIZE, 3)

    # reference 좌표 위치에 밝은 픽셀이 있어야 한다
    for x, y in ARCFACE_REFERENCE_112:
        patch = aligned[
            max(0, int(y) - 3): int(y) + 4, max(0, int(x) - 3): int(x) + 4
        ]
        assert patch.max() > 120, f"reference 위치 ({x:.0f},{y:.0f}) 에 얼굴 특징이 없습니다"


def test_align_face_rejects_wrong_landmark_count():
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        align_face(img, np.zeros((3, 2), dtype=np.float32))


def test_degenerate_landmarks_raise():
    with pytest.raises(ValueError):
        estimate_similarity_transform(
            np.zeros((5, 2), dtype=np.float32), ARCFACE_REFERENCE_112
        )


# ------------------------------------------------------------
# yaw_proxy
# ------------------------------------------------------------
def build_landmarks(nose_offset_x: float) -> np.ndarray:
    """정면 얼굴에서 코만 좌우로 이동시킨 landmark 를 만든다."""
    lm = ARCFACE_REFERENCE_112.copy()
    lm[LandmarkIndex.NOSE, 0] += nose_offset_x
    return lm


def test_yaw_proxy_is_near_zero_for_frontal():
    yaw = compute_yaw_proxy(ARCFACE_REFERENCE_112)
    assert abs(yaw) < 0.05


def test_yaw_proxy_sign_convention():
    """코가 왼쪽으로 치우치면 음수(LEFT), 오른쪽이면 양수(RIGHT)."""
    assert compute_yaw_proxy(build_landmarks(-12.0)) < -0.15
    assert compute_yaw_proxy(build_landmarks(+12.0)) > 0.15


def test_yaw_proxy_is_roll_invariant():
    """고개를 기울여도(roll) yaw_proxy 가 크게 변하지 않아야 한다."""
    lm = build_landmarks(+10.0)
    base = compute_yaw_proxy(lm)
    for degrees in (-30.0, -15.0, 15.0, 30.0):
        rotated = apply_affine(similarity(1.0, degrees, 0.0, 0.0), lm)
        assert abs(compute_yaw_proxy(rotated) - base) < 0.03


def test_yaw_proxy_is_scale_invariant():
    lm = build_landmarks(+9.0)
    base = compute_yaw_proxy(lm)
    scaled = apply_affine(similarity(3.5, 0.0, 50.0, 50.0), lm)
    assert abs(compute_yaw_proxy(scaled) - base) < 1e-3


def test_classify_pose():
    assert classify_pose(-0.4, 0.15) is Pose.LEFT
    assert classify_pose(0.0, 0.15) is Pose.FRONTAL
    assert classify_pose(0.10, 0.15) is Pose.FRONTAL
    assert classify_pose(0.4, 0.15) is Pose.RIGHT


def test_classify_pose_range():
    assert classify_pose_range(-0.5, -0.2, 0.1) is Pose.LEFT
    assert classify_pose_range(0.0, -0.2, 0.1) is Pose.FRONTAL
    assert classify_pose_range(0.5, -0.2, 0.1) is Pose.RIGHT


# ------------------------------------------------------------
# 적응형 pose 임계값
# ------------------------------------------------------------
def split_counts(yaws, th):
    poses = [classify_pose_range(y, th.low, th.high) for y in yaws]
    return (
        sum(p is Pose.LEFT for p in poses),
        sum(p is Pose.FRONTAL for p in poses),
        sum(p is Pose.RIGHT for p in poses),
    )


def legacy_counts(yaws, threshold=0.15):
    """중앙값 보정이 없던 예전 방식 (classify_pose 고정 임계값)."""
    poses = [classify_pose(y, threshold) for y in yaws]
    return (
        sum(p is Pose.LEFT for p in poses),
        sum(p is Pose.FRONTAL for p in poses),
        sum(p is Pose.RIGHT for p in poses),
    )


def test_adaptive_fixes_offset_person_a():
    """실측 재현: 인물A 는 yaw 중앙값이 -0.083 으로 치우쳐
    보정 없는 고정 임계값(±0.15)으로는 RIGHT 가 0개가 된다."""
    yaws = np.linspace(-0.364, 0.131, 50)

    assert legacy_counts(yaws)[2] == 0              # 예전 방식: RIGHT 0개

    adaptive = compute_pose_thresholds(yaws, fixed_threshold=0.15, adaptive=True)
    assert adaptive.adaptive is True
    left, frontal, right = split_counts(yaws, adaptive)
    assert min(left, frontal, right) >= 10          # 세 pose 모두 확보


def test_adaptive_fixes_offset_person_b():
    """실측 재현: 인물B 는 yaw 중앙값이 +0.013 이라 예전 방식으로는 LEFT 가 0개."""
    yaws = np.linspace(-0.123, 0.214, 50)

    assert legacy_counts(yaws)[0] == 0              # 예전 방식: LEFT 0개

    adaptive = compute_pose_thresholds(yaws, fixed_threshold=0.15, adaptive=True)
    left, frontal, right = split_counts(yaws, adaptive)
    assert min(left, frontal, right) >= 10


def test_median_centering_helps_even_without_percentiles():
    """adaptive 를 꺼도 중앙값 보정만으로 한쪽 pose 가 0개가 되는 것은 막아준다."""
    yaws = np.linspace(-0.364, 0.131, 50)
    centered = compute_pose_thresholds(yaws, fixed_threshold=0.15, adaptive=False)
    assert centered.adaptive is False
    left, frontal, right = split_counts(yaws, centered)
    assert left > 0 and right > 0                   # 0개인 pose 가 사라진다


def test_adaptive_refuses_when_head_not_turned():
    """고개를 안 돌린 영상에 분위수를 적용하면 정면을 LEFT/RIGHT 로 오분류한다.
    그래서 회전 폭이 부족하면 고정 임계값으로 되돌아가야 한다."""
    yaws = np.random.default_rng(0).normal(0.0, 0.01, 50)   # 전부 정면

    th = compute_pose_thresholds(yaws, fixed_threshold=0.15, min_spread=0.18)
    assert th.adaptive is False
    assert "회전 폭 부족" in th.reason
    left, frontal, right = split_counts(yaws, th)
    assert frontal == 50 and left == 0 and right == 0        # 전부 FRONTAL 로 남는다


def test_adaptive_needs_enough_samples():
    th = compute_pose_thresholds([-0.3, 0.0, 0.3], fixed_threshold=0.15)
    assert th.adaptive is False
    assert "너무 적음" in th.reason


def test_empty_yaw_values():
    th = compute_pose_thresholds([], fixed_threshold=0.15)
    assert th.adaptive is False
    assert th.low == -0.15 and th.high == 0.15


def test_thresholds_report_center_and_spread():
    yaws = np.linspace(-0.364, 0.131, 50)
    th = compute_pose_thresholds(yaws, fixed_threshold=0.15)
    assert th.center == pytest.approx(float(np.median(yaws)), abs=1e-6)
    assert th.spread > 0.3


# ------------------------------------------------------------
def test_landmark_validity_checks():
    bbox = np.array([0, 0, 112, 112], dtype=np.float32)
    assert landmarks_are_valid(ARCFACE_REFERENCE_112, bbox) is True
    assert landmarks_are_valid(None, bbox) is False
    assert landmarks_are_valid(np.zeros((4, 2), dtype=np.float32), bbox) is False

    with_nan = ARCFACE_REFERENCE_112.copy()
    with_nan[0, 0] = np.nan
    assert landmarks_are_valid(with_nan, bbox) is False

    # 입이 눈보다 위에 있는 뒤집힌 landmark
    flipped = ARCFACE_REFERENCE_112.copy()
    flipped[[LandmarkIndex.LEFT_EYE, LandmarkIndex.RIGHT_EYE], 1] = 100.0
    flipped[[LandmarkIndex.LEFT_MOUTH, LandmarkIndex.RIGHT_MOUTH], 1] = 40.0
    assert landmarks_are_valid(flipped, bbox) is False

    # 눈 간격이 얼굴 폭 대비 지나치게 좁음
    narrow = ARCFACE_REFERENCE_112.copy()
    narrow[LandmarkIndex.RIGHT_EYE, 0] = narrow[LandmarkIndex.LEFT_EYE, 0] + 5.0
    assert landmarks_are_valid(narrow, np.array([0, 0, 300, 300]), 0.15) is False
