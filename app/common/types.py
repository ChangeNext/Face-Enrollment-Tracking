"""공통 데이터 타입 정의.

이 PoC 에서 가장 중요한 개념은 3개의 ID 를 엄격히 분리하는 것이다.

  track_id  : ByteTrack 이 부여하는 *임시* ID. 화면을 나갔다 오면 바뀐다.
  person_id : Gallery DB 내부 인물 식별자 (예: person_001). 자동 생성.
  target_id : 사용자가 등록 시 직접 지정한 *영구* ID (예: 1). UNIQUE.

track_id 가 7 -> 21 로 바뀌어도 target_id 는 1 로 유지되어야 한다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


# ------------------------------------------------------------
# Detection
# ------------------------------------------------------------
@dataclass
class FaceDetection:
    """단일 얼굴 검출 결과.

    landmarks 는 detector 가 5-point keypoint 를 제공할 때만 채워진다.
    yolo26n-face.pt 가 landmark 를 낸다고 코드에서 *가정하지 않는다*.
    없으면 None 이고, LandmarkProvider 가 YuNet fallback 으로 채운다.
    """

    bbox: np.ndarray                       # (4,) float32, xyxy (원본 프레임 좌표)
    confidence: float
    landmarks: Optional[np.ndarray] = None  # (5,2) float32, 표준 순서
    track_id: Optional[int] = None          # tracking mode 에서만 채워짐

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    def bbox_int(self) -> tuple[int, int, int, int]:
        x1, y1, x2, y2 = self.bbox
        return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


# ------------------------------------------------------------
# Landmark 표준 순서
# ------------------------------------------------------------
class LandmarkIndex:
    """5-point landmark 의 *내부 표준 순서*.

    모델마다 순서가 다를 수 있으므로 각 Provider 의 adapter 안에서
    반드시 이 순서로 변환한 뒤 반환한다.
    """

    LEFT_EYE = 0
    RIGHT_EYE = 1
    NOSE = 2
    LEFT_MOUTH = 3
    RIGHT_MOUTH = 4

    NAMES = ("left_eye", "right_eye", "nose", "left_mouth", "right_mouth")


# ------------------------------------------------------------
# Pose (yaw_proxy 기반 — 실제 각도가 아님)
# ------------------------------------------------------------
class Pose(str, Enum):
    LEFT = "LEFT"
    FRONTAL = "FRONTAL"
    RIGHT = "RIGHT"


# ------------------------------------------------------------
# Quality
# ------------------------------------------------------------
@dataclass
class QualityResult:
    ok: bool
    reason: str = ""
    score: float = 0.0          # 0~1 정규화된 종합 품질 점수
    face_size: float = 0.0
    blur_var: float = 0.0
    brightness: float = 0.0
    detection_conf: float = 0.0


# ------------------------------------------------------------
# Enrollment
# ------------------------------------------------------------
@dataclass
class EnrollmentCandidate:
    """Enrollment 중 추출된 embedding 후보 1개."""

    frame_index: int
    embedding: np.ndarray        # (512,) float32, L2 normalized
    pose: Pose
    yaw_proxy: float
    quality_score: float
    detection_confidence: float
    aligned_face: Optional[np.ndarray] = None   # (112,112,3) BGR, preview 저장용
    preview_path: Optional[str] = None


@dataclass
class EnrollmentProgress:
    """UI 실시간 표시용 진행 상황."""

    current_frame: int = 0
    total_frames: int = 0
    faces_detected: int = 0
    valid_faces: int = 0
    selected_embeddings: int = 0
    left_count: int = 0
    frontal_count: int = 0
    right_count: int = 0
    message: str = ""

    @property
    def percent(self) -> int:
        if self.total_frames <= 0:
            return 0
        return int(min(100, round(100.0 * self.current_frame / self.total_frames)))


@dataclass
class EnrollmentResult:
    success: bool
    message: str = ""
    person_id: Optional[str] = None
    target_id: Optional[int] = None
    name: Optional[str] = None
    embedding_count: int = 0
    left_count: int = 0
    frontal_count: int = 0
    right_count: int = 0
    warnings: list[str] = field(default_factory=list)

    # 촬영 품질 진단 (사용자가 다시 찍어야 할지 판단하는 근거)
    yaw_spread: float = 0.0        # p90-p10. 고개를 얼마나 돌렸는가
    yaw_center: float = 0.0        # 이 사람의 '정면' yaw_proxy 기준값
    adaptive_pose: bool = False    # 분포 기반 적응형 경계를 썼는가
    pose_note: str = ""            # 고정 경계로 되돌아간 이유 등


# ------------------------------------------------------------
# Recognition
# ------------------------------------------------------------
class RecognitionState(str, Enum):
    UNKNOWN = "UNKNOWN"
    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"
    SUSPECT = "SUSPECT"        # CONFIRMED 였으나 최근 점수가 maintain 아래로 떨어짐
    CONFLICT = "CONFLICT"      # 같은 target_id 를 두 active track 이 주장
    EXPIRED = "EXPIRED"


@dataclass
class MatchResult:
    """Gallery matching 1회 결과."""

    person_id: Optional[str]
    target_id: Optional[int]
    name: Optional[str]
    score: float                       # winner person score
    second_person_id: Optional[str] = None
    second_score: float = 0.0
    margin: float = 0.0
    accepted: bool = False             # threshold + margin 을 통과했는가
    all_scores: list[tuple[str, str, float]] = field(default_factory=list)
    # all_scores: [(person_id, name, score), ...] score 내림차순 — Debug View 용


@dataclass
class RecognitionRequest:
    """InferenceWorker -> RecognitionWorker.

    track_uid 를 반드시 포함한다. 늦게 돌아온 결과를 폐기하기 위함.
    """

    track_uid: str
    track_id: int
    frame_index: int
    request_id: int
    face_crop: np.ndarray              # BGR, ROI 를 이미 잘라둔 이미지 (margin 포함)
    crop_origin: tuple[int, int]       # crop 좌상단의 원본 프레임 좌표 (ox, oy)
    bbox_in_crop: np.ndarray           # (4,) crop 좌표계에서의 face bbox
    detector_landmarks: Optional[np.ndarray] = None   # (5,2) crop 좌표계
    detection_confidence: float = 0.0
    enqueued_at: float = 0.0


@dataclass
class RecognitionResponse:
    """RecognitionWorker -> InferenceWorker."""

    track_uid: str
    track_id: int
    frame_index: int
    request_id: int
    ok: bool
    reason: str = ""
    match: Optional[MatchResult] = None
    latency: dict = field(default_factory=dict)     # landmark_ms / alignment_ms / ...
    debug_raw_crop: Optional[np.ndarray] = None     # Debug View 용
    debug_aligned: Optional[np.ndarray] = None
    debug_landmarks: Optional[np.ndarray] = None    # (5,2) crop 좌표계


# ------------------------------------------------------------
# Track Identity
# ------------------------------------------------------------
@dataclass
class TrackIdentity:
    """하나의 ByteTrack track 에 대한 identity 상태."""

    track_uid: str
    track_id: int

    person_id: Optional[str] = None
    target_id: Optional[int] = None
    name: Optional[str] = None

    state: RecognitionState = RecognitionState.UNKNOWN
    similarity: float = 0.0

    first_seen_frame: int = 0
    last_seen_frame: int = 0

    recognition_pending: bool = False

    candidate_person_id: Optional[str] = None
    # 최근 recognition 결과 이력: (person_id or None, score)
    candidate_scores: deque = field(default_factory=lambda: deque(maxlen=16))

    # 내부 스케줄링
    attempts: int = 0
    last_request_frame: int = -10_000
    last_confirmed_frame: int = -10_000
    last_bbox: Optional[np.ndarray] = None

    # Debug View 용 최근 매칭 상세
    last_match: Optional[MatchResult] = None

    @property
    def display_name(self) -> str:
        if self.state == RecognitionState.CONFIRMED and self.name:
            return self.name
        if self.state == RecognitionState.CANDIDATE:
            return "Candidate"
        if self.state == RecognitionState.CONFLICT:
            return "Conflict"
        return "Unknown"


# ------------------------------------------------------------
# Event log
# ------------------------------------------------------------
class EventType(str, Enum):
    NEW_TRACK = "NEW_TRACK"
    IDENTITY_CANDIDATE = "IDENTITY_CANDIDATE"
    IDENTITY_CONFIRMED = "IDENTITY_CONFIRMED"
    TRACK_EXPIRED = "TRACK_EXPIRED"
    REIDENTIFIED = "REIDENTIFIED"
    IDENTITY_CONFLICT = "IDENTITY_CONFLICT"
    UNKNOWN = "UNKNOWN"


@dataclass
class InferenceEvent:
    timestamp: str
    frame_index: int
    event: EventType
    track_id: Optional[int] = None
    person_id: Optional[str] = None
    target_id: Optional[int] = None
    name: Optional[str] = None
    similarity: float = 0.0
    detail: str = ""

    def to_row(self) -> list:
        return [
            self.timestamp,
            self.frame_index,
            self.event.value,
            "" if self.track_id is None else self.track_id,
            self.person_id or "",
            "" if self.target_id is None else self.target_id,
            self.name or "",
            f"{self.similarity:.4f}",
            self.detail,
        ]

    def to_text(self) -> str:
        parts = [self.event.value]
        if self.track_id is not None:
            parts.append(f"track_id={self.track_id}")
        if self.person_id:
            parts.append(f"person_id={self.person_id}")
        if self.target_id is not None:
            parts.append(f"target_id={self.target_id}")
        if self.name:
            parts.append(f"name={self.name}")
        if self.similarity:
            parts.append(f"score={self.similarity:.3f}")
        if self.detail:
            parts.append(self.detail)
        return " ".join(parts)


CSV_HEADER = [
    "timestamp",
    "frame_index",
    "event",
    "track_id",
    "person_id",
    "target_id",
    "name",
    "similarity",
    "detail",
]


# ------------------------------------------------------------
# Latency
# ------------------------------------------------------------
@dataclass
class LatencyStats:
    """단계별 latency (ms) 이동 평균."""

    decode_ms: float = 0.0
    yolo_ms: float = 0.0
    tracker_ms: float = 0.0
    # overlay(bbox + 라벨 + HUD) 렌더링 비용.
    # 이 항목이 없어서 예전에 overlay 가 프레임의 65% 를 먹는 것을 못 봤다.
    # 측정하지 않는 단계는 병목이 되어도 보이지 않는다.
    overlay_ms: float = 0.0
    landmark_ms: float = 0.0
    alignment_ms: float = 0.0
    encoder_ms: float = 0.0
    matching_ms: float = 0.0
    recognition_total_ms: float = 0.0
    render_fps: float = 0.0
    processing_fps: float = 0.0

    def as_dict(self) -> dict:
        return dict(self.__dict__)
