"""Video source 및 tracking 세션 헬퍼.

Tracking 알고리즘 자체는 ultralytics 의 ByteTrack 구현을 그대로 사용한다
(FaceDetector.track). 여기서는 그 주변부를 담당한다.

  - VideoSource : 파일 / 웹캠 통합 래퍼
                  웹캠은 'latest-frame 우선' 정책으로 오래된 프레임을 쌓지 않는다.
  - TrackedFrame: 한 프레임의 추적 결과 묶음
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.common.types import FaceDetection
from app.common.utils import get_logger

logger = get_logger(__name__)


@dataclass
class TrackedFrame:
    frame_index: int
    frame: np.ndarray
    detections: list[FaceDetection] = field(default_factory=list)
    timestamp: float = 0.0


class VideoSourceError(RuntimeError):
    pass


class VideoSource:
    """cv2.VideoCapture 래퍼.

    source:
        str/Path -> 영상 파일
        int      -> 웹캠 인덱스
    """

    def __init__(self, source: str | int | Path, is_webcam: bool = False):
        self.source = source
        self.is_webcam = is_webcam or isinstance(source, int)

        if not self.is_webcam:
            p = Path(str(source))
            if not p.exists():
                raise VideoSourceError(f"영상 파일을 찾을 수 없습니다: {p}")
            self.cap = cv2.VideoCapture(str(p))
        else:
            # Windows 에서는 DSHOW 백엔드가 지연이 적다
            backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(int(source), backend)
            # 내부 버퍼를 최소화해서 오래된 프레임이 쌓이지 않게 한다
            try:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except cv2.error:
                pass

        if not self.cap.isOpened():
            raise VideoSourceError(
                f"영상 소스를 열 수 없습니다: {source}\n"
                f"  (코덱 문제이거나 다른 프로그램이 카메라를 점유 중일 수 있습니다)"
            )

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self.fps <= 1e-3 or self.fps > 240.0:
            logger.warning("영상 FPS 를 읽을 수 없어 30.0 으로 가정합니다.")
            self.fps = 30.0

        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if self.is_webcam:
            self.total_frames = 0
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        logger.info(
            "영상 소스 열기: %s (%dx%d, %.2f fps, %d frames)",
            source, self.width, self.height, self.fps, self.total_frames,
        )

    def read(self) -> tuple[bool, Optional[np.ndarray]]:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return False, None
        return True, frame

    def read_latest(self, max_skip: int = 4) -> tuple[bool, Optional[np.ndarray]]:
        """웹캠용 — 밀린 프레임을 버리고 최신 프레임을 읽는다.

        처리 속도가 입력 속도를 못 따라갈 때 지연이 무한히 쌓이는 것을 막는다.
        """
        if not self.is_webcam:
            return self.read()
        ok, frame = self.cap.read()
        if not ok:
            return False, None
        # grab() 은 디코딩을 생략하므로 저렴하게 버릴 수 있다
        for _ in range(max_skip):
            if not self.cap.grab():
                break
            ok2, f2 = self.cap.retrieve()
            if ok2 and f2 is not None:
                frame = f2
            else:
                break
        return True, frame

    def seek(self, frame_index: int) -> bool:
        if self.is_webcam:
            return False
        return bool(self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index)))

    def release(self) -> None:
        try:
            self.cap.release()
        except cv2.error:
            pass

    def __enter__(self) -> "VideoSource":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class FrameRateLimiter:
    """영상 파일 재생을 실제 FPS 에 맞춰 늦추는 간단한 페이서.

    처리 속도가 더 느리면 아무것도 하지 않는다(따라잡으려 하지 않는다).
    """

    def __init__(self, fps: float):
        self.interval = 1.0 / fps if fps > 1e-3 else 0.0
        self._next = 0.0

    def reset(self) -> None:
        self._next = time.perf_counter() + self.interval

    def wait(self, stop_event: Optional[threading.Event] = None) -> None:
        if self.interval <= 0:
            return
        now = time.perf_counter()
        if self._next <= 0:
            self._next = now + self.interval
            return
        delay = self._next - now
        if delay > 0:
            if stop_event is not None:
                stop_event.wait(min(delay, 0.5))
            else:
                time.sleep(min(delay, 0.5))
            self._next += self.interval
        else:
            # 이미 늦었다 — 따라잡기를 포기하고 기준점을 재설정
            self._next = now + self.interval
