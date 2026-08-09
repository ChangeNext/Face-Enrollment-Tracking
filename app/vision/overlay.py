"""Tracking overlay 렌더링.

색상 규칙 (과한 색은 쓰지 않는다):
    CONFIRMED : Green
    CANDIDATE : Yellow
    UNKNOWN   : Gray
    CONFLICT  : Red

표시 규칙:
    검증하려는 것은 *Fixed ID(target_id) 의 안정성* 이므로
    Fixed ID 를 가장 크게, track_id 는 작게 표시한다.

한글 이름을 그려야 하므로 cv2.putText 대신 PIL 로 텍스트를 렌더링한다.
(cv2.putText 는 한글 글리프를 지원하지 않아 '???' 로 깨진다)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.common.types import RecognitionState, TrackIdentity
from app.common.utils import get_logger

logger = get_logger(__name__)

# BGR
COLOR_CONFIRMED = (90, 200, 90)
COLOR_CANDIDATE = (60, 200, 235)
COLOR_UNKNOWN = (150, 150, 150)
COLOR_CONFLICT = (70, 70, 235)

_STATE_COLOR = {
    RecognitionState.CONFIRMED: COLOR_CONFIRMED,
    RecognitionState.CANDIDATE: COLOR_CANDIDATE,
    RecognitionState.SUSPECT: COLOR_CANDIDATE,
    RecognitionState.UNKNOWN: COLOR_UNKNOWN,
    RecognitionState.EXPIRED: COLOR_UNKNOWN,
    RecognitionState.CONFLICT: COLOR_CONFLICT,
}

# 한글이 포함된 폰트 후보 (OS 별)
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\malgun.ttf",
    r"C:\Windows\Fonts\malgunbd.ttf",
    r"C:\Windows\Fonts\gulim.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
]


class TextRenderer:
    """PIL 기반 텍스트 렌더러. PIL 이 없으면 cv2.putText 로 degrade 한다."""

    def __init__(self) -> None:
        self._pil = None
        self._font_path: Optional[str] = None
        self._cache: dict[int, object] = {}
        self._measure_cache: dict[tuple[str, int], tuple[int, int]] = {}
        self._measure_img = None
        self._measure_draw = None
        try:
            from PIL import Image, ImageDraw, ImageFont  # noqa: F401

            self._pil = (Image, ImageDraw, ImageFont)
        except ImportError:
            logger.warning(
                "Pillow 가 없어 한글 이름이 깨질 수 있습니다. pip install Pillow"
            )
            return

        for cand in _FONT_CANDIDATES:
            if Path(cand).exists():
                self._font_path = cand
                break
        if self._font_path is None:
            logger.warning("한글 폰트를 찾지 못했습니다. 이름이 깨질 수 있습니다.")

    @property
    def available(self) -> bool:
        return self._pil is not None and self._font_path is not None

    def _font(self, size: int):
        if size in self._cache:
            return self._cache[size]
        _, _, ImageFont = self._pil  # type: ignore[misc]
        font = ImageFont.truetype(self._font_path, size)
        self._cache[size] = font
        return font

    def _measure_ctx(self):
        """textbbox 계산용 재사용 ImageDraw (매번 새로 만들면 낭비)."""
        if self._measure_draw is None:
            Image, ImageDraw, _ = self._pil  # type: ignore[misc]
            self._measure_img = Image.new("RGB", (1, 1))
            self._measure_draw = ImageDraw.Draw(self._measure_img)
        return self._measure_draw

    def measure(self, text: str, size: int) -> tuple[int, int]:
        """org 에서 텍스트를 그렸을 때 필요한 (폭, 높이)를 반환.

        textbbox 의 (x1-x0, y1-y0) 를 쓰면 안 된다.
        draw.text(org, ...) 는 글리프를 org + (x0, y0) 에 배치하므로
        ascender 오프셋(y0)만큼 실제 필요한 높이가 더 크다.
        그래서 원점 기준 끝점(x1, y1)을 그대로 돌려준다.
        (이걸 빼먹으면 라벨 배경 박스보다 글자가 아래로 삐져나온다)
        """
        key = (text, size)
        cached = self._measure_cache.get(key)
        if cached is not None:
            return cached

        if not self.available:
            (w, h), baseline = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, 1
            )
            result = (w, h + baseline)
        else:
            box = self._measure_ctx().textbbox((0, 0), text, font=self._font(size))
            result = (int(box[2]), int(box[3]))

        if len(self._measure_cache) > 512:
            self._measure_cache.clear()
        self._measure_cache[key] = result
        return result

    def draw(
        self,
        image: np.ndarray,
        text: str,
        org: tuple[int, int],
        size: int,
        color: tuple[int, int, int],
    ) -> np.ndarray:
        """image(BGR) 위에 텍스트를 그려서 반환. org 는 좌상단 좌표.

        *** 성능 주의 ***
        예전에는 프레임 '전체' 를 BGR->RGB->PIL->RGB->BGR 로 왕복시켰다.
        텍스트 한 줄마다 1280x720 배열을 4번 변환하는 셈이라,
        얼굴 2명 기준 프레임당 7회 = 약 27ms 가 overlay 에만 들어갔다
        (YOLO 12ms 의 2배 이상, 전체의 65%).

        지금은 텍스트가 실제로 차지하는 작은 ROI 만 변환한다.
        (예: 1280x720 전체 대신 200x40)
        """
        if not self.available:
            cv2.putText(
                image, text, (org[0], org[1] + size),
                cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, color, 1, cv2.LINE_AA,
            )
            return image

        Image, ImageDraw, _ = self._pil  # type: ignore[misc]
        img_h, img_w = image.shape[:2]
        tw, th = self.measure(text, size)

        x0, y0 = int(org[0]), int(org[1])
        # 안티에일리어싱 여유 2px
        x1 = min(img_w, x0 + tw + 2)
        y1 = min(img_h, y0 + th + 2)
        cx0, cy0 = max(0, x0), max(0, y0)
        if x1 <= cx0 or y1 <= cy0:
            return image

        roi = image[cy0:y1, cx0:x1]
        pil_img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        # org 를 ROI 기준 좌표로 변환 (음수 org 도 올바르게 잘린다)
        draw.text(
            (x0 - cx0, y0 - cy0), text,
            font=self._font(size), fill=(color[2], color[1], color[0]),
        )
        roi[:, :] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
        return image


_renderer: Optional[TextRenderer] = None


def get_text_renderer() -> TextRenderer:
    global _renderer
    if _renderer is None:
        _renderer = TextRenderer()
    return _renderer


# ------------------------------------------------------------
def state_color(state: RecognitionState) -> tuple[int, int, int]:
    return _STATE_COLOR.get(state, COLOR_UNKNOWN)


def draw_track_overlay(
    frame: np.ndarray,
    identity: TrackIdentity,
    bbox: np.ndarray,
) -> np.ndarray:
    """한 track 의 bbox + 라벨을 그린다.

    CONFIRMED:
        [ID 1] 유재석      <- 크게
        Track: 7           <- 작게
        Sim: 0.78
    CANDIDATE:
        Candidate
        Track: 7 / Sim: 0.55
    UNKNOWN:
        Unknown
        Track: 12
    """
    renderer = get_text_renderer()
    color = state_color(identity.state)

    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    thickness = 3 if identity.state == RecognitionState.CONFIRMED else 2
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

    # 라벨 구성 — Fixed ID 를 가장 크게
    box_w = max(1, x2 - x1)
    big_size = int(np.clip(box_w * 0.22, 16, 40))
    small_size = max(11, int(big_size * 0.55))

    if identity.state == RecognitionState.CONFIRMED and identity.target_id is not None:
        primary = f"[ID {identity.target_id}] {identity.name or ''}".strip()
        secondary = f"Track: {identity.track_id}   Sim: {identity.similarity:.2f}"
    elif identity.state == RecognitionState.CONFLICT:
        primary = "Conflict"
        secondary = f"Track: {identity.track_id}   Sim: {identity.similarity:.2f}"
    elif identity.state in (RecognitionState.CANDIDATE, RecognitionState.SUSPECT):
        primary = "Candidate"
        secondary = f"Track: {identity.track_id}   Sim: {identity.similarity:.2f}"
    else:
        primary = "Unknown"
        secondary = f"Track: {identity.track_id}"

    pw, ph = renderer.measure(primary, big_size)
    sw, sh = renderer.measure(secondary, small_size)
    pad = 6
    label_w = max(pw, sw) + pad * 2
    label_h = ph + sh + pad * 3

    ly = y1 - label_h
    if ly < 0:
        ly = min(y2 + 2, h - label_h - 1)
        ly = max(0, ly)
    lx = min(x1, max(0, w - label_w - 1))

    # 반투명 배경
    x_end = min(w, lx + label_w)
    y_end = min(h, ly + label_h)
    if x_end > lx and y_end > ly:
        roi = frame[ly:y_end, lx:x_end]
        bg = np.full_like(roi, (25, 25, 25))
        cv2.addWeighted(bg, 0.55, roi, 0.45, 0, roi)
        cv2.rectangle(frame, (lx, ly), (x_end - 1, y_end - 1), color, 1, cv2.LINE_AA)

    renderer.draw(frame, primary, (lx + pad, ly + pad), big_size, (245, 245, 245))
    renderer.draw(frame, secondary, (lx + pad, ly + pad * 2 + ph), small_size, color)
    return frame


def draw_hud(frame: np.ndarray, lines: list[str], color=(220, 220, 220)) -> np.ndarray:
    """좌상단에 성능/상태 정보를 표시."""
    renderer = get_text_renderer()
    size = 15
    pad = 8
    widths = [renderer.measure(t, size)[0] for t in lines] or [0]
    box_w = max(widths) + pad * 2
    box_h = len(lines) * (size + 6) + pad * 2

    h, w = frame.shape[:2]
    box_w = min(box_w, w - 1)
    box_h = min(box_h, h - 1)
    roi = frame[0:box_h, 0:box_w]
    bg = np.full_like(roi, (20, 20, 20))
    cv2.addWeighted(bg, 0.6, roi, 0.4, 0, roi)

    y = pad
    for line in lines:
        renderer.draw(frame, line, (pad, y), size, color)
        y += size + 6
    return frame
