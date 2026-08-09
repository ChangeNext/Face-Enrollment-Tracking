"""설정 로딩, 로깅, 경로, 타이밍 등 공통 유틸리티."""
from __future__ import annotations

import csv
import logging
import logging.handlers
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np
import yaml

# ------------------------------------------------------------
# 프로젝트 루트
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

_LOG_CONFIGURED = False


class ModelNotFoundError(FileNotFoundError):
    """모델 파일이 없을 때. 임의 모델로 대체하지 않고 명확히 실패시킨다."""


# ------------------------------------------------------------
# Config
# ------------------------------------------------------------
class Config:
    """dict 를 감싸서 'a.b.c' 형태의 dotted key 접근을 제공한다."""

    def __init__(self, data: dict, path: Optional[Path] = None):
        self._data = data
        self.path = path

    def get(self, key: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, key: str) -> Any:
        sentinel = object()
        value = self.get(key, sentinel)
        if value is sentinel:
            raise KeyError(
                f"config.yaml 에 '{key}' 항목이 없습니다. "
                f"(config 파일: {self.path})"
            )
        return value

    def section(self, key: str) -> dict:
        value = self.get(key, {})
        return value if isinstance(value, dict) else {}

    def resolve_path(self, key: str, default: Optional[str] = None) -> Path:
        """config 안의 상대경로를 프로젝트 루트 기준 절대경로로 바꾼다."""
        raw = self.get(key, default)
        if raw is None:
            raise KeyError(f"config.yaml 에 '{key}' 경로가 없습니다.")
        return resolve_path(raw)

    def as_dict(self) -> dict:
        return self._data

    def __repr__(self) -> str:  # pragma: no cover
        return f"Config(path={self.path})"


def resolve_path(raw: str | os.PathLike) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()


DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(path: str | os.PathLike | None = None) -> Config:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = resolve_path(cfg_path)
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"설정 파일을 찾을 수 없습니다: {cfg_path}\n"
            f"config/config.yaml 이 존재하는지 확인하세요."
        )
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config(data, cfg_path)


# ------------------------------------------------------------
# Model file check
# ------------------------------------------------------------
def require_model_file(path: str | os.PathLike, what: str, hint: str = "") -> Path:
    """모델 파일 존재를 강제한다.

    없으면 '어떤 파일이 왜 필요한지'를 명확히 알려주고 예외를 던진다.
    절대로 다른 모델로 몰래 대체하지 않는다.
    """
    p = resolve_path(path)
    if not p.exists():
        msg = (
            f"\n[모델 파일 없음] {what}\n"
            f"  필요한 파일 : {p}\n"
            f"  config 설정 : {path}\n"
        )
        if hint:
            msg += f"  다운로드 방법: {hint}\n"
        msg += "  (python scripts/download_models.py 로 일부 모델을 받을 수 있습니다)\n"
        raise ModelNotFoundError(msg)
    if p.stat().st_size < 1024:
        raise ModelNotFoundError(
            f"[모델 파일 손상] {what}: {p} 크기가 {p.stat().st_size} bytes 입니다. "
            f"다시 다운로드하세요."
        )
    return p


# ------------------------------------------------------------
# Logging
# ------------------------------------------------------------
def setup_logging(config: Optional[Config] = None, force: bool = False) -> logging.Logger:
    global _LOG_CONFIGURED
    root = logging.getLogger()
    if _LOG_CONFIGURED and not force:
        return root

    level_name = "INFO"
    log_file = "data/app.log"
    if config is not None:
        level_name = str(config.get("logging.level", "INFO")).upper()
        log_file = str(config.get("logging.file", "data/app.log"))

    level = getattr(logging, level_name, logging.INFO)
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s",
        datefmt="%H:%M:%S",
    )

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    stream.setLevel(level)
    root.addHandler(stream)

    try:
        lf = resolve_path(log_file)
        lf.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            lf, maxBytes=5 * 1024 * 1024, backupCount=2, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        fh.setLevel(level)
        root.addHandler(fh)
    except OSError as exc:  # 파일 로깅 실패해도 앱은 계속 동작해야 한다
        root.warning("로그 파일을 열 수 없습니다: %s", exc)

    # 서드파티 소음 억제
    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    _LOG_CONFIGURED = True
    return root


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


# ------------------------------------------------------------
# Timing
# ------------------------------------------------------------
class Timer:
    """with Timer() as t: ...  -> t.ms"""

    def __init__(self) -> None:
        self.ms = 0.0
        self._start = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.ms = (time.perf_counter() - self._start) * 1000.0


@contextmanager
def timed(sink: dict, key: str) -> Iterator[None]:
    """with timed(latency_dict, 'yolo_ms'): ..."""
    start = time.perf_counter()
    try:
        yield
    finally:
        sink[key] = (time.perf_counter() - start) * 1000.0


class EMA:
    """지수 이동 평균 — latency 표시가 튀지 않게 한다."""

    def __init__(self, alpha: float = 0.15, initial: float = 0.0):
        self.alpha = alpha
        self.value = initial
        self._initialized = initial != 0.0

    def update(self, x: float) -> float:
        if not self._initialized:
            self.value = x
            self._initialized = True
        else:
            self.value = self.alpha * x + (1.0 - self.alpha) * self.value
        return self.value


# ------------------------------------------------------------
# Embedding helpers
# ------------------------------------------------------------
EPS = 1e-10


def l2_normalize(vec: np.ndarray, eps: float = EPS) -> np.ndarray:
    """L2 정규화. 마지막 축 기준. float32 로 반환."""
    v = np.asarray(vec, dtype=np.float32)
    if v.ndim == 1:
        norm = float(np.linalg.norm(v))
        return (v / max(norm, eps)).astype(np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return (v / np.maximum(norm, eps)).astype(np.float32)


def is_finite_vector(vec: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(vec)))


def validate_embedding(vec: np.ndarray, dim: int = 512) -> np.ndarray:
    """shape / dtype / NaN·Inf / norm 을 모두 검증한 뒤 정규화하여 반환."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    if v.shape[0] != dim:
        raise ValueError(f"embedding 차원이 {v.shape[0]} 입니다. {dim} 이어야 합니다.")
    if not is_finite_vector(v):
        raise ValueError("embedding 에 NaN 또는 Inf 가 포함되어 있습니다.")
    norm = float(np.linalg.norm(v))
    if norm < EPS:
        raise ValueError("embedding norm 이 0 입니다.")
    return (v / norm).astype(np.float32)


# ------------------------------------------------------------
# Geometry helpers
# ------------------------------------------------------------
def clip_bbox(bbox, width: int, height: int) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 = max(0.0, min(x1, width - 1.0))
    y1 = max(0.0, min(y1, height - 1.0))
    x2 = max(0.0, min(x2, width - 1.0))
    y2 = max(0.0, min(y2, height - 1.0))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def expand_bbox(bbox, margin: float, width: int, height: int) -> np.ndarray:
    """bbox 를 margin 비율만큼 확대하고 프레임 안으로 clip."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w = x2 - x1
    h = y2 - y1
    dx = w * margin
    dy = h * margin
    return clip_bbox((x1 - dx, y1 - dy, x2 + dx, y2 + dy), width, height)


def crop_bbox(frame: np.ndarray, bbox) -> tuple[np.ndarray, tuple[int, int]]:
    """bbox 영역을 잘라서 (crop, (ox, oy)) 반환."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = clip_bbox(bbox, w, h)
    ix1, iy1 = int(np.floor(x1)), int(np.floor(y1))
    ix2, iy2 = int(np.ceil(x2)), int(np.ceil(y2))
    ix2 = max(ix2, ix1 + 1)
    iy2 = max(iy2, iy1 + 1)
    return frame[iy1:iy2, ix1:ix2].copy(), (ix1, iy1)


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a]
    bx1, by1, bx2, by2 = [float(v) for v in b]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ------------------------------------------------------------
# CSV event writer
# ------------------------------------------------------------
class CsvEventWriter:
    """Inference event 를 CSV 로 append."""

    def __init__(self, path: str | os.PathLike, header: list[str]):
        self.path = resolve_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = open(self.path, "a", newline="", encoding="utf-8-sig")
        self._writer = csv.writer(self._fh)
        if write_header:
            self._writer.writerow(header)
            self._fh.flush()

    def write(self, row: list) -> None:
        self._writer.writerow(row)

    def flush(self) -> None:
        try:
            self._fh.flush()
        except (ValueError, OSError):
            pass

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except (ValueError, OSError):
            pass


def ensure_dir(path: str | os.PathLike) -> Path:
    p = resolve_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def now_stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
