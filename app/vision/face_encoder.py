"""Face recognition encoder (ONNX Runtime).

기본: InsightFace ArcFace ResNet50 @ WebFace600K (w600k_r50.onnx) -> 512-D
옵션: MobileFaceNet @ WebFace600K (w600k_mbf.onnx) -> 512-D

전처리 규약 (InsightFace ArcFace recognition 모델 공통):
  - 입력은 5-point landmark 로 ArcFace 112x112 template 에 정렬된 얼굴
  - 색공간: **RGB** (OpenCV 는 BGR 이므로 반드시 변환한다)
  - 정규화: (pixel - 127.5) / 127.5   -> 대략 [-1, 1]
  - 레이아웃: NCHW, float32
  - 출력: (1, 512) — 정규화되어 있지 않으므로 우리가 직접 L2 normalize 한다

  근거: insightface/python-package .../model_zoo/arcface_onnx.py 의
        input_mean=127.5, input_std=127.5, cv2.dnn.blobFromImages(..., swapRB=True)
  실제 모델의 input/output shape 는 시작 시 로그로 출력해 확인한다.
"""
from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from app.common.utils import (
    Config,
    get_logger,
    require_model_file,
    validate_embedding,
)

logger = get_logger(__name__)

_ARCFACE_HINT = (
    "InsightFace 'buffalo_l' 패키지 안의 w600k_r50.onnx 를 사용합니다. "
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip "
    "를 받아 압축을 풀고 w600k_r50.onnx 를 models/ 에 복사하세요. "
    "(python scripts/download_models.py 로 자동 다운로드 가능)"
)


_dll_dirs_registered = False


def _register_cuda_dll_dirs() -> None:
    """Windows 에서 onnxruntime 이 CUDA/cuDNN DLL 을 찾을 수 있게 경로를 등록한다.

    PyTorch(cu12x) 휠은 cublas64_12.dll / cudnn64_9.dll 등을 torch/lib 에 함께 설치한다.
    onnxruntime-gpu 는 기본적으로 이 경로를 보지 않으므로 명시적으로 추가해 준다.
    (등록하지 않으면 CUDAExecutionProvider 생성이 조용히 실패하고 CPU 로 떨어진다)

    !! 주의 !!
    onnxruntime-gpu 의 CUDA major 버전과 torch 의 CUDA major 버전이 일치해야 한다.
        onnxruntime-gpu 1.22.x  -> CUDA 12 + cuDNN 9   (torch cu12x 와 호환)
        onnxruntime-gpu 1.23+   -> CUDA 13 이 필요할 수 있음
    맞지 않으면 아래 등록을 해도 CPU 로 fallback 된다 (동작은 하지만 느려진다).
    """
    global _dll_dirs_registered
    if _dll_dirs_registered or sys.platform != "win32":
        return
    _dll_dirs_registered = True

    candidates: list[Path] = []
    try:
        import torch

        candidates.append(Path(torch.__file__).parent / "lib")
    except ImportError:
        pass

    # pip 로 설치한 nvidia-* 패키지들도 후보에 넣는다
    for site_dir in sys.path:
        nvidia = Path(site_dir) / "nvidia"
        if nvidia.is_dir():
            candidates.extend(p for p in nvidia.glob("*/bin") if p.is_dir())

    for path in candidates:
        if not path.is_dir():
            continue
        try:
            os.add_dll_directory(str(path))
            logger.debug("CUDA DLL 경로 등록: %s", path)
        except (OSError, AttributeError) as exc:
            logger.debug("DLL 경로 등록 실패 %s: %s", path, exc)


class FaceEncoder(ABC):
    """모든 encoder 가 따라야 하는 인터페이스."""

    embedding_dim: int = 512

    @abstractmethod
    def encode(self, aligned_face: np.ndarray) -> np.ndarray:
        """aligned 112x112 BGR 얼굴 -> (512,) float32 L2-normalized embedding."""

    @abstractmethod
    def encode_batch(self, aligned_faces: list[np.ndarray]) -> np.ndarray:
        """(N,512) float32 L2-normalized."""

    @property
    def provider(self) -> str:
        return "unknown"


class OnnxArcFaceEncoder(FaceEncoder):
    """ONNX Runtime 기반 ArcFace 계열 encoder (R50 / MobileFaceNet 공용)."""

    INPUT_MEAN = 127.5
    INPUT_STD = 127.5

    def __init__(self, model_path: str | Path, config: Config, label: str = "ArcFace"):
        self.label = label
        self.model_path = require_model_file(model_path, f"{label} encoder", _ARCFACE_HINT)

        if bool(config.get("runtime.prefer_cuda", True)):
            _register_cuda_dll_dirs()

        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "onnxruntime 이 설치되어 있지 않습니다. "
                "pip install onnxruntime-gpu (또는 onnxruntime)"
            ) from exc

        self._ort = ort
        available = ort.get_available_providers()
        logger.info("ONNX Runtime available providers: %s", available)

        prefer_cuda = bool(config.get("runtime.prefer_cuda", True))
        providers: list = []
        if prefer_cuda and "CUDAExecutionProvider" in available:
            providers.append(("CUDAExecutionProvider", {"device_id": 0}))
        providers.append("CPUExecutionProvider")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3

        try:
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=so, providers=providers
            )
        except Exception as exc:  # noqa: BLE001 - CUDA 초기화 실패 시 CPU 재시도
            logger.warning("요청한 provider 로 세션 생성 실패(%s). CPU 로 재시도합니다.", exc)
            self.session = ort.InferenceSession(
                str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
            )

        self.active_providers = self.session.get_providers()
        logger.info(
            "[%s] 실제 사용 Provider: %s  <-- %s",
            label,
            self.active_providers,
            "GPU 가속" if "CUDAExecutionProvider" in self.active_providers else "CPU 실행",
        )

        # ---- 실제 input/output shape 확인 및 로그 ----
        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        self.output_name = out.name
        self.input_shape = list(inp.shape)
        self.output_shape = list(out.shape)
        logger.info(
            "[%s] input: name=%s shape=%s type=%s",
            label, inp.name, inp.shape, inp.type,
        )
        logger.info(
            "[%s] output: name=%s shape=%s type=%s",
            label, out.name, out.shape, out.type,
        )

        # 입력 해상도 추론 (NCHW 가정, 동적 축이면 112 로 가정)
        h = self.input_shape[2] if len(self.input_shape) == 4 else 112
        w = self.input_shape[3] if len(self.input_shape) == 4 else 112
        self.input_size = (
            int(w) if isinstance(w, int) else 112,
            int(h) if isinstance(h, int) else 112,
        )

        dim = self.output_shape[-1] if self.output_shape else 512
        self.embedding_dim = int(dim) if isinstance(dim, int) else 512
        if self.embedding_dim != 512:
            logger.warning(
                "[%s] embedding 차원이 %d 입니다. PoC 는 512-D 를 가정합니다.",
                label, self.embedding_dim,
            )

        self._warmup()

    # ------------------------------------------------------------
    def _warmup(self) -> None:
        dummy = np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
        try:
            self.encode(dummy)
            logger.info("[%s] warmup 완료", self.label)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"[{self.label}] 모델 warmup 실패: {exc}") from exc

    # ------------------------------------------------------------
    def _preprocess(self, faces: list[np.ndarray]) -> np.ndarray:
        """BGR uint8 (H,W,3) 리스트 -> NCHW float32 blob.

        cv2.dnn.blobFromImages(swapRB=True) 로 BGR->RGB 변환까지 한 번에 처리한다.
        scalefactor = 1/127.5, mean = (127.5,127.5,127.5)
          => (pixel_RGB - 127.5) / 127.5
        """
        prepared = []
        for f in faces:
            if f is None or f.size == 0:
                raise ValueError("빈 얼굴 이미지가 encoder 에 전달되었습니다.")
            img = f
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.shape[1] != self.input_size[0] or img.shape[0] != self.input_size[1]:
                img = cv2.resize(img, self.input_size, interpolation=cv2.INTER_LINEAR)
            prepared.append(img)

        blob = cv2.dnn.blobFromImages(
            prepared,
            scalefactor=1.0 / self.INPUT_STD,
            size=self.input_size,
            mean=(self.INPUT_MEAN, self.INPUT_MEAN, self.INPUT_MEAN),
            swapRB=True,      # BGR -> RGB
            crop=False,
        )
        return blob.astype(np.float32)

    # ------------------------------------------------------------
    def encode(self, aligned_face: np.ndarray) -> np.ndarray:
        return self.encode_batch([aligned_face])[0]

    def encode_batch(self, aligned_faces: list[np.ndarray]) -> np.ndarray:
        if not aligned_faces:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        blob = self._preprocess(aligned_faces)
        outputs = self.session.run([self.output_name], {self.input_name: blob})
        emb = np.asarray(outputs[0], dtype=np.float32).reshape(len(aligned_faces), -1)

        if emb.shape[1] != self.embedding_dim:
            raise ValueError(
                f"encoder 출력 차원이 {emb.shape[1]} 입니다. "
                f"{self.embedding_dim} 을 기대했습니다."
            )

        # NaN / Inf 검사 후 L2 normalize
        result = np.empty_like(emb)
        for i in range(emb.shape[0]):
            result[i] = validate_embedding(emb[i], self.embedding_dim)
        return result

    @property
    def provider(self) -> str:
        return self.active_providers[0] if self.active_providers else "unknown"

    def describe(self) -> str:
        return (
            f"{self.label}({self.model_path.name}) provider={self.provider} "
            f"input={self.input_size} dim={self.embedding_dim}"
        )


# ------------------------------------------------------------
def build_encoder(config: Config) -> FaceEncoder:
    """config 의 models.encoder_type 에 따라 encoder 를 생성한다.

    'arcface_r50'   (기본, PoC 기본값)
    'mobilefacenet' (light mode)
    """
    encoder_type = str(config.get("models.encoder_type", "arcface_r50")).lower()

    if encoder_type in ("mobilefacenet", "mbf", "light"):
        path = config.get("models.face_encoder_light", "models/w600k_mbf.onnx")
        return OnnxArcFaceEncoder(path, config, label="MobileFaceNet-W600K")

    if encoder_type not in ("arcface_r50", "r50", "default"):
        logger.warning(
            "알 수 없는 encoder_type='%s'. arcface_r50 으로 진행합니다.", encoder_type
        )

    path = config.get("models.face_encoder", "models/w600k_r50.onnx")
    return OnnxArcFaceEncoder(path, config, label="ArcFace-R50-W600K")
