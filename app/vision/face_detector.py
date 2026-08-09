"""YOLO26 face detector (ultralytics).

핵심 설계:
  - 시작 시 모델이 5-point landmark(keypoint)를 출력하는지 *실제로 검사*한다.
    "yolo26n-face.pt 는 landmark 를 낸다" 고 코드에서 가정하지 않는다.
  - landmark 가 있으면 FaceDetection.landmarks 에 담아 그대로 쓰고,
    없으면 None 으로 두고 LandmarkProvider 가 YuNet fallback 을 돌린다.
  - detect() : 단순 검출 (Enrollment 용)
    track()  : ByteTrack 붙은 추적 (Inference 용)
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from app.common.types import FaceDetection
from app.common.utils import (
    Config,
    ModelNotFoundError,
    get_logger,
    require_model_file,
    resolve_path,
)

logger = get_logger(__name__)

_YOLO_DOWNLOAD_HINT = (
    "YOLO26 face 모델은 자동 다운로드되지 않습니다. "
    "yolo26n-face.pt 를 직접 구해서 models/ 에 넣으세요. "
    "(대체로 YOLO 계열 face 모델이면 동작합니다: yolov8n-face.pt 등)"
)


class FaceDetector:
    """ultralytics YOLO 기반 얼굴 검출기 + ByteTrack 추적기."""

    def __init__(self, config: Config):
        self.config = config
        model_path_raw = config.get("models.face_detector", "models/yolo26n-face.pt")
        self.model_path = require_model_file(
            model_path_raw, "YOLO26 Face Detector", _YOLO_DOWNLOAD_HINT
        )

        det = config.section("detection")
        self.conf = float(det.get("conf", 0.40))
        self.iou = float(det.get("iou", 0.45))
        self.imgsz = int(det.get("imgsz", 640))

        self.device = self._resolve_device(str(config.get("runtime.yolo_device", "auto")))
        self.tracker_cfg = str(config.get("tracking.tracker", "config/bytetrack_face.yaml"))

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "ultralytics 가 설치되어 있지 않습니다. pip install ultralytics"
            ) from exc

        # .onnx / .engine 은 task 를 파일에서 추론할 수 없으므로 명시해야 한다.
        # (face 모델은 5-point keypoint 를 내므로 pose task)
        self.is_exported = self.model_path.suffix.lower() in (".onnx", ".engine")
        logger.info("YOLO 모델 로딩: %s (device=%s)", self.model_path, self.device)
        if self.is_exported:
            self.model = YOLO(str(self.model_path), task="pose")
        else:
            self.model = YOLO(str(self.model_path))

        # ---- capability 검사 ----
        self.has_landmarks: bool = False
        self.num_keypoints: int = 0
        self._probe_capabilities()

    # ------------------------------------------------------------
    @staticmethod
    def _resolve_device(raw: str) -> str:
        raw = (raw or "auto").strip().lower()
        if raw != "auto":
            return raw
        try:
            import torch

            if torch.cuda.is_available():
                return "0"
        except ImportError:
            pass
        return "cpu"

    def _probe_capabilities(self) -> None:
        """더미 이미지 1장을 흘려서 모델 출력 형태를 실제로 확인한다."""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        try:
            results = self.model.predict(
                dummy, imgsz=self.imgsz, conf=0.99, verbose=False, device=self.device
            )
        except Exception as exc:  # noqa: BLE001 - 모델/디바이스 문제를 그대로 알린다
            raise RuntimeError(
                f"YOLO 모델을 실행할 수 없습니다: {self.model_path}\n  원인: {exc}"
            ) from exc

        task = getattr(self.model, "task", "unknown")
        res = results[0] if results else None
        kp = getattr(res, "keypoints", None) if res is not None else None

        # keypoints 속성이 존재하고 shape 정보를 얻을 수 있으면 landmark 모델
        if kp is not None:
            try:
                shape = tuple(kp.data.shape)     # (N, K, 2 or 3)
                self.num_keypoints = int(shape[1]) if len(shape) >= 2 else 0
            except (AttributeError, IndexError):
                self.num_keypoints = 0
            # kpt_shape 메타가 있으면 그쪽이 더 신뢰할 만하다
            kpt_shape = getattr(self.model.model, "kpt_shape", None)
            if kpt_shape is not None:
                try:
                    self.num_keypoints = int(kpt_shape[0])
                except (TypeError, IndexError, ValueError):
                    pass
            self.has_landmarks = self.num_keypoints == 5

        logger.info(
            "YOLO capability: task=%s, keypoints=%d, 5-point landmark 지원=%s",
            task,
            self.num_keypoints,
            self.has_landmarks,
        )
        self._check_exported_imgsz()
        if not self.has_landmarks:
            logger.info(
                "  -> detector 가 5-point landmark 를 제공하지 않습니다. "
                "YuNet fallback 을 사용합니다."
            )

    # ------------------------------------------------------------
    def _check_exported_imgsz(self) -> None:
        """export 된 모델(.onnx/.engine)은 입력 크기가 고정이다.

        config 의 detection.imgsz 와 export 시 imgsz 가 다르면
        조용히 잘못된 크기로 추론하거나 실패하므로 시작 시 잡아준다.
        """
        if not self.is_exported:
            return
        backend = getattr(getattr(self.model, "predictor", None), "model", None)
        exported = getattr(backend, "imgsz", None)
        if not exported:
            meta = getattr(backend, "metadata", None) or {}
            exported = meta.get("imgsz")
        if not exported:
            logger.info(
                "export 모델의 입력 크기를 확인하지 못했습니다. "
                "config 의 detection.imgsz(%d) 가 export 시 값과 같은지 직접 확인하세요.",
                self.imgsz,
            )
            return

        size = exported[0] if isinstance(exported, (list, tuple)) else exported
        try:
            size = int(size)
        except (TypeError, ValueError):
            return

        if size != self.imgsz:
            logger.warning(
                "[크기 불일치] export 모델은 imgsz=%d 로 만들어졌는데 "
                "config 의 detection.imgsz 는 %d 입니다.\n"
                "  %s 로 재export 하거나 config 를 %d 로 맞추세요.\n"
                "      python scripts/export_onnx.py --imgsz %d",
                size, self.imgsz, self.model_path.name, size, self.imgsz,
            )
        else:
            logger.info("export 모델 입력 크기 확인: imgsz=%d (config 와 일치)", size)

    def detect(self, frame: np.ndarray) -> list[FaceDetection]:
        """단일 프레임 얼굴 검출 (tracking 없음)."""
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
            device=self.device,
        )
        return self._parse(results)

    def track(self, frame: np.ndarray, persist: bool = True) -> list[FaceDetection]:
        """ByteTrack 을 붙인 추적. track_id 가 채워진 FaceDetection 을 반환.

        persist=True 로 프레임 간 tracker 상태를 유지한다.
        """
        tracker_path = resolve_path(self.tracker_cfg)
        if not tracker_path.exists():
            raise ModelNotFoundError(
                f"[설정 파일 없음] ByteTrack 설정: {tracker_path}\n"
                f"  config/bytetrack_face.yaml 이 존재하는지 확인하세요."
            )
        results = self.model.track(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            persist=persist,
            tracker=str(tracker_path),
            verbose=False,
            device=self.device,
        )
        return self._parse(results)

    def reset_tracker(self) -> None:
        """새 영상을 시작할 때 tracker 내부 상태를 초기화한다."""
        try:
            predictor = getattr(self.model, "predictor", None)
            if predictor is not None and hasattr(predictor, "trackers"):
                for tr in predictor.trackers:
                    if hasattr(tr, "reset"):
                        tr.reset()
                    else:  # 구버전 호환
                        tr.tracked_stracks, tr.lost_stracks, tr.removed_stracks = [], [], []
                        tr.frame_id = 0
                logger.info("ByteTrack 상태를 초기화했습니다.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("tracker 초기화 실패 (무시하고 진행): %s", exc)

    # ------------------------------------------------------------
    def _parse(self, results) -> list[FaceDetection]:
        detections: list[FaceDetection] = []
        if not results:
            return detections
        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = boxes.conf.cpu().numpy().astype(np.float32)
        ids = None
        if getattr(boxes, "id", None) is not None:
            ids = boxes.id.cpu().numpy().astype(int)

        kp_arr = None
        if self.has_landmarks:
            kp = getattr(res, "keypoints", None)
            if kp is not None and kp.data is not None and len(kp.data) == len(xyxy):
                kp_arr = kp.data.cpu().numpy().astype(np.float32)   # (N,5,2|3)

        for i in range(len(xyxy)):
            landmarks = None
            if kp_arr is not None:
                pts = kp_arr[i][:, :2]
                if pts.shape[0] == 5 and np.all(np.isfinite(pts)) and float(pts.sum()) != 0.0:
                    landmarks = self._to_standard_order(pts)
            detections.append(
                FaceDetection(
                    bbox=xyxy[i],
                    confidence=float(confs[i]),
                    landmarks=landmarks,
                    track_id=int(ids[i]) if ids is not None else None,
                )
            )
        return detections

    @staticmethod
    def _to_standard_order(pts: np.ndarray) -> np.ndarray:
        """detector keypoint 순서를 내부 표준 순서로 변환.

        YOLO face 계열(yolov5-face / yolov8-face / yolo26-face)은 관례적으로
            [left_eye, right_eye, nose, left_mouth, right_mouth]
        순서를 사용하며 이는 내부 표준과 동일하다.

        다만 학습 데이터에 따라 좌/우가 뒤집힌 weight 가 존재하므로,
        x 좌표로 좌우를 한 번 더 보정한다. (nose 는 항상 index 2)
        """
        out = np.asarray(pts, dtype=np.float32).copy()
        # 눈: x 가 작은 쪽이 left_eye
        if out[0, 0] > out[1, 0]:
            out[[0, 1]] = out[[1, 0]]
        # 입: x 가 작은 쪽이 left_mouth
        if out[3, 0] > out[4, 0]:
            out[[3, 4]] = out[[4, 3]]
        return out

    # ------------------------------------------------------------
    @staticmethod
    def largest_face(detections: list[FaceDetection]) -> Optional[FaceDetection]:
        if not detections:
            return None
        return max(detections, key=lambda d: d.area)

    def describe(self) -> str:
        return (
            f"YOLO({self.model_path.name}) device={self.device} "
            f"imgsz={self.imgsz} conf={self.conf} landmarks={self.has_landmarks}"
        )
