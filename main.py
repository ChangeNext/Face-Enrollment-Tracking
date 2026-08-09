"""Face Recognition PoC — 진입점.

실행:
    conda activate vision_poc
    python main.py
    python main.py --config config/config.yaml
    python main.py --check            # 모델/런타임 점검만 하고 종료
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 프로젝트 루트를 import 경로에 넣는다 (어디서 실행하든 동작하도록)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.common.utils import (  # noqa: E402
    ModelNotFoundError,
    get_logger,
    load_config,
    resolve_path,
    setup_logging,
)

logger = get_logger("main")


def check_detector_capability(config) -> None:
    """detector 가 5-point landmark 를 직접 출력하는지 확인한다.

    face weight 를 교체했을 때 가장 먼저 확인해야 할 항목이다.
    landmark 를 출력하지 않는 bbox-only 모델이면 YuNet fallback 이 돌아가는데,
    이게 얼굴당 약 +9.5ms 로 Recognition 비용을 5배 가까이 올린다.
    """
    print("\n  Face detector capability")
    try:
        from app.vision.face_detector import FaceDetector

        detector = FaceDetector(config)
    except Exception as exc:  # noqa: BLE001 - 점검 단계에서는 원인만 알려준다
        print(f"    [X] detector 를 로딩할 수 없습니다: {exc}")
        return

    print(f"    model    : {detector.model_path.name}  (device={detector.device})")
    print(f"    task     : {getattr(detector.model, 'task', 'unknown')}")
    print(f"    keypoints: {detector.num_keypoints}")
    if detector.has_landmarks:
        print("    -> 5-point landmark 직접 출력 O   (landmark 비용 ~0ms, 권장)")
    else:
        print("    -> 5-point landmark 출력 X        (YuNet fallback 사용)")
        print("       주의: YuNet fallback 은 얼굴당 약 +9.5ms 가 추가됩니다.")
        print("       (얼굴 1개당 Recognition 2.3ms -> 11.8ms, 약 5배)")
        print("       가능하면 landmark 를 출력하는 face weight 를 쓰세요.")


def check_environment(config) -> int:
    """모델 파일과 런타임(Provider) 상태를 점검한다."""
    print("=" * 60)
    print(" 환경 점검")
    print("=" * 60)

    ok = True

    # ---- 모델 파일 ----
    models = {
        "YOLO26 Face detector": config.get("models.face_detector"),
        "Face encoder (ArcFace)": config.get("models.face_encoder"),
        "YuNet landmark fallback": config.get("models.landmark_fallback"),
    }
    for label, raw in models.items():
        path = resolve_path(raw) if raw else None
        exists = path is not None and path.exists()
        size = f"{path.stat().st_size / 1e6:.1f} MB" if exists else "없음"
        print(f"  [{'O' if exists else 'X'}] {label:26s} {raw}  ({size})")
        if not exists:
            ok = False

    # ---- ONNX Runtime ----
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
        print(f"\n  ONNX Runtime {ort.__version__}")
        print(f"    available providers : {providers}")
        print(
            "    -> "
            + (
                "CUDAExecutionProvider 사용 가능 (GPU)"
                if "CUDAExecutionProvider" in providers
                else "CPUExecutionProvider 만 사용 가능 (CPU)"
            )
        )
    except ImportError:
        print("\n  [X] onnxruntime 이 설치되어 있지 않습니다.")
        ok = False

    # ---- PyTorch (YOLO) ----
    try:
        import torch

        cuda = torch.cuda.is_available()
        print(f"\n  PyTorch {torch.__version__}")
        print(f"    CUDA available : {cuda}")
        if cuda:
            print(f"    device         : {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("\n  [X] torch 가 설치되어 있지 않습니다 (ultralytics 에 필요).")
        ok = False

    # ---- OpenCV ----
    try:
        import cv2

        print(f"\n  OpenCV {cv2.__version__}")
        print(f"    FaceDetectorYN (YuNet) : {hasattr(cv2, 'FaceDetectorYN')}")
    except ImportError:
        print("\n  [X] opencv 가 설치되어 있지 않습니다.")
        ok = False

    # ---- detector capability (모델 파일이 다 있을 때만) ----
    if ok:
        check_detector_capability(config)

    print()
    if ok:
        print("  모든 필수 파일과 런타임이 준비되었습니다.")
    else:
        print("  준비되지 않은 항목이 있습니다. README.md 의 '모델 파일' 절을 확인하세요.")
        print("  일부 모델은 다음 명령으로 받을 수 있습니다:")
        print("      python scripts/download_models.py")
    print("=" * 60)
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Face Recognition PoC")
    parser.add_argument(
        "--config", default="config/config.yaml", help="설정 파일 경로"
    )
    parser.add_argument(
        "--check", action="store_true", help="모델/런타임 점검만 수행하고 종료"
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except FileNotFoundError as exc:
        print(f"[오류] {exc}", file=sys.stderr)
        return 2

    setup_logging(config)

    if args.check:
        return check_environment(config)

    from PySide6.QtWidgets import QApplication, QMessageBox

    from app.ui.main_window import MainWindow, apply_theme

    app = QApplication(sys.argv)
    app.setApplicationName("Face Recognition PoC")
    apply_theme(app, str(config.get("ui.theme", "dark")))

    try:
        window = MainWindow(config)
    except ModelNotFoundError as exc:
        QMessageBox.critical(None, "모델 파일 없음", str(exc))
        print(str(exc), file=sys.stderr)
        return 3
    except Exception as exc:  # noqa: BLE001
        logger.exception("애플리케이션 시작 실패")
        QMessageBox.critical(None, "시작 실패", str(exc))
        return 4

    window.show()
    logger.info("애플리케이션 시작")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
