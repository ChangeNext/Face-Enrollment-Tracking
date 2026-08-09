"""YOLO face detector 를 ONNX 로 export 한다 (추론 속도 약 2배).

왜 필요한가
-----------
yolo26n 은 레이어가 305개인 작은 모델이라, RTX 4090 에서 GPU 연산 자체는 1.25ms 밖에
안 걸린다(CUDA Graph replay 로 측정). 그런데 PyTorch eager 로 돌리면 8.3ms 가 나온다.
차이인 7ms 는 전부 레이어별 **커널 실행(launch) 오버헤드** 다.

근거:
  - imgsz 를 640 -> 320 으로 줄여도 8.5ms 로 거의 동일 (연산량과 무관)
  - fp16 으로 바꿔도 동일
  - batch 를 1 -> 16 으로 키워도 8.3ms -> 10.8ms (일이 12배인데 시간은 1.3배)
  - GPU 사용률 37%, 클럭 1350MHz, 전력 34W (TDP 450W) — GPU 가 놀고 있다

즉 연산이 아니라 **호출 오버헤드**가 병목이므로, imgsz 를 줄이는 것으로는 해결되지 않는다.
ONNX Runtime 은 그래프를 융합해 커널 수를 크게 줄이므로 여기서 실질적인 이득이 나온다.

측정 결과 (RTX 4090, 1280x720 영상):
    PyTorch .pt  imgsz=640    16.4 ms
    PyTorch .pt  imgsz=480    14.1 ms
    ONNX+ORT     imgsz=640     8.7 ms   (1.9배)
    ONNX+ORT     imgsz=480     7.6 ms   (2.2배)
  검출 수와 5-point keypoint 는 동일하게 유지된다.

주의
----
dynamic=False 로 export 하므로 **입력 크기가 고정**된다.
export 할 때 쓴 imgsz 와 config.yaml 의 detection.imgsz 가 반드시 같아야 한다.

사용
----
    python scripts/export_onnx.py                 # imgsz=480 (기본)
    python scripts/export_onnx.py --imgsz 640
    python scripts/export_onnx.py --source models/yolo26n-face.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="models/yolo26n-face.pt",
                        help="원본 .pt weight")
    parser.add_argument("--imgsz", type=int, default=480,
                        help="export 할 입력 크기 (config 의 detection.imgsz 와 같아야 함)")
    parser.add_argument("--out", default=None,
                        help="출력 경로 (기본: models/<stem>_<imgsz>.onnx)")
    args = parser.parse_args()

    src = Path(args.source)
    if not src.is_absolute():
        src = PROJECT_ROOT / src
    if not src.exists():
        print(f"[오류] 원본 weight 가 없습니다: {src}")
        print("  python scripts/download_models.py --only yolo 로 받으세요.")
        return 2

    out = Path(args.out) if args.out else PROJECT_ROOT / "models" / f"{src.stem}_{args.imgsz}.onnx"
    if not out.is_absolute():
        out = PROJECT_ROOT / out

    if out.exists():
        print(f"이미 존재합니다: {out}")
        print("  다시 만들려면 파일을 지우고 실행하세요.")
        return 0

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[오류] ultralytics 가 설치되어 있지 않습니다.")
        return 2

    print(f"원본 : {src}")
    print(f"출력 : {out}")
    print(f"imgsz: {args.imgsz} (고정 크기)")
    print("\nexport 중... (수십 초 걸릴 수 있습니다)")

    try:
        exported = YOLO(str(src)).export(
            format="onnx",
            imgsz=args.imgsz,
            simplify=True,
            dynamic=False,   # 고정 크기 = 더 빠름. 대신 imgsz 를 바꾸려면 재export 필요
            device=0,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"\n[실패] {type(exc).__name__}: {exc}")
        print("  onnx / onnxslim 패키지가 필요할 수 있습니다:")
        print("      pip install onnx onnxslim")
        return 1

    Path(exported).replace(out)
    size_mb = out.stat().st_size / 1e6
    print(f"\n완료: {out} ({size_mb:.1f} MB)")
    print("\nconfig/config.yaml 을 다음과 같이 맞추세요:")
    print(f"    models:")
    print(f"      face_detector: models/{out.name}")
    print(f"    detection:")
    print(f"      imgsz: {args.imgsz}")
    print("\n확인: python main.py --check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
