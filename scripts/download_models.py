"""공개된 모델 파일을 models/ 로 내려받는다.

받는 것:
    - yolo26n-face.pt                   (akanametov/yolo-face 릴리스)
    - w600k_r50.onnx                    (InsightFace buffalo_l 패키지 안)
    - face_detection_yunet_2026may.onnx (OpenCV Zoo, Git LFS)

사용:
    python scripts/download_models.py
    python scripts/download_models.py --only yunet
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"

BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)
# opencv_zoo 의 onnx 는 Git LFS 로 저장되어 있다.
# raw.githubusercontent.com 은 LFS 포인터(약 130 bytes)를 돌려주므로
# 반드시 media.githubusercontent.com/media/... 를 써야 실제 바이너리를 받는다.
YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
    "face_detection_yunet/face_detection_yunet_2026may.onnx"
)
YOLO_FACE_URL = (
    "https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolo26n-face.pt"
)

# config.yaml 이 참조하는 파일명
YUNET_TARGET = "face_detection_yunet_2026may.onnx"
YOLO_TARGET = "yolo26n-face.pt"

MIN_BYTES = 50 * 1024   # LFS 포인터/에러 페이지를 걸러내기 위한 최소 크기


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    if total_size <= 0:
        return
    done = min(100, int(block_num * block_size * 100 / total_size))
    sys.stdout.write(f"\r    {done:3d}%  ({total_size / 1e6:.1f} MB)")
    sys.stdout.flush()


def download(url: str, dest: Path, min_bytes: int = MIN_BYTES) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  다운로드: {url}")
    try:
        urllib.request.urlretrieve(url, dest, reporthook=_progress)
        print()
    except Exception as exc:  # noqa: BLE001
        print(f"\n  [실패] {exc}")
        return False

    size = dest.stat().st_size
    if size < min_bytes:
        # Git LFS 포인터 파일이거나 에러 페이지를 받은 경우
        head = dest.read_bytes()[:64]
        print(f"  [실패] 받은 파일이 너무 작습니다 ({size} bytes). 내용: {head!r}")
        dest.unlink(missing_ok=True)
        return False
    return True


def fetch_yunet() -> bool:
    target = MODELS_DIR / YUNET_TARGET
    print("\n[YuNet 5-point landmark 모델]")
    if target.exists() and target.stat().st_size >= MIN_BYTES:
        print(f"  이미 존재: {target.name} ({target.stat().st_size / 1e3:.0f} KB)")
        return True
    tmp = MODELS_DIR / "_yunet_tmp.onnx"
    if not download(YUNET_URL, tmp):
        return False
    tmp.replace(target)
    print(f"  저장: {target} ({target.stat().st_size / 1e3:.0f} KB)")
    return True


def fetch_yolo_face() -> bool:
    target = MODELS_DIR / YOLO_TARGET
    print("\n[YOLO26 face detector]")
    if target.exists() and target.stat().st_size >= MIN_BYTES:
        print(f"  이미 존재: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
        return True
    tmp = MODELS_DIR / "_yolo_tmp.pt"
    if not download(YOLO_FACE_URL, tmp):
        print(
            "\n  자동 다운로드에 실패했습니다.\n"
            f"  {YOLO_FACE_URL}\n"
            f"  위 파일을 직접 받아 models/{YOLO_TARGET} 로 저장하세요.\n"
            "  파일명이 다르면 config.yaml 의 models.face_detector 를 수정하면 됩니다.\n"
            "  (YOLOv8/v11/v12/26 계열 face weight 면 그대로 동작합니다)"
        )
        return False
    tmp.replace(target)
    print(f"  저장: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return True


def fetch_arcface() -> bool:
    target = MODELS_DIR / "w600k_r50.onnx"
    print("\n[ArcFace R50 @ WebFace600K encoder]")
    if target.exists() and target.stat().st_size >= MIN_BYTES:
        print(f"  이미 존재: {target.name} ({target.stat().st_size / 1e6:.1f} MB)")
        return True
    with tempfile.TemporaryDirectory() as tmpdir:
        zip_path = Path(tmpdir) / "buffalo_l.zip"
        if not download(BUFFALO_L_URL, zip_path):
            return False
        print("  압축 해제 중...")
        try:
            with zipfile.ZipFile(zip_path) as zf:
                members = [n for n in zf.namelist() if n.endswith("w600k_r50.onnx")]
                if not members:
                    print("  [실패] zip 안에서 w600k_r50.onnx 를 찾지 못했습니다.")
                    return False
                with zf.open(members[0]) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        except zipfile.BadZipFile as exc:
            print(f"  [실패] 잘못된 zip 파일: {exc}")
            return False
    print(f"  저장: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only", choices=["yunet", "arcface", "yolo"], help="특정 항목만 처리"
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"models 디렉터리: {MODELS_DIR}")

    results = {}
    if args.only in (None, "yolo"):
        results["yolo"] = fetch_yolo_face()
    if args.only in (None, "arcface"):
        results["arcface"] = fetch_arcface()
    if args.only in (None, "yunet"):
        results["yunet"] = fetch_yunet()

    print("\n" + "=" * 56)
    for key, ok in results.items():
        print(f"  {key:10s} : {'준비됨' if ok else '준비 필요'}")
    print("=" * 56)
    print("\n점검: python main.py --check")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
