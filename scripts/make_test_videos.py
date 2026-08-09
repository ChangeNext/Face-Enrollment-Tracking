"""PoC 검증용 합성 테스트 영상 생성기.

실제 촬영 영상이 없어도 Acceptance Test 를 돌려볼 수 있도록,
얼굴 사진 1장에서 다음 영상을 만들어 낸다.

  enroll_<name>.mp4    등록용. 왼쪽 -> 정면 -> 오른쪽 으로 고개를 돌리는 것을 모사.
  reappear.mp4         핵심 시나리오. A 등장 -> 화면 이탈 -> 재등장.
  two_people.mp4       A 와 B 동시 등장.
  unknown.mp4          Gallery 에 없는 사람.

주의:
  이것은 어디까지나 파이프라인 배선을 검증하기 위한 합성 영상이다.
  threshold 튜닝은 반드시 실제 촬영 영상으로 해야 한다.

사용:
    python scripts/make_test_videos.py --source path/to/group_photo.jpg
    python scripts/make_test_videos.py --source photo.jpg --out data/test_videos
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.common.utils import load_config  # noqa: E402
from app.vision.face_detector import FaceDetector  # noqa: E402

W, H = 1280, 720
FPS = 30


# ------------------------------------------------------------
def make_background(rng: np.random.Generator) -> np.ndarray:
    """평평한 단색이 아닌, 약간의 질감이 있는 배경."""
    bg = np.full((H, W, 3), 58, dtype=np.uint8)
    noise = rng.normal(0, 6, (H, W, 3))
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    for x in range(0, W, 160):
        cv2.line(bg, (x, 0), (x, H), (68, 68, 70), 1)
    for y in range(0, H, 160):
        cv2.line(bg, (0, y), (W, y), (68, 68, 70), 1)
    return bg


def yaw_warp(patch: np.ndarray, yaw: float, nose_xy: tuple[float, float] | None = None) -> np.ndarray:
    """고개 좌우 회전(yaw)을 흉내내는 warp.

    yaw: -1(왼쪽) ~ 0(정면) ~ +1(오른쪽).  |yaw|=1 이 대략 35도 정도에 해당한다.

    단순 perspective 압축만 쓰면 안 된다.
    수평 압축은 얼굴 전체를 균일하게 줄이므로 코가 여전히 눈/입 중심선 위에 남고,
    결과적으로 yaw_proxy 가 0 근처를 벗어나지 못한다 (실제 회전이 아니다).

    그래서 두 가지를 합성한다.
      1) 원통(cylinder) 모델 회전
         얼굴을 반지름 R 의 반원통으로 보고 θ 만큼 돌린다.
         출력 u 에 대응하는 입력은  u_in = R*sin(asin(u_out/R) - θ)
         -> 얼굴 윤곽이 한쪽으로 몰리고 반대쪽이 압축된다.
      2) 코 돌출 보정
         실제 얼굴에서 코는 눈/뺨보다 카메라 쪽으로 튀어나와 있어
         고개를 돌리면 코가 눈-입 중심선보다 더 많이 이동한다.
         얼굴 중앙(코 높이)에 가우시안 가중치를 준 수평 변위를 추가한다.
         이 항이 있어야 yaw_proxy 가 실제로 반응한다.
    """
    if abs(yaw) < 1e-3:
        return patch

    h, w = patch.shape[:2]
    theta = np.deg2rad(35.0 * float(np.clip(yaw, -1.0, 1.0)))

    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    R = w / 2.0

    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    # --- 1) 원통 회전 (수평 방향 역매핑) ---
    u_out = (grid_x - cx) / R                      # -1 ~ 1
    u_clipped = np.clip(u_out, -0.999, 0.999)
    phi = np.arcsin(u_clipped) - theta
    # phi 를 [-pi/2, pi/2] 로 clamp 하지 않으면 원통의 '뒷면' 각도가 sin() 을 통해
    # 앞면으로 되접혀(fold) 얼굴이 거울처럼 겹친다. 회전이 아니라 왜곡이 된다.
    # clamp 하면 가려지는 쪽은 가장자리 픽셀이 늘어나 자연스러운 폐색이 된다.
    phi = np.clip(phi, -np.pi / 2, np.pi / 2)
    u_in = np.sin(phi)
    map_x = cx + u_in * R

    # --- 2) 코 돌출에 의한 추가 수평 변위 ---
    # 가우시안 중심을 *실제 코 위치* 에 맞춘다.
    # patch 중앙으로 고정하면 원본 얼굴이 조금만 돌아가 있어도 변위가 엉뚱한 곳에 걸려
    # 좌/우 응답이 비대칭이 된다.
    nose_x, nose_y = (cx, cy + h * 0.04) if nose_xy is None else nose_xy
    gx = np.exp(-(((grid_x - nose_x) / (0.30 * w)) ** 2))
    gy = np.exp(-(((grid_y - nose_y) / (0.24 * h)) ** 2))
    nose_shift = np.sin(theta) * (0.20 * w) * gx * gy
    # 역매핑이므로 원하는 이동의 반대 방향으로 샘플링한다
    map_x = map_x - nose_shift

    # 세로는 원근에 의해 아주 살짝만 늘어난다
    map_y = cy + (grid_y - cy) * (1.0 + 0.05 * abs(np.sin(theta)))

    return cv2.remap(
        patch,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def paste(canvas: np.ndarray, patch: np.ndarray, cx: int, cy: int, scale: float) -> None:
    """patch 를 canvas 의 (cx, cy) 중심에 scale 배로 합성한다 (알파 없이 단순 복사)."""
    ph, pw = patch.shape[:2]
    nw, nh = max(8, int(pw * scale)), max(8, int(ph * scale))
    resized = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_LINEAR)

    x1, y1 = cx - nw // 2, cy - nh // 2
    x2, y2 = x1 + nw, y1 + nh

    sx1, sy1 = max(0, -x1), max(0, -y1)
    sx2, sy2 = nw - max(0, x2 - canvas.shape[1]), nh - max(0, y2 - canvas.shape[0])
    dx1, dy1 = max(0, x1), max(0, y1)
    dx2, dy2 = min(canvas.shape[1], x2), min(canvas.shape[0], y2)

    if sx2 <= sx1 or sy2 <= sy1 or dx2 <= dx1 or dy2 <= dy1:
        return

    region = resized[sy1:sy2, sx1:sx2]
    # 타원 마스크로 경계를 부드럽게 (사각형 경계가 검출을 방해하지 않도록)
    mh, mw = region.shape[:2]
    mask = np.zeros((mh, mw), dtype=np.uint8)
    cv2.ellipse(mask, (mw // 2, mh // 2), (int(mw * 0.47), int(mh * 0.49)), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, mw * 0.02))
    alpha = (mask.astype(np.float32) / 255.0)[..., None]

    target = canvas[dy1:dy2, dx1:dx2].astype(np.float32)
    canvas[dy1:dy2, dx1:dx2] = (
        region.astype(np.float32) * alpha + target * (1 - alpha)
    ).astype(np.uint8)


# ------------------------------------------------------------
def extract_faces(
    image_paths, count: int, config
) -> list[tuple[np.ndarray, tuple[float, float] | None]]:
    """사진(들)에서 서로 다른 얼굴 patch 를 count 개 뽑는다 (여백 포함, 업스케일).

    image_paths 는 경로 하나여도 되고 여러 개여도 된다.
      - 여러 사람이 함께 나온 사진 1장  -> 그 안에서 여러 얼굴을 뽑는다
      - 1인 사진 여러 장               -> 각 사진에서 가장 큰 얼굴을 하나씩 뽑는다

    반환: [(patch, patch 좌표계에서의 코 위치 또는 None), ...]
    코 위치는 yaw_warp 의 변위 중심을 맞추는 데 쓴다.

    주의: 얼굴 인식 데모의 '출력 이미지'(bbox / landmark 가 그려진 것)를 쓰면
    그 주석이 그대로 영상에 들어가 인식 결과를 왜곡한다. 반드시 원본 사진을 쓸 것.
    """
    if isinstance(image_paths, (str, Path)):
        image_paths = [image_paths]

    detector = FaceDetector(config)
    # (얼굴 면적, 원본 이미지, detection) 목록을 사진별로 모은다
    per_image: list[list[tuple[np.ndarray, object]]] = []
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            raise SystemExit(f"이미지를 읽을 수 없습니다: {path}")
        dets = sorted(detector.detect(img), key=lambda d: d.area, reverse=True)
        if not dets:
            print(f"  경고: {Path(path).name} 에서 얼굴을 찾지 못했습니다. 건너뜁니다.")
            continue
        per_image.append([(img, d) for d in dets])

    # 서로 다른 사람일 가능성이 높도록, 먼저 사진마다 1개씩 라운드로빈으로 고른다
    picked: list[tuple[np.ndarray, object]] = []
    rank = 0
    while len(picked) < count and any(len(lst) > rank for lst in per_image):
        for lst in per_image:
            if len(picked) >= count:
                break
            if len(lst) > rank:
                picked.append(lst[rank])
        rank += 1

    if len(picked) < count:
        raise SystemExit(
            f"얼굴을 {len(picked)}개만 찾았습니다. {count}개가 필요합니다.\n"
            f"여러 사람이 나온 사진 1장을 주거나, --source 에 사진을 여러 장 지정하세요.\n"
            f"  예: --source a.jpg b.jpg c.jpg"
        )

    patches = []
    for img, det in picked:
        x1, y1, x2, y2 = det.bbox
        w, h = x2 - x1, y2 - y1
        # 머리카락/턱까지 포함하도록 넉넉히 자른다
        mx, my = w * 0.55, h * 0.55
        cx1 = int(max(0, x1 - mx))
        cy1 = int(max(0, y1 - my))
        cx2 = int(min(img.shape[1], x2 + mx))
        cy2 = int(min(img.shape[0], y2 + my))
        patch = img[cy1:cy2, cx1:cx2]
        # 얼굴이 충분히 크도록 업스케일 (min_face_size 통과용)
        target_face = 260.0
        scale = target_face / max(1.0, w)
        patch = cv2.resize(
            patch,
            (int(patch.shape[1] * scale), int(patch.shape[0] * scale)),
            interpolation=cv2.INTER_CUBIC,
        )

        nose = None
        if det.landmarks is not None:
            from app.common.types import LandmarkIndex

            nx, ny = det.landmarks[LandmarkIndex.NOSE]
            nose = ((float(nx) - cx1) * scale, (float(ny) - cy1) * scale)

        patches.append((patch, nose))
    return patches


# ------------------------------------------------------------
class VideoWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(path), fourcc, FPS, (W, H))
        if not self.writer.isOpened():
            raise SystemExit(f"영상을 만들 수 없습니다: {path}")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def close(self) -> None:
        self.writer.release()


def make_enroll_video(face, out: Path, rng, seconds: int = 10) -> None:
    """왼쪽 -> 정면 -> 오른쪽 순서로 고개를 돌리는 등록용 영상."""
    patch, nose = face
    writer = VideoWriter(out)
    total = seconds * FPS
    for i in range(total):
        t = i / total
        # 0.0~0.33 LEFT, 0.33~0.66 FRONT, 0.66~1.0 RIGHT 로 부드럽게 이동
        yaw = float(np.interp(t, [0.0, 0.12, 0.30, 0.45, 0.58, 0.75, 0.90, 1.0],
                              [-1.0, -1.0, -0.6, 0.0, 0.0, 0.6, 1.0, 1.0]))
        frame = make_background(rng)
        warped = yaw_warp(patch, yaw, nose)
        # 미세한 흔들림 (동일 프레임 중복 방지 + 자연스러움)
        jx = int(8 * np.sin(i * 0.19))
        jy = int(5 * np.cos(i * 0.13))
        scale = 1.0 + 0.04 * np.sin(i * 0.07)
        paste(frame, warped, W // 2 + jx, H // 2 + jy, scale)
        writer.write(frame)
    writer.close()
    print(f"  생성: {out.name}  ({total} frames, {seconds}s)")


def make_reappear_video(face, out: Path, rng) -> None:
    """핵심 시나리오: 등장 -> 완전 이탈(충분히 길게) -> 재등장.

    이탈 구간이 track_buffer(30) 와 expire_after_frames(45) 보다 훨씬 길어야
    ByteTrack 이 track 을 버리고 새 track_id 를 발급한다.
    """
    patch, nose = face
    writer = VideoWriter(out)
    segments = [
        ("present", 110),   # 0   ~ 109 : 등장 (Recognition -> target_id 부여)
        ("absent", 160),    # 110 ~ 269 : 화면 밖 (track expire)
        ("present", 130),   # 270 ~ 399 : 재등장 (새 track_id -> 재인식)
    ]
    idx = 0
    for kind, length in segments:
        for i in range(length):
            frame = make_background(rng)
            if kind == "present":
                jx = int(70 * np.sin(i * 0.035))
                jy = int(28 * np.cos(i * 0.045))
                yaw = 0.35 * np.sin(i * 0.02)
                paste(frame, yaw_warp(patch, yaw, nose), W // 2 + jx, H // 2 + jy, 1.0)
            writer.write(frame)
            idx += 1
    writer.close()
    print(f"  생성: {out.name}  ({idx} frames) "
          f"[등장 0-109 / 이탈 110-269 / 재등장 270-399]")


def make_two_people_video(a, b, out: Path, rng) -> None:
    patch_a, nose_a = a
    patch_b, nose_b = b
    writer = VideoWriter(out)
    total = 150
    for i in range(total):
        frame = make_background(rng)
        paste(frame, yaw_warp(patch_a, 0.2 * np.sin(i * 0.03), nose_a),
              int(W * 0.30), H // 2 + int(20 * np.sin(i * 0.04)), 0.95)
        paste(frame, yaw_warp(patch_b, -0.2 * np.sin(i * 0.03), nose_b),
              int(W * 0.70), H // 2 + int(20 * np.cos(i * 0.04)), 0.95)
        writer.write(frame)
    writer.close()
    print(f"  생성: {out.name}  ({total} frames, 두 명 동시 등장)")


def make_unknown_video(face, out: Path, rng) -> None:
    patch, _ = face
    writer = VideoWriter(out)
    total = 120
    for i in range(total):
        frame = make_background(rng)
        paste(frame, patch, W // 2 + int(50 * np.sin(i * 0.03)), H // 2, 1.0)
        writer.write(frame)
    writer.close()
    print(f"  생성: {out.name}  ({total} frames, 미등록 인물)")


# ------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source", required=True, nargs="+",
        help="사진 경로. 여러 사람이 나온 사진 1장 또는 1인 사진 여러 장 "
             "(얼굴 3개가 필요하다). 얼굴 인식 데모의 '출력 이미지'가 아닌 원본 사진을 쓸 것.",
    )
    parser.add_argument("--out", default="data/test_videos", help="출력 디렉터리")
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(20260808)

    print(f"원본 사진에서 얼굴 추출: {[Path(s).name for s in args.source]}")
    patches = extract_faces([Path(s) for s in args.source], 3, config)
    print(f"  얼굴 {len(patches)}개 추출 완료")

    print("\n영상 생성:")
    make_enroll_video(patches[0], out_dir / "enroll_person_a.mp4", rng)
    make_enroll_video(patches[1], out_dir / "enroll_person_b.mp4", rng)
    make_reappear_video(patches[0], out_dir / "reappear.mp4", rng)
    make_two_people_video(patches[0], patches[1], out_dir / "two_people.mp4", rng)
    make_unknown_video(patches[2], out_dir / "unknown.mp4", rng)

    print(f"\n완료: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
