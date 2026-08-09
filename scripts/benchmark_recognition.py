"""Recognition 비용 측정 — "유사도 비교를 매번 하면 FPS 가 떨어지지 않나?" 에 대한 답.

두 가지를 측정한다.

  A) Gallery matching(코사인 유사도 비교) 자체가 얼마나 비싼가?
     gallery 인원수를 1 ~ 1000명까지 바꿔가며 1회 매칭 시간 측정.

  B) Recognition 파이프라인 각 단계의 비용은 얼마이고,
     '동시 얼굴 N명 × 매 프레임 인식' 이면 프레임 예산을 넘는가?
     landmark / alignment / encoder / matching 을 각각 반복 측정한 뒤
     프레임당 추가 비용을 산술적으로 투영한다.

왜 end-to-end FPS 비교를 쓰지 않는가:
  짧은 영상(수백 프레임)에서는 GPU 가 idle clock(480MHz)에서 부스트 clock 으로
  올라가는 구간이 측정을 지배해서, 같은 정책이 8~25 fps 로 튄다.
  (실제로 이 스크립트의 초기 버전에서 '인식 14회' 가 '인식 299회' 보다
   느리게 나오는 모순된 결과가 나왔다.)
  그래서 스레드 스케줄링에 좌우되지 않는 '단계별 결정론적 비용' 을 재고
  거기서 FPS 영향을 계산하는 편이 훨씬 재현성이 높다.

사용:
    python scripts/benchmark_recognition.py
    python scripts/benchmark_recognition.py --only matching
    python scripts/benchmark_recognition.py --only stages
"""
from __future__ import annotations

import argparse
import copy
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.common.utils import Config, load_config, setup_logging  # noqa: E402
from app.identity.gallery_matcher import GalleryMatcher  # noqa: E402
from app.vision.face_alignment import align_face  # noqa: E402
from app.vision.pipeline import FacePipeline  # noqa: E402

FRAME_BUDGET_30 = 1000.0 / 30.0   # 33.3 ms
FRAME_BUDGET_60 = 1000.0 / 60.0   # 16.7 ms


def override(config: Config, updates: dict) -> Config:
    data = copy.deepcopy(config.as_dict())
    for dotted, value in updates.items():
        node = data
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return Config(data, config.path)


def timeit(fn, repeats: int, warmup: int = 20) -> tuple[float, float]:
    """(중앙값 ms, p95 ms) 반환."""
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return statistics.median(samples), samples[int(len(samples) * 0.95) - 1]


# ------------------------------------------------------------
# A) Gallery matching 비용
# ------------------------------------------------------------
def benchmark_matching(embeddings_per_person: int = 15, repeats: int = 2000) -> None:
    print("\n" + "=" * 72)
    print(" A) Gallery matching(코사인 유사도 비교) 자체 비용")
    print("=" * 72)
    print(f"    인원당 embedding {embeddings_per_person}개, 512-D, NumPy matmul (FAISS 미사용)")
    print(f"    {repeats}회 반복 중앙값\n")
    print(f"    {'인원':>6} {'embedding':>10} {'1회 매칭':>13} {'이것만으로 낼 수 있는 FPS':>26}")
    print(f"    {'-'*6} {'-'*10} {'-'*13} {'-'*26}")

    rng = np.random.default_rng(0)

    class _P:
        def __init__(self, pid, tid, name):
            self.person_id, self.target_id, self.name = pid, tid, name
            self.embedding_count = 0

    for n_person in (1, 10, 100, 1000):
        persons, matrices = {}, {}
        for i in range(n_person):
            pid = f"person_{i:04d}"
            mat = rng.normal(size=(embeddings_per_person, 512)).astype(np.float32)
            mat /= np.linalg.norm(mat, axis=1, keepdims=True)
            matrices[pid] = mat
            persons[pid] = _P(pid, i + 1, f"p{i}")

        matcher = GalleryMatcher(0.5, 0.4, 0.05, 3)
        matcher.load({"persons": persons, "matrices": matrices})

        query = rng.normal(size=512).astype(np.float32)
        query /= np.linalg.norm(query)

        ms, _ = timeit(lambda: matcher.match(query), repeats, warmup=50)
        total_emb = n_person * embeddings_per_person
        print(f"    {n_person:>6} {total_emb:>10} {ms:>10.4f} ms {1000.0/ms:>22,.0f} fps")

    print("\n    -> 유사도 비교(matmul) 자체는 사실상 공짜다. 여기가 병목이 아니다.")
    print("       PoC 규모(수~수십 명)에서는 0.01~0.07ms 수준이다.")


# ------------------------------------------------------------
# B) Recognition 단계별 비용
# ------------------------------------------------------------
def find_face_crop(pipeline: FacePipeline, video: Path):
    """영상에서 얼굴이 잡히는 첫 프레임의 crop / bbox / landmark 를 얻는다."""
    cap = cv2.VideoCapture(str(video))
    try:
        for _ in range(300):
            ok, frame = cap.read()
            if not ok:
                break
            dets = sorted(pipeline.detector.detect(frame), key=lambda d: d.area, reverse=True)
            if dets:
                return frame, dets[0]
    finally:
        cap.release()
    return None, None


def benchmark_stages(config: Config, video: Path, repeats: int = 200) -> None:
    print("\n" + "=" * 72)
    print(" B) Recognition 파이프라인 단계별 비용")
    print("=" * 72)

    pipeline = FacePipeline(config)
    frame, det = find_face_crop(pipeline, video)
    if det is None:
        print(f"    [실패] {video.name} 에서 얼굴을 찾지 못했습니다.")
        return

    provider = pipeline.encoder.provider
    print(f"    영상: {video.name},  encoder provider: {provider}")
    print(f"    얼굴 크기: {int(det.width)}x{int(det.height)}px,  {repeats}회 반복 중앙값\n")

    # --- 각 단계를 개별 측정 ---
    landmarks = pipeline.landmark_provider.get_landmarks(frame, det.bbox, det.landmarks)
    aligned = align_face(frame, landmarks)

    lm_ms, lm_p95 = timeit(
        lambda: pipeline.landmark_provider.get_landmarks(frame, det.bbox, det.landmarks),
        repeats,
    )
    al_ms, al_p95 = timeit(lambda: align_face(frame, landmarks), repeats)
    en_ms, en_p95 = timeit(lambda: pipeline.encoder.encode(aligned), repeats)

    # YOLO 는 비교 기준선 (매 프레임 반드시 실행되는 비용)
    yolo_ms, yolo_p95 = timeit(lambda: pipeline.detector.detect(frame), 60, warmup=15)

    print(f"    {'단계':<34} {'중앙값':>10} {'p95':>10}")
    print(f"    {'-'*34} {'-'*10} {'-'*10}")
    print(f"    {'[기준] YOLO detect (매 프레임 필수)':<34} {yolo_ms:>7.2f} ms {yolo_p95:>7.2f} ms")
    lm_label = (
        "landmark (YOLO keypoint 재사용)"
        if pipeline.detector.has_landmarks
        else "landmark (YuNet fallback)"
    )
    print(f"    {lm_label:<34} {lm_ms:>7.2f} ms {lm_p95:>7.2f} ms")

    # detector 가 landmark 를 주더라도, bbox-only 모델을 쓰는 경우를 대비해
    # YuNet fallback 비용을 따로 측정해 둔다 (이쪽은 공짜가 아니다).
    yunet_ms = None
    try:
        from app.vision.landmark_provider import YuNetLandmarkProvider

        yunet = YuNetLandmarkProvider(config)
        if yunet.get_landmarks(frame, det.bbox, None) is not None:
            yunet_ms, yunet_p95 = timeit(
                lambda: yunet.get_landmarks(frame, det.bbox, None), 100, warmup=10
            )
            print(f"    {'  └ 참고: YuNet fallback 을 쓴다면':<34} "
                  f"{yunet_ms:>7.2f} ms {yunet_p95:>7.2f} ms")
    except Exception as exc:  # noqa: BLE001
        print(f"    (YuNet fallback 측정 생략: {exc})")
    print(f"    {'alignment (warpAffine)':<34} {al_ms:>7.2f} ms {al_p95:>7.2f} ms")
    print(f"    {'face encoder (ArcFace R50)':<34} {en_ms:>7.2f} ms {en_p95:>7.2f} ms")

    # matching 은 실제 gallery 로
    from app.identity.gallery_db import GalleryDB

    db = GalleryDB(config.get("database.path", "data/gallery.db"))
    matcher = GalleryMatcher.from_config(config)
    matcher.load_from_db(db)
    n_person = matcher.person_count
    if not matcher.is_empty:
        emb = pipeline.encoder.encode(aligned)
        mt_ms, mt_p95 = timeit(lambda: matcher.match(emb), 2000, warmup=50)
        print(f"    {f'gallery matching ({n_person}명)':<34} {mt_ms:>7.2f} ms {mt_p95:>7.2f} ms")
    else:
        mt_ms = 0.01
        print(f"    {'gallery matching (gallery 비어있음)':<34} {'—':>10}")
    db.close()

    per_face = lm_ms + al_ms + en_ms + mt_ms
    print(f"\n    얼굴 1개당 Recognition 총 비용 = {per_face:.2f} ms")
    print(f"      (landmark {lm_ms:.2f} + align {al_ms:.2f} + encoder {en_ms:.2f} "
          f"+ match {mt_ms:.2f})")
    print(f"      -> 이 중 encoder 가 {en_ms / per_face * 100:.0f}%. "
          f"matching 은 {mt_ms / per_face * 100:.1f}% 에 불과하다.")
    if yunet_ms is not None and pipeline.detector.has_landmarks:
        print(f"      (YuNet fallback 을 쓰는 detector 라면 여기에 "
              f"+{yunet_ms:.2f} ms/얼굴 이 더 붙는다 -> {per_face + yunet_ms:.2f} ms)")

    # --- 매 프레임 인식 시 프레임 예산 투영 ---
    print("\n    [매 프레임 Recognition 을 한다면] 프레임당 추가 비용")
    print(f"    {'동시 얼굴 수':>12} {'추가 비용':>12} {'YOLO 포함 총합':>16} "
          f"{'30fps(33ms)':>13} {'60fps(17ms)':>13}")
    print(f"    {'-'*12} {'-'*12} {'-'*16} {'-'*13} {'-'*13}")
    for n in (1, 2, 4, 8):
        add = per_face * n
        total = yolo_ms + add
        ok30 = "OK" if total <= FRAME_BUDGET_30 else "초과"
        ok60 = "OK" if total <= FRAME_BUDGET_60 else "초과"
        print(f"    {n:>12} {add:>9.1f} ms {total:>13.1f} ms {ok30:>13} {ok60:>13}")

    print("\n    [현재 정책: 새 track 에서만 + 1초 주기 재검증]")
    fps = 30.0
    reval = float(config.get("recognition.revalidation_interval_sec", 1.0))
    for n in (1, 2, 4, 8):
        # 정상 상태에서는 사람당 1초에 1회만 인식한다
        per_sec = n / max(reval, 1e-6)
        amortized = per_face * per_sec / fps
        print(f"      동시 {n}명 -> 초당 인식 {per_sec:.0f}회, "
              f"프레임당 평균 추가 {amortized:.2f} ms "
              f"(YOLO {yolo_ms:.1f}ms 대비 {amortized / yolo_ms * 100:.1f}%)")


# ------------------------------------------------------------
# C) 프레임 루프 전체 분해
# ------------------------------------------------------------
def benchmark_loop(config: Config, video: Path, max_frames: int = 150) -> None:
    """매 프레임 실행되는 단계들을 전부 분해한다 (overlay 포함).

    Recognition 은 비동기라 이 루프에 포함되지 않는다.
    여기서 재는 것은 '얼굴을 하나도 인식하지 않아도 무조건 드는 비용' 이다.
    """
    from app.common.types import RecognitionState, TrackIdentity
    from app.vision.overlay import draw_hud, draw_track_overlay
    from app.vision.tracker import VideoSource

    print("\n" + "=" * 72)
    print(" C) 프레임 루프 전체 분해 (Recognition 제외)")
    print("=" * 72)

    pipeline = FacePipeline(config)
    src = VideoSource(str(video))
    print(f"    영상: {video.name} {src.width}x{src.height}, 최대 {max_frames} 프레임\n")

    keys = ["decode", "yolo_track", "frame_copy", "overlay", "hud"]
    stages: dict[str, list[float]] = {k: [] for k in keys}
    totals: list[float] = []
    n_faces = 0

    def fake_identity(tid: int) -> TrackIdentity:
        i = TrackIdentity(track_uid=f"u{tid}", track_id=tid)
        i.state = RecognitionState.CONFIRMED
        i.target_id, i.name, i.similarity = tid, "인물A", 0.93
        return i

    try:
        for _ in range(max_frames):
            t_all = time.perf_counter()

            t = time.perf_counter()
            ok, frame = src.read()
            if not ok:
                break
            stages["decode"].append((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            dets = pipeline.detector.track(frame, persist=True)
            stages["yolo_track"].append((time.perf_counter() - t) * 1000)
            n_faces = max(n_faces, len(dets))

            t = time.perf_counter()
            display = frame.copy()
            stages["frame_copy"].append((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            for k, d in enumerate(dets):
                draw_track_overlay(display, fake_identity(d.track_id or k), d.bbox)
            stages["overlay"].append((time.perf_counter() - t) * 1000)

            t = time.perf_counter()
            draw_hud(display, ["frame 1/150   30.0 fps",
                               "yolo 10.0ms  enc 2.1ms  rec 2.3ms",
                               "tracks 2  confirmed 2"])
            stages["hud"].append((time.perf_counter() - t) * 1000)

            totals.append((time.perf_counter() - t_all) * 1000)
    finally:
        src.release()

    if not totals:
        print("    [실패] 프레임을 읽지 못했습니다.")
        return

    total_med = statistics.median(totals)
    print(f"    측정 프레임 {len(totals)}, 최대 동시 얼굴 {n_faces}명\n")
    print(f"    {'단계':<16} {'중앙값':>10} {'p95':>10} {'비중':>8}")
    print(f"    {'-'*16} {'-'*10} {'-'*10} {'-'*8}")
    for k in keys:
        v = sorted(stages[k])
        med = statistics.median(v)
        p95 = v[int(len(v) * 0.95) - 1]
        print(f"    {k:<16} {med:>7.2f} ms {p95:>7.2f} ms {med/total_med*100:>6.1f}%")
    print(f"    {'-'*16} {'-'*10} {'-'*10} {'-'*8}")
    print(f"    {'합계':<16} {total_med:>7.2f} ms")
    print(f"\n    -> 이 루프만으로 낼 수 있는 최대 FPS = {1000/total_med:.1f}")

    top = max(keys, key=lambda k: statistics.median(stages[k]))
    print(f"    -> 최대 병목: {top} "
          f"({statistics.median(stages[top]):.2f} ms, "
          f"{statistics.median(stages[top])/total_med*100:.0f}%)")


# ------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--video", default="data/test_videos/two_people.mp4")
    parser.add_argument("--only", choices=["matching", "stages", "loop"])
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(override(config, {"logging.level": "WARNING"}))

    if args.only in (None, "matching"):
        benchmark_matching()

    if args.only in (None, "stages", "loop"):
        video = Path(args.video)
        if not video.is_absolute():
            video = PROJECT_ROOT / video
        if not video.exists():
            print(f"\n[건너뜀] 영상이 없습니다: {video}")
            print("  python scripts/make_test_videos.py --source <사진> 으로 만드세요.")
            return 1
        if args.only in (None, "stages"):
            benchmark_stages(config, video)
        if args.only in (None, "loop"):
            benchmark_loop(config, video)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
