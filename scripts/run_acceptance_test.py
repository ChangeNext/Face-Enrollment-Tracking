"""PoC Acceptance Test 자동 실행기 (GUI 없이 실제 Worker 를 그대로 구동).

이 스크립트는 UI 를 띄우지 않지만, 실제 EnrollmentWorker / InferenceWorker /
RecognitionWorker (모두 QThread) 를 그대로 사용한다. 즉 비동기 큐 배선과
IdentityManager Single-Writer 경로를 실제로 검증한다.

검증 항목:
    Test 1  인물 A 등록 (target_id=1)
    Test 2  인물 B 등록 (target_id=2)
    Test 3  중복 target_id 등록 차단
    Test 4  추적 중 새 track 에서 Recognition -> Fixed ID 부여
    Test 6  *** 화면 이탈 -> 재등장 -> track_id 변경 -> Fixed ID 복구 ***  (최종 성공 기준)
    Test 7  미등록 인물 -> Unknown
    Test 8  두 명 동시 등장 -> 각각 다른 Fixed ID

사전 준비:
    python scripts/make_test_videos.py --source <여러 사람이 나온 사진>

사용:
    python scripts/run_acceptance_test.py
    python scripts/run_acceptance_test.py --videos data/test_videos --keep-db
"""
from __future__ import annotations

import argparse
import sys
import queue
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtCore import QCoreApplication, QTimer  # noqa: E402

from app.common.types import EventType, RecognitionState  # noqa: E402
from app.common.utils import load_config, setup_logging  # noqa: E402
from app.identity.gallery_db import DuplicateTargetIdError, GalleryDB  # noqa: E402
from app.identity.gallery_matcher import GalleryMatcher  # noqa: E402
from app.vision.pipeline import FacePipeline  # noqa: E402
from app.workers.enrollment_worker import EnrollmentWorker  # noqa: E402
from app.workers.inference_worker import InferenceWorker  # noqa: E402
from app.workers.recognition_worker import RecognitionWorker  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"  — {detail}" if detail else ""))
    return ok


# ------------------------------------------------------------
def run_enrollment(config, pipeline, db, video: Path, name: str, target_id: int):
    """EnrollmentWorker 를 동기적으로 돌린다."""
    app = QCoreApplication.instance() or QCoreApplication([])
    holder: dict = {}

    worker = EnrollmentWorker(config, pipeline, db, str(video), name, target_id)
    worker.finished_result.connect(lambda r: (holder.__setitem__("result", r), app.quit()))
    worker.start()
    app.exec()
    worker.wait(5000)
    return holder.get("result")


def run_inference(config, pipeline, matcher, video: Path, session_id: str, timeout_s: int = 240):
    """InferenceWorker + RecognitionWorker 를 실제 큐로 연결해 끝까지 돌린다."""
    app = QCoreApplication.instance() or QCoreApplication([])

    qsize = int(config.get("recognition.queue_size", 16))
    request_q: queue.Queue = queue.Queue(maxsize=qsize)
    result_q: queue.Queue = queue.Queue(maxsize=qsize * 4)

    rec_worker = RecognitionWorker(config, pipeline, matcher, request_q, result_q)
    inf_worker = InferenceWorker(
        config, pipeline, request_q, result_q, str(video),
        is_webcam=False, session_id=session_id,
    )
    inf_worker.recognition_worker = rec_worker
    # 합성 영상은 원본 FPS 로 재생할 필요가 없다 (테스트를 빨리 끝낸다)
    inf_worker.realtime_pacing = False

    events: list = []
    snapshots: dict = {}

    def on_events(batch):
        events.extend(batch)

    def on_tracks(identities):
        for i in identities:
            snapshots[i.track_uid] = (
                i.track_id, i.target_id, i.name, i.state, round(i.similarity, 4)
            )

    inf_worker.events_ready.connect(on_events)
    inf_worker.tracks_updated.connect(on_tracks)
    inf_worker.finished_run.connect(lambda _r: app.quit())

    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(lambda: (inf_worker.stop(), app.quit()))
    guard.start(timeout_s * 1000)

    rec_worker.start()
    inf_worker.start()
    app.exec()

    inf_worker.stop()
    rec_worker.stop()
    inf_worker.wait(5000)
    rec_worker.wait(5000)

    # 워커가 마지막으로 들고 있던 identity 상태까지 반영
    if inf_worker.identity_manager is not None:
        for i in inf_worker.identity_manager.all_identities():
            snapshots[i.track_uid] = (
                i.track_id, i.target_id, i.name, i.state, round(i.similarity, 4)
            )
    return events, snapshots


# ------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default="data/test_videos")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--keep-db", action="store_true",
                        help="테스트용 DB 를 지우지 않고 남긴다")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config)

    videos = Path(args.videos)
    if not videos.is_absolute():
        videos = PROJECT_ROOT / videos
    required = ["enroll_person_a.mp4", "enroll_person_b.mp4", "reappear.mp4",
                "two_people.mp4", "unknown.mp4"]
    missing = [v for v in required if not (videos / v).exists()]
    if missing:
        print(f"[오류] 테스트 영상이 없습니다: {missing}")
        print("  먼저 실행하세요: python scripts/make_test_videos.py --source <사진>")
        return 2

    # 실제 gallery.db 를 건드리지 않도록 별도 DB 사용
    db_path = PROJECT_ROOT / "data" / "acceptance_test.db"
    if db_path.exists():
        db_path.unlink()

    print("=" * 66)
    print(" PoC Acceptance Test")
    print("=" * 66)

    pipeline = FacePipeline(config)
    db = GalleryDB(db_path)
    matcher = GalleryMatcher.from_config(config)

    try:
        # ---------------- Test 1 / 2 : 등록 ----------------
        print("\n[Test 1] 인물 A 등록 (target_id=1)")
        r1 = run_enrollment(config, pipeline, db, videos / "enroll_person_a.mp4",
                            "인물A", 1)
        check("A 등록 성공", bool(r1 and r1.success), r1.message if r1 else "결과 없음")
        if r1 and r1.success:
            check("A person_id == person_001", r1.person_id == "person_001", r1.person_id)
            # 합성 영상은 정면 사진 1장을 warp 한 것이라 실제 고개 회전만큼
            # yaw_proxy 가 벌어지지 않는다. 그래서 pose 3분할(9~15개)은
            # *실제 촬영 영상* 에서만 검증할 수 있다.
            # 여기서는 embedding 이 정상적으로 뽑혔는지, 상한을 넘지 않는지만 본다.
            check("A embedding 추출됨 (3~15개)", 3 <= r1.embedding_count <= 15,
                  f"{r1.embedding_count}개 (L{r1.left_count}/F{r1.frontal_count}/R{r1.right_count})")
            print(f"        참고: pose 분포는 합성 영상의 한계다. "
                  f"실제 촬영 영상에서는 LEFT/FRONTAL/RIGHT 가 3~5개씩 나와야 한다.")

        print("\n[Test 2] 인물 B 등록 (target_id=2)")
        r2 = run_enrollment(config, pipeline, db, videos / "enroll_person_b.mp4",
                            "인물B", 2)
        check("B 등록 성공", bool(r2 and r2.success), r2.message if r2 else "결과 없음")
        if r2 and r2.success:
            check("B person_id == person_002", r2.person_id == "person_002", r2.person_id)

        # ---------------- Test 3 : 중복 target_id ----------------
        print("\n[Test 3] 중복 target_id 등록 차단")
        r3 = run_enrollment(config, pipeline, db, videos / "enroll_person_b.mp4",
                            "다른사람", 1)
        check("중복 target_id 등록 거부", bool(r3 and not r3.success),
              r3.message.splitlines()[0] if r3 else "")
        check("DB 에 인물이 2명만 존재", db.stats()["persons"] == 2,
              f"{db.stats()['persons']}명")

        matcher.load_from_db(db)
        print(f"\nGallery preload: {matcher.person_count}명")

        # ---------------- Test 4 / 6 : 재등장 ----------------
        print("\n[Test 4 & 6] 등장 -> 화면 이탈 -> 재등장  (*** 최종 성공 기준 ***)")
        events, snaps = run_inference(config, pipeline, matcher,
                                      videos / "reappear.mp4", "reappear")

        confirmed = [e for e in events if e.event is EventType.IDENTITY_CONFIRMED]
        expired = [e for e in events if e.event is EventType.TRACK_EXPIRED]
        new_tracks = [e for e in events if e.event is EventType.NEW_TRACK]

        print(f"      NEW_TRACK={len(new_tracks)}  CONFIRMED={len(confirmed)}  "
              f"EXPIRED={len(expired)}  REIDENTIFIED="
              f"{len([e for e in events if e.event is EventType.REIDENTIFIED])}")
        for e in confirmed:
            print(f"        frame {e.frame_index:>4}: track_id={e.track_id} "
                  f"-> target_id={e.target_id} ({e.name}) score={e.similarity:.3f}")

        check("Test 4: 최초 등장에서 Fixed ID 부여됨",
              len(confirmed) >= 1 and confirmed[0].target_id == 1,
              f"track_id={confirmed[0].track_id} target_id={confirmed[0].target_id}"
              if confirmed else "CONFIRMED 이벤트 없음")

        check("track 이 expire 됨 (화면 이탈 인식)", len(expired) >= 1,
              f"{len(expired)}회")

        ids = [(e.track_id, e.target_id) for e in confirmed]
        distinct_tracks = {t for t, _ in ids}
        check("Test 6: 재등장 시 새 track_id 로 다시 확정됨",
              len(distinct_tracks) >= 2, f"track_id 들: {sorted(distinct_tracks)}")
        check("Test 6: 모든 확정이 동일한 target_id=1",
              len(ids) >= 2 and all(t == 1 for _, t in ids),
              f"target_id 들: {[t for _, t in ids]}")

        # ---------------- Test 7 : 미등록 인물 ----------------
        print("\n[Test 7] 미등록 인물 -> Unknown")
        ev7, snap7 = run_inference(config, pipeline, matcher,
                                   videos / "unknown.mp4", "unknown")
        assigned = [s for s in snap7.values() if s[1] is not None]
        check("미등록 인물에 target_id 가 부여되지 않음", not assigned,
              f"부여된 것: {assigned}" if assigned else "없음")
        check("그래도 track 은 유지됨", len(snap7) >= 1, f"track {len(snap7)}개")

        # ---------------- Test 8 : 두 명 동시 ----------------
        print("\n[Test 8] 두 명 동시 등장 -> 각각 다른 Fixed ID")
        ev8, snap8 = run_inference(config, pipeline, matcher,
                                   videos / "two_people.mp4", "two")
        conf8 = {s[1] for s in snap8.values()
                 if s[3] is RecognitionState.CONFIRMED and s[1] is not None}
        for uid, s in snap8.items():
            print(f"        track_id={s[0]} target_id={s[1]} name={s[2]} state={s[3].value}")
        check("두 사람 모두 확정됨", conf8 == {1, 2}, f"확정된 target_id: {sorted(conf8)}")
        check("동일 target_id 가 두 track 에 중복 부여되지 않음",
              len([s for s in snap8.values() if s[3] is RecognitionState.CONFLICT]) == 0)

    finally:
        db.close()
        if not args.keep_db and db_path.exists():
            try:
                db_path.unlink()
            except OSError:
                pass

    # ---------------- 요약 ----------------
    print("\n" + "=" * 66)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    for name, ok, detail in RESULTS:
        if not ok:
            print(f"  FAIL: {name}  {detail}")
    print(f"  결과: {passed}/{total} PASS")
    print("=" * 66)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
