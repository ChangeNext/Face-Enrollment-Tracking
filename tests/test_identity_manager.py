"""IdentityManager 테스트.

여기에 이 PoC 의 최종 성공 기준이 들어 있다.

    test_6_reidentification_after_expiry
        유재석이 화면을 나가 track 이 expire 된 뒤 다시 등장해
        track_id 가 7 -> 21 로 바뀌어도 target_id 는 1 로 복구되는가?
"""
from __future__ import annotations

import numpy as np
import pytest

from app.common.types import EventType, MatchResult, RecognitionState
from app.identity.identity_manager import IdentityConfig, IdentityManager

YOO = ("person_001", 1, "유재석")
CHO = ("person_002", 2, "조세호")


def make_config(**overrides) -> IdentityConfig:
    base = dict(
        confirmation_window=5,
        confirmation_required=3,
        acquire_threshold=0.50,
        maintain_threshold=0.40,
        score_margin=0.05,
        retry_interval_frames=1,
        max_attempts_before_backoff=100,
        backoff_interval_frames=45,
        enable_periodic_revalidation=False,
        revalidation_interval_frames=30,
        expire_after_frames=45,
        purge_after_frames=600,
    )
    base.update(overrides)
    return IdentityConfig(**base)


def accepted_match(person, score=0.78) -> MatchResult:
    person_id, target_id, name = person
    return MatchResult(
        person_id=person_id,
        target_id=target_id,
        name=name,
        score=score,
        second_person_id="person_099",
        second_score=score - 0.25,
        margin=0.25,
        accepted=True,
        all_scores=[(person_id, name, score)],
    )


def rejected_match(score=0.21) -> MatchResult:
    return MatchResult(
        person_id=None, target_id=None, name="Unknown",
        score=score, accepted=False, all_scores=[],
    )


def recognize(
    manager: IdentityManager, track_id: int, frame: int, match: MatchResult, times: int = 1
) -> None:
    """track 을 관측하고 recognition 결과를 times 회 반영한다."""
    for i in range(times):
        f = frame + i
        identity = manager.observe(track_id, f, np.array([10, 10, 110, 110], np.float32))
        manager.mark_requested(identity, f)
        manager.apply_recognition(identity.track_uid, f, match)
        manager.update_frame(f, [track_id])


def event_types(manager: IdentityManager) -> list[EventType]:
    return [e.event for e in manager.drain_events()]


@pytest.fixture
def manager():
    return IdentityManager(make_config(), session_id="video01")


# ------------------------------------------------------------
def test_new_track_creates_identity_and_event(manager):
    identity = manager.observe(7, 100, np.array([0, 0, 50, 50], np.float32))

    assert identity.track_id == 7
    assert identity.track_uid == "video01_7_100"
    assert identity.state is RecognitionState.UNKNOWN
    assert identity.target_id is None
    assert EventType.NEW_TRACK in event_types(manager)


def test_track_uid_includes_session_track_and_first_frame(manager):
    assert manager.make_track_uid(7, 153) == "video01_7_153"


def test_new_track_should_request_recognition_immediately(manager):
    identity = manager.observe(7, 100)
    assert manager.should_request_recognition(identity, 100) is True

    manager.mark_requested(identity, 100)
    # pending 중에는 같은 track 요청이 쌓이지 않는다
    assert identity.recognition_pending is True
    assert manager.should_request_recognition(identity, 101) is False


# ------------------------------------------------------------
def test_4_confirmation_requires_repeated_agreement(manager):
    """Test 4: 새 track 이 반복 일치하면 CONFIRMED 되고 Fixed ID 가 붙는다."""
    recognize(manager, 7, 100, accepted_match(YOO), times=1)
    identity = manager.get(7)
    assert identity.state is RecognitionState.CANDIDATE
    assert identity.target_id is None          # 아직 확정 아님

    recognize(manager, 7, 101, accepted_match(YOO), times=2)
    identity = manager.get(7)
    assert identity.state is RecognitionState.CONFIRMED
    assert identity.person_id == "person_001"
    assert identity.target_id == 1
    assert identity.name == "유재석"

    assert EventType.IDENTITY_CONFIRMED in event_types(manager)


def test_confirmed_track_does_not_request_every_frame(manager):
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    identity = manager.get(7)
    assert identity.state is RecognitionState.CONFIRMED
    # periodic revalidation 이 꺼져 있으므로 더 이상 요청하지 않는다
    assert manager.should_request_recognition(identity, 200) is False


def test_periodic_revalidation_can_be_enabled():
    manager = IdentityManager(
        make_config(enable_periodic_revalidation=True, revalidation_interval_frames=30)
    )
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    identity = manager.get(7)
    assert manager.should_request_recognition(identity, 110) is False
    assert manager.should_request_recognition(identity, 140) is True


def test_low_average_score_blocks_confirmation():
    """개별 매칭이 accepted 여도 평균이 threshold 미만이면 CONFIRMED 되지 않는다."""
    manager = IdentityManager(make_config(acquire_threshold=0.70))
    recognize(manager, 7, 100, accepted_match(YOO, score=0.55), times=5)
    identity = manager.get(7)
    assert identity.state is RecognitionState.CANDIDATE
    assert identity.target_id is None


# ------------------------------------------------------------
def test_5_short_occlusion_keeps_same_track_and_id(manager):
    """Test 5: track_buffer 안에서 잠깐 사라졌다 복귀 -> 동일 track, Fixed ID 유지."""
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    assert manager.get(7).target_id == 1

    # 20 프레임 동안 미검출 (expire_after_frames=45 미만)
    for f in range(103, 123):
        manager.update_frame(f, [])
    manager.drain_events()

    identity = manager.get(7)
    assert identity is not None
    assert identity.state is RecognitionState.CONFIRMED
    assert identity.target_id == 1

    # 같은 track_id 로 복귀 -> 재인식 불필요
    identity = manager.observe(7, 123)
    assert identity.target_id == 1
    assert identity.track_uid == "video01_7_100"
    assert EventType.NEW_TRACK not in event_types(manager)


def test_track_expires_after_configured_frames(manager):
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    manager.drain_events()

    for f in range(103, 103 + 60):
        manager.update_frame(f, [])

    identity = manager.get(7)
    assert identity.state is RecognitionState.EXPIRED
    assert EventType.TRACK_EXPIRED in event_types(manager)


# ============================================================
# *** 이 PoC 의 최종 성공 기준 ***
# ============================================================
def test_6_reidentification_after_expiry(manager):
    """Test 6 (Acceptance Test)

    Frame 100 : 유재석 등장, track_id=7  -> Recognition -> target_id=1
    Frame 500 : 화면 이탈, track 7 expire
    Frame 900 : 재등장, track_id=21 (새 track) -> Recognition -> target_id=1 복구

    PASS 조건:  track_id 7 -> 21 (바뀜),  target_id 1 -> 1 (유지)
    """
    # ---- 최초 등장 ----
    recognize(manager, 7, 100, accepted_match(YOO, 0.78), times=3)
    first = manager.get(7)
    assert first.state is RecognitionState.CONFIRMED
    assert first.track_id == 7
    assert first.target_id == 1
    assert manager.target_owner(1) == first.track_uid
    manager.drain_events()

    # ---- 화면 이탈: track 7 이 expire 될 때까지 미검출 ----
    for f in range(103, 500):
        manager.update_frame(f, [])
    assert manager.get(7) is None or manager.get(7).state is RecognitionState.EXPIRED
    assert EventType.TRACK_EXPIRED in event_types(manager)

    # ---- 재등장: ByteTrack 이 새 track_id 21 을 부여 ----
    identity = manager.observe(21, 900, np.array([20, 20, 130, 130], np.float32))
    assert identity.track_uid == "video01_21_900"
    assert identity.state is RecognitionState.UNKNOWN
    assert identity.target_id is None
    assert EventType.NEW_TRACK in event_types(manager)

    # 새 track 이므로 Recognition 을 다시 수행한다
    assert manager.should_request_recognition(identity, 900) is True
    recognize(manager, 21, 900, accepted_match(YOO, 0.81), times=3)

    # ---- 검증 ----
    reidentified = manager.get(21)
    assert reidentified.state is RecognitionState.CONFIRMED
    assert reidentified.track_id == 21          # track_id 는 바뀌었고
    assert reidentified.target_id == 1          # Fixed ID 는 복구되었다
    assert reidentified.person_id == "person_001"
    assert reidentified.name == "유재석"

    assert first.track_id != reidentified.track_id
    assert first.target_id == reidentified.target_id == 1
    assert manager.target_owner(1) == reidentified.track_uid


def test_6b_reidentification_transfers_ownership_before_purge():
    """expire 는 되었지만 아직 purge 되지 않은 상태에서 재등장하면
    소유권이 REIDENTIFIED 이벤트와 함께 새 track 으로 넘어가야 한다."""
    manager = IdentityManager(make_config(expire_after_frames=10, purge_after_frames=10_000))

    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    old_uid = manager.get(7).track_uid
    assert manager.target_owner(1) == old_uid
    manager.drain_events()

    for f in range(103, 140):
        manager.update_frame(f, [])
    assert manager.get(7).state is RecognitionState.EXPIRED
    manager.drain_events()

    recognize(manager, 21, 200, accepted_match(YOO), times=3)
    events = event_types(manager)

    assert EventType.REIDENTIFIED in events
    assert manager.get(21).target_id == 1
    assert manager.target_owner(1) == manager.get(21).track_uid
    # 기존 track 은 인물 연결이 해제된다
    assert manager.get(7).target_id is None


# ------------------------------------------------------------
def test_7_unknown_person_keeps_track_without_target(manager):
    """Test 7: 미등록 인물 -> Unknown, target_id 없음, track 은 계속 유지."""
    recognize(manager, 15, 300, rejected_match(0.22), times=4)

    identity = manager.get(15)
    assert identity is not None
    assert identity.state is RecognitionState.UNKNOWN
    assert identity.person_id is None
    assert identity.target_id is None
    assert identity.display_name == "Unknown"
    assert identity.track_id == 15               # track_id 는 유지된다
    assert EventType.UNKNOWN in event_types(manager)


def test_8_two_people_get_distinct_target_ids(manager):
    """Test 8: 유재석 + 조세호 동시 등장 -> 각각 target_id 1, 2."""
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    recognize(manager, 8, 100, accepted_match(CHO), times=3)

    yoo = manager.get(7)
    cho = manager.get(8)

    assert (yoo.person_id, yoo.target_id, yoo.name) == YOO
    assert (cho.person_id, cho.target_id, cho.name) == CHO
    assert yoo.target_id != cho.target_id
    assert manager.target_owner(1) == yoo.track_uid
    assert manager.target_owner(2) == cho.track_uid


# ------------------------------------------------------------
def test_conflict_when_two_active_tracks_claim_same_target(manager):
    """동시에 화면에 있는 두 track 이 같은 target_id 를 주장하면 CONFLICT."""
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    manager.drain_events()

    # track 7 이 아직 살아 있는 상태에서 track 21 도 유재석을 주장
    for f in range(103, 110):
        manager.observe(7, f)
        manager.update_frame(f, [7])
    recognize(manager, 21, 110, accepted_match(YOO), times=3)

    conflicted = manager.get(21)
    assert conflicted.state is RecognitionState.CONFLICT
    assert conflicted.target_id is None                  # 소유권을 뺏지 않는다
    assert manager.get(7).target_id == 1                 # 기존 소유자 유지
    assert EventType.IDENTITY_CONFLICT in event_types(manager)


def test_confirmed_identity_is_not_flipped_by_single_result(manager):
    """CONFIRMED 인 track 에 다른 사람 결과가 1번 와도 즉시 뒤집히지 않는다."""
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    assert manager.get(7).target_id == 1

    recognize(manager, 7, 110, accepted_match(CHO), times=1)
    identity = manager.get(7)
    assert identity.state is RecognitionState.SUSPECT
    assert identity.target_id == 1        # 아직 유재석


def test_confirmed_downgrades_to_suspect_below_maintain_threshold(manager):
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    recognize(manager, 7, 110, rejected_match(score=0.30), times=1)

    identity = manager.get(7)
    assert identity.state is RecognitionState.SUSPECT
    assert identity.target_id == 1        # 즉시 삭제하지 않는다


# ------------------------------------------------------------
def test_stale_result_with_old_track_uid_is_discarded(manager):
    """늦게 돌아온 Recognition 결과는 track_uid 로 걸러진다."""
    identity = manager.observe(7, 100)
    stale_uid = identity.track_uid

    # track 7 이 expire 되고 purge 된 뒤 같은 번호로 새 track 이 생성됨
    for f in range(101, 800):
        manager.update_frame(f, [])
    new_identity = manager.observe(7, 900)
    assert new_identity.track_uid != stale_uid

    result = manager.apply_recognition(stale_uid, 901, accepted_match(YOO))
    assert result is None                              # 폐기됨
    assert manager.get(7).target_id is None            # 상태 변화 없음


def test_reset_clears_everything(manager):
    recognize(manager, 7, 100, accepted_match(YOO), times=3)
    manager.reset(session_id="video02")

    assert manager.get(7) is None
    assert manager.target_owner(1) is None
    assert manager.session_id == "video02"
    assert manager.summary()["tracks"] == 0


def test_backoff_after_many_failed_attempts():
    manager = IdentityManager(
        make_config(retry_interval_frames=2, max_attempts_before_backoff=3,
                    backoff_interval_frames=50)
    )
    recognize(manager, 9, 0, rejected_match(), times=3)
    identity = manager.get(9)
    assert identity.attempts >= 3
    # backoff 진입: 짧은 간격으로는 더 이상 요청하지 않는다
    assert manager.should_request_recognition(identity, identity.last_request_frame + 5) is False
    assert manager.should_request_recognition(identity, identity.last_request_frame + 50) is True
