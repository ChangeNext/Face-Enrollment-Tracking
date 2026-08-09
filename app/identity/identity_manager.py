"""IdentityManager — track_id / person_id / target_id 를 연결하는 단일 소유자.

*** Single Writer 원칙 ***
이 객체의 상태를 변경하는 것은 InferenceWorker 스레드 *한 곳뿐*이다.
RecognitionWorker 는 절대 이 객체를 직접 수정하지 않는다.
    InferenceWorker -> RecognitionRequest Queue -> RecognitionWorker
                    -> RecognitionResult Queue -> InferenceWorker -> IdentityManager
이 구조로 race condition 을 원천 차단한다.

*** 이 PoC 의 최종 성공 기준 ***
등록된 사람이 화면을 나갔다가 다시 들어와 ByteTrack 의 track_id 가 바뀌더라도
얼굴 Recognition 으로 동일한 target_id 를 복구할 수 있어야 한다.
    track_id 7 -> 21 (바뀜)
    target_id 1 -> 1 (유지)   <- REIDENTIFIED 이벤트
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from app.common.types import (
    EventType,
    InferenceEvent,
    MatchResult,
    RecognitionState,
    TrackIdentity,
)
from app.common.utils import get_logger, now_stamp

logger = get_logger(__name__)


@dataclass
class IdentityConfig:
    confirmation_window: int = 5
    confirmation_required: int = 3
    acquire_threshold: float = 0.50
    maintain_threshold: float = 0.40
    score_margin: float = 0.05

    retry_interval_frames: int = 5
    max_attempts_before_backoff: int = 8
    backoff_interval_frames: int = 45

    enable_periodic_revalidation: bool = True
    revalidation_interval_frames: int = 30

    expire_after_frames: int = 45
    purge_after_frames: int = 600

    @classmethod
    def from_config(cls, config, fps: float = 30.0) -> "IdentityConfig":
        rec = config.section("recognition")
        trk = config.section("tracking")
        interval_sec = float(rec.get("revalidation_interval_sec", 1.0))
        fps = fps if fps and fps > 1e-3 else 30.0
        return cls(
            confirmation_window=int(rec.get("confirmation_window", 5)),
            confirmation_required=int(rec.get("confirmation_required", 3)),
            acquire_threshold=float(rec.get("acquire_threshold", 0.50)),
            maintain_threshold=float(rec.get("maintain_threshold", 0.40)),
            score_margin=float(rec.get("score_margin", 0.05)),
            retry_interval_frames=int(rec.get("retry_interval_frames", 5)),
            max_attempts_before_backoff=int(rec.get("max_attempts_before_backoff", 8)),
            backoff_interval_frames=int(rec.get("backoff_interval_frames", 45)),
            enable_periodic_revalidation=bool(rec.get("enable_periodic_revalidation", True)),
            revalidation_interval_frames=max(1, int(round(interval_sec * fps))),
            expire_after_frames=int(trk.get("expire_after_frames", 45)),
            purge_after_frames=int(trk.get("purge_after_frames", 600)),
        )


class IdentityManager:
    """track 별 identity 상태 관리 + target_id 소유권 관리."""

    def __init__(self, config: IdentityConfig, session_id: str = "session"):
        self.cfg = config
        self.session_id = session_id

        # track_id -> TrackIdentity (현재 살아있는 매핑)
        self._identities: dict[int, TrackIdentity] = {}
        # target_id -> track_uid (현재 소유자)
        self._target_owner: dict[int, str] = {}
        # track_uid -> track_id (소유권 확인용 역참조)
        self._uid_to_track: dict[str, int] = {}
        # EXPIRED 되었지만 아직 purge 되지 않은 identity (재등장 추적/REIDENTIFIED 판단용)
        self._retired: dict[str, TrackIdentity] = {}

        self._request_counter = 0
        self._events: list[InferenceEvent] = []

    # ------------------------------------------------------------
    # 조회
    # ------------------------------------------------------------
    def get(self, track_id: int) -> Optional[TrackIdentity]:
        return self._identities.get(int(track_id))

    def active_identities(self) -> list[TrackIdentity]:
        return [i for i in self._identities.values() if i.state != RecognitionState.EXPIRED]

    def all_identities(self) -> list[TrackIdentity]:
        return list(self._identities.values())

    def target_owner(self, target_id: int) -> Optional[str]:
        return self._target_owner.get(int(target_id))

    def drain_events(self) -> list[InferenceEvent]:
        events, self._events = self._events, []
        return events

    # ------------------------------------------------------------
    def _emit(
        self,
        event: EventType,
        frame_index: int,
        identity: Optional[TrackIdentity] = None,
        detail: str = "",
        similarity: Optional[float] = None,
    ) -> None:
        ev = InferenceEvent(
            timestamp=now_stamp(),
            frame_index=frame_index,
            event=event,
            track_id=identity.track_id if identity else None,
            person_id=identity.person_id if identity else None,
            target_id=identity.target_id if identity else None,
            name=identity.name if identity else None,
            similarity=(identity.similarity if identity else 0.0)
            if similarity is None
            else similarity,
            detail=detail,
        )
        self._events.append(ev)
        logger.info("[EVENT] frame=%d %s", frame_index, ev.to_text())

    # ------------------------------------------------------------
    def make_track_uid(self, track_id: int, first_seen_frame: int) -> str:
        """session_id + track_id + first_seen_frame.

        같은 track_id 가 나중에 재사용되어도 uid 는 달라진다.
        늦게 도착한 Recognition 결과를 폐기하는 근거가 된다.
        """
        return f"{self.session_id}_{int(track_id)}_{int(first_seen_frame)}"

    # ------------------------------------------------------------
    # 프레임 업데이트 (InferenceWorker 가 매 프레임 호출)
    # ------------------------------------------------------------
    def observe(
        self,
        track_id: int,
        frame_index: int,
        bbox: Optional[np.ndarray] = None,
    ) -> TrackIdentity:
        """현재 프레임에서 track 이 관측되었음을 알린다. 신규면 생성."""
        track_id = int(track_id)
        identity = self._identities.get(track_id)

        if identity is not None and identity.state == RecognitionState.EXPIRED:
            # 같은 track_id 가 EXPIRED 이후 재사용된 경우 -> 완전히 새 track 으로 취급
            self._retire(identity, frame_index)
            identity = None

        if identity is None:
            uid = self.make_track_uid(track_id, frame_index)
            identity = TrackIdentity(
                track_uid=uid,
                track_id=track_id,
                first_seen_frame=frame_index,
                last_seen_frame=frame_index,
            )
            identity.candidate_scores = _make_deque(self.cfg.confirmation_window)
            self._identities[track_id] = identity
            self._uid_to_track[uid] = track_id
            self._emit(EventType.NEW_TRACK, frame_index, identity)

        identity.last_seen_frame = frame_index
        if bbox is not None:
            identity.last_bbox = np.asarray(bbox, dtype=np.float32)
        return identity

    # ------------------------------------------------------------
    def should_request_recognition(self, identity: TrackIdentity, frame_index: int) -> bool:
        """이 track 에 대해 지금 Recognition 을 요청해야 하는가?

        가장 중요한 조건은 NEW TRACK 이다.
        CONFIRMED 이후에는 매 프레임 실행을 금지한다.
        """
        if identity.recognition_pending:
            return False

        since_last = frame_index - identity.last_request_frame

        if identity.state == RecognitionState.CONFIRMED:
            if not self.cfg.enable_periodic_revalidation:
                return False
            return since_last >= self.cfg.revalidation_interval_frames

        if identity.state == RecognitionState.EXPIRED:
            return False

        # UNKNOWN / CANDIDATE / SUSPECT / CONFLICT
        interval = self.cfg.retry_interval_frames
        if identity.attempts >= self.cfg.max_attempts_before_backoff:
            interval = self.cfg.backoff_interval_frames
        return since_last >= interval

    def mark_requested(self, identity: TrackIdentity, frame_index: int) -> int:
        """요청을 큐에 넣기 직전에 호출. request_id 를 발급한다."""
        identity.recognition_pending = True
        identity.last_request_frame = frame_index
        identity.attempts += 1
        self._request_counter += 1
        return self._request_counter

    def clear_pending(self, track_uid: str) -> None:
        track_id = self._uid_to_track.get(track_uid)
        if track_id is None:
            return
        identity = self._identities.get(track_id)
        if identity is not None and identity.track_uid == track_uid:
            identity.recognition_pending = False

    # ------------------------------------------------------------
    # Recognition 결과 반영 (InferenceWorker 스레드에서만 호출)
    # ------------------------------------------------------------
    def apply_recognition(
        self,
        track_uid: str,
        frame_index: int,
        match: Optional[MatchResult],
        ok: bool = True,
    ) -> Optional[TrackIdentity]:
        """비동기로 돌아온 Recognition 결과를 반영한다.

        track_uid 가 현재 track 과 다르면(오래된 결과) 폐기한다.
        """
        track_id = self._uid_to_track.get(track_uid)
        if track_id is None:
            logger.debug("알 수 없는 track_uid=%s 결과 폐기", track_uid)
            return None

        identity = self._identities.get(track_id)
        if identity is None or identity.track_uid != track_uid:
            logger.debug("오래된 Recognition 결과 폐기: track_uid=%s", track_uid)
            return None

        identity.recognition_pending = False

        if not ok or match is None:
            return identity

        identity.last_match = match

        # 최근 결과 이력에 기록 (거절된 경우 person_id=None)
        person_id = match.person_id if match.accepted else None
        identity.candidate_scores.append((person_id, float(match.score)))

        if match.accepted and match.person_id:
            self._handle_positive(identity, match, frame_index)
        else:
            self._handle_negative(identity, match, frame_index)

        return identity

    # ------------------------------------------------------------
    def _handle_positive(
        self, identity: TrackIdentity, match: MatchResult, frame_index: int
    ) -> None:
        # 이미 CONFIRMED 이고 동일 인물이면 유지만 한다
        if (
            identity.state == RecognitionState.CONFIRMED
            and identity.person_id == match.person_id
        ):
            identity.similarity = match.score
            identity.last_confirmed_frame = frame_index
            return

        # CONFIRMED 인데 다른 사람이 나왔다면 즉시 뒤집지 않고 SUSPECT 로만 둔다
        if (
            identity.state == RecognitionState.CONFIRMED
            and identity.person_id != match.person_id
        ):
            if not self._confirmation_reached(identity, match.person_id):
                identity.state = RecognitionState.SUSPECT
                return
            # 충분히 반복되면 소유권 이전을 진행한다
            self._release_target(identity)

        identity.candidate_person_id = match.person_id
        identity.similarity = match.score

        if not self._confirmation_reached(identity, match.person_id):
            if identity.state in (RecognitionState.UNKNOWN, RecognitionState.SUSPECT):
                identity.state = RecognitionState.CANDIDATE
                self._emit(
                    EventType.IDENTITY_CANDIDATE,
                    frame_index,
                    identity,
                    detail=f"candidate={match.person_id} score={match.score:.3f}",
                    similarity=match.score,
                )
            return

        # ---- 승격 조건 충족: CONFIRMED ----
        self._confirm(identity, match, frame_index)

    def _confirmation_reached(self, identity: TrackIdentity, person_id: str) -> bool:
        """최근 window 개의 유효 결과 중 동일 person_id 가 required 회 이상인가?
        그리고 그 결과들의 평균 similarity 가 acquire_threshold 이상인가?
        """
        recent = list(identity.candidate_scores)[-self.cfg.confirmation_window:]
        hits = [s for pid, s in recent if pid == person_id]
        if len(hits) < self.cfg.confirmation_required:
            return False
        return float(np.mean(hits)) >= self.cfg.acquire_threshold

    # ------------------------------------------------------------
    def _confirm(
        self, identity: TrackIdentity, match: MatchResult, frame_index: int
    ) -> None:
        target_id = match.target_id
        assert match.person_id is not None

        # ---- target_id 중복 소유 검사 ----
        if target_id is not None:
            owner_uid = self._target_owner.get(int(target_id))
            if owner_uid and owner_uid != identity.track_uid:
                owner_track = self._uid_to_track.get(owner_uid)
                owner = self._identities.get(owner_track) if owner_track is not None else None

                owner_active = (
                    owner is not None
                    and owner.track_uid == owner_uid
                    and owner.state != RecognitionState.EXPIRED
                    and (frame_index - owner.last_seen_frame) <= self.cfg.expire_after_frames
                )

                if owner_active:
                    # 두 track 이 동시에 화면에 존재하며 같은 target 을 주장 -> CONFLICT
                    identity.state = RecognitionState.CONFLICT
                    identity.similarity = match.score
                    identity.candidate_person_id = match.person_id
                    self._emit(
                        EventType.IDENTITY_CONFLICT,
                        frame_index,
                        identity,
                        detail=(
                            f"target_id={target_id} 를 track {owner.track_id} 와 "
                            f"track {identity.track_id} 가 동시에 주장 "
                            f"(기존 score={owner.similarity:.3f}, 신규 score={match.score:.3f})"
                        ),
                        similarity=match.score,
                    )
                    return

                # 기존 소유자가 EXPIRED/오래 안 보임 -> 소유권 정상 이전 (재식별)
                if owner is not None:
                    old_track_id = owner.track_id
                    self._strip_identity(owner)
                else:
                    retired = self._retired.get(owner_uid)
                    old_track_id = retired.track_id if retired else None

                self._assign(identity, match, frame_index)
                self._emit(
                    EventType.REIDENTIFIED,
                    frame_index,
                    identity,
                    detail=(
                        f"old_track_id={old_track_id} new_track_id={identity.track_id} "
                        f"target_id={target_id} person_id={match.person_id}"
                    ),
                    similarity=match.score,
                )
                self._emit(
                    EventType.IDENTITY_CONFIRMED,
                    frame_index,
                    identity,
                    similarity=match.score,
                )
                return

        # ---- 신규 확정 ----
        self._assign(identity, match, frame_index)
        self._emit(
            EventType.IDENTITY_CONFIRMED, frame_index, identity, similarity=match.score
        )

    def _assign(
        self, identity: TrackIdentity, match: MatchResult, frame_index: int
    ) -> None:
        identity.person_id = match.person_id
        identity.target_id = match.target_id
        identity.name = match.name
        identity.state = RecognitionState.CONFIRMED
        identity.similarity = float(match.score)
        identity.candidate_person_id = match.person_id
        identity.last_confirmed_frame = frame_index
        if match.target_id is not None:
            self._target_owner[int(match.target_id)] = identity.track_uid

    def _strip_identity(self, identity: TrackIdentity) -> None:
        """identity 에서 인물 연결만 제거 (track 자체는 유지)."""
        self._release_target(identity)
        identity.person_id = None
        identity.target_id = None
        identity.name = None
        identity.candidate_person_id = None
        identity.similarity = 0.0
        if identity.state != RecognitionState.EXPIRED:
            identity.state = RecognitionState.UNKNOWN

    def _release_target(self, identity: TrackIdentity) -> None:
        if identity.target_id is None:
            return
        tid = int(identity.target_id)
        if self._target_owner.get(tid) == identity.track_uid:
            del self._target_owner[tid]

    # ------------------------------------------------------------
    def _handle_negative(
        self, identity: TrackIdentity, match: MatchResult, frame_index: int
    ) -> None:
        if identity.state == RecognitionState.CONFIRMED:
            # 유지 임계값 아래로 떨어지면 SUSPECT 로 강등 (즉시 삭제하지 않는다)
            if match.score < self.cfg.maintain_threshold:
                identity.state = RecognitionState.SUSPECT
                identity.similarity = match.score
            return

        if identity.state == RecognitionState.SUSPECT:
            # SUSPECT 상태에서 window 가 모두 실패하면 UNKNOWN 으로 되돌린다
            recent = list(identity.candidate_scores)[-self.cfg.confirmation_window:]
            if len(recent) >= self.cfg.confirmation_window and all(
                pid is None for pid, _ in recent
            ):
                self._strip_identity(identity)
                self._emit(EventType.UNKNOWN, frame_index, identity,
                           detail="확정된 인물이 더 이상 매칭되지 않음")
            return

        identity.similarity = match.score
        if identity.state == RecognitionState.UNKNOWN and identity.attempts == 1:
            self._emit(
                EventType.UNKNOWN,
                frame_index,
                identity,
                detail=f"best={match.score:.3f} (threshold={self.cfg.acquire_threshold:.2f})",
                similarity=match.score,
            )
        elif identity.state == RecognitionState.CANDIDATE:
            recent = list(identity.candidate_scores)[-self.cfg.confirmation_window:]
            if len(recent) >= self.cfg.confirmation_window and all(
                pid is None for pid, _ in recent
            ):
                identity.state = RecognitionState.UNKNOWN
                identity.candidate_person_id = None

    # ------------------------------------------------------------
    # 만료 처리
    # ------------------------------------------------------------
    def update_frame(self, frame_index: int, seen_track_ids: Iterable[int]) -> None:
        """매 프레임 마지막에 호출. 안 보이는 track 을 EXPIRED 로 전환/정리한다.

        Tracker Lost 와 Recognition State 를 섞지 않는다.
        현재 프레임에 track_id 가 없다고 즉시 identity 를 지우지 않는다.
        expire_after_frames 동안은 매핑을 그대로 유지한다.
        """
        seen = {int(t) for t in seen_track_ids}
        for track_id, identity in list(self._identities.items()):
            if track_id in seen:
                continue
            age = frame_index - identity.last_seen_frame
            if identity.state != RecognitionState.EXPIRED and age > self.cfg.expire_after_frames:
                identity.state = RecognitionState.EXPIRED
                identity.recognition_pending = False
                self._emit(
                    EventType.TRACK_EXPIRED,
                    frame_index,
                    identity,
                    detail=f"{age} 프레임 동안 미검출",
                )
            if age > self.cfg.purge_after_frames:
                self._retire(identity, frame_index)

    def _retire(self, identity: TrackIdentity, frame_index: int) -> None:
        """메모리에서 제거. target_id 소유권은 유지하지 않는다.

        (소유권이 남아 있으면 재등장 시 CONFLICT 로 오판할 수 있다.
         단, _retired 에 보관해서 REIDENTIFIED 이벤트의 old_track_id 를 알 수 있게 한다.)
        """
        self._release_target(identity)
        self._identities.pop(identity.track_id, None)
        self._uid_to_track.pop(identity.track_uid, None)
        self._retired[identity.track_uid] = identity
        if len(self._retired) > 512:
            # 오래된 것부터 제거
            for uid in list(self._retired.keys())[:256]:
                self._retired.pop(uid, None)

    # ------------------------------------------------------------
    def reset(self, session_id: Optional[str] = None) -> None:
        self._identities.clear()
        self._target_owner.clear()
        self._uid_to_track.clear()
        self._retired.clear()
        self._events.clear()
        self._request_counter = 0
        if session_id:
            self.session_id = session_id

    def summary(self) -> dict:
        active = self.active_identities()
        return {
            "tracks": len(self._identities),
            "active": len(active),
            "confirmed": sum(1 for i in active if i.state == RecognitionState.CONFIRMED),
            "targets_owned": len(self._target_owner),
        }


def _make_deque(maxlen: int):
    from collections import deque

    # window 보다 넉넉하게 잡아두면 SUSPECT 판정 등에 여유가 생긴다
    return deque(maxlen=max(8, maxlen * 3))
