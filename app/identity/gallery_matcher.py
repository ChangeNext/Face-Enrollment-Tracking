"""Gallery matching.

모든 embedding 이 L2 normalized 이므로 cosine similarity = dot product.
Gallery 규모가 매우 작으므로 FAISS 를 쓰지 않는다. NumPy matmul 만 사용.

person score 계산:
    scores = person_embeddings @ query          # (N,)
    person_score = 상위 K개 score 의 평균        # K = min(top_k, N)

winner 판정:
    winner_score >= acquire_threshold
    AND (winner_score - second_score) >= score_margin

주의: threshold 는 절대 universal 값이 아니다. config.yaml 에서 관리하고
      PoC 영상으로 반드시 재튜닝해야 한다.
"""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np

from app.common.types import MatchResult
from app.common.utils import get_logger

logger = get_logger(__name__)


class GalleryMatcher:
    """메모리에 preload 된 gallery 에 대해 cosine similarity 매칭을 수행."""

    def __init__(
        self,
        acquire_threshold: float = 0.50,
        maintain_threshold: float = 0.40,
        score_margin: float = 0.05,
        top_k: int = 3,
    ):
        self.acquire_threshold = float(acquire_threshold)
        self.maintain_threshold = float(maintain_threshold)
        self.score_margin = float(score_margin)
        self.top_k = int(top_k)

        self._lock = threading.RLock()
        self._matrices: dict[str, np.ndarray] = {}
        self._meta: dict[str, tuple[int, str]] = {}   # person_id -> (target_id, name)

    # ------------------------------------------------------------
    @classmethod
    def from_config(cls, config) -> "GalleryMatcher":
        rec = config.section("recognition")
        return cls(
            acquire_threshold=float(rec.get("acquire_threshold", 0.50)),
            maintain_threshold=float(rec.get("maintain_threshold", 0.40)),
            score_margin=float(rec.get("score_margin", 0.05)),
            top_k=int(rec.get("top_k", 3)),
        )

    # ------------------------------------------------------------
    def load(self, gallery: dict) -> None:
        """GalleryDB.load_gallery() 결과를 받아 메모리에 적재."""
        persons = gallery.get("persons", {})
        matrices = gallery.get("matrices", {})
        with self._lock:
            self._matrices = {
                pid: np.ascontiguousarray(mat, dtype=np.float32)
                for pid, mat in matrices.items()
                if mat is not None and mat.size > 0
            }
            self._meta = {
                pid: (p.target_id, p.name)
                for pid, p in persons.items()
                if pid in self._matrices
            }
        logger.info(
            "Matcher 적재 완료: %d명 / %d embedding",
            len(self._matrices),
            sum(m.shape[0] for m in self._matrices.values()),
        )

    def load_from_db(self, db) -> None:
        self.load(db.load_gallery())

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return not self._matrices

    @property
    def person_count(self) -> int:
        with self._lock:
            return len(self._matrices)

    def person_info(self, person_id: str) -> Optional[tuple[int, str]]:
        with self._lock:
            return self._meta.get(person_id)

    # ------------------------------------------------------------
    def person_scores(self, query: np.ndarray) -> list[tuple[str, str, float]]:
        """모든 인물에 대한 score 를 내림차순으로 반환. [(person_id, name, score), ...]"""
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        with self._lock:
            matrices = list(self._matrices.items())
            meta = dict(self._meta)

        results: list[tuple[str, str, float]] = []
        for pid, mat in matrices:
            if mat.shape[1] != q.shape[0]:
                logger.warning(
                    "차원 불일치: %s 는 %d-D, query 는 %d-D. 건너뜁니다.",
                    pid, mat.shape[1], q.shape[0],
                )
                continue
            sims = mat @ q                                  # cosine similarity
            k = min(self.top_k, sims.shape[0])
            if k <= 0:
                continue
            # 상위 k개 평균
            top = np.partition(sims, -k)[-k:] if k < sims.shape[0] else sims
            score = float(np.mean(top))
            name = meta.get(pid, (None, pid))[1]
            results.append((pid, name, score))

        results.sort(key=lambda t: t[2], reverse=True)
        return results

    # ------------------------------------------------------------
    def match(self, query: np.ndarray, threshold: Optional[float] = None) -> MatchResult:
        """query embedding 1개를 gallery 전체와 매칭.

        threshold 를 주면 acquire_threshold 대신 사용한다.
        (이미 CONFIRMED 인 track 의 재검증에는 maintain_threshold 를 쓴다)
        """
        thr = self.acquire_threshold if threshold is None else float(threshold)
        scores = self.person_scores(query)

        if not scores:
            return MatchResult(
                person_id=None, target_id=None, name="Unknown",
                score=0.0, accepted=False, all_scores=[],
            )

        win_pid, win_name, win_score = scores[0]
        second_pid, second_score = (None, 0.0)
        if len(scores) > 1:
            second_pid, _, second_score = scores[1]

        margin = win_score - second_score if len(scores) > 1 else win_score
        # 인물이 1명뿐이면 margin 조건은 자동 통과로 본다
        margin_ok = (len(scores) == 1) or (margin >= self.score_margin)
        accepted = bool(win_score >= thr and margin_ok)

        with self._lock:
            target_id = self._meta.get(win_pid, (None, None))[0]

        if accepted:
            return MatchResult(
                person_id=win_pid,
                target_id=target_id,
                name=win_name,
                score=float(win_score),
                second_person_id=second_pid,
                second_score=float(second_score),
                margin=float(margin),
                accepted=True,
                all_scores=scores,
            )

        # 거절 — 하지만 Debug View 를 위해 winner 정보는 남긴다
        return MatchResult(
            person_id=None,
            target_id=None,
            name="Unknown",
            score=float(win_score),
            second_person_id=second_pid,
            second_score=float(second_score),
            margin=float(margin),
            accepted=False,
            all_scores=scores,
        )
