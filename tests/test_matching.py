"""Gallery matching 테스트 (PoC 개발 순서 Phase 4)."""
from __future__ import annotations

import numpy as np
import pytest

from app.common.types import EnrollmentCandidate, Pose
from app.identity.gallery_db import GalleryDB
from app.identity.gallery_matcher import GalleryMatcher
from tests.conftest import make_unit_vectors


@pytest.fixture
def matcher():
    return GalleryMatcher(
        acquire_threshold=0.50, maintain_threshold=0.40, score_margin=0.05, top_k=3
    )


def build_gallery(rng, specs):
    """specs: [(person_id, target_id, name, n_embeddings, center)] -> gallery dict"""
    persons = {}
    matrices = {}
    centers = {}

    class _P:
        def __init__(self, person_id, target_id, name):
            self.person_id = person_id
            self.target_id = target_id
            self.name = name
            self.embedding_count = 0

    for person_id, target_id, name, n, center in specs:
        vecs, c = make_unit_vectors(rng, n, center=center, spread=0.03)
        matrices[person_id] = vecs
        persons[person_id] = _P(person_id, target_id, name)
        centers[person_id] = c
    return {"persons": persons, "matrices": matrices}, centers


# ------------------------------------------------------------
def test_empty_gallery_returns_unknown(matcher):
    assert matcher.is_empty
    result = matcher.match(np.ones(512, dtype=np.float32) / np.sqrt(512))
    assert result.accepted is False
    assert result.person_id is None
    assert result.name == "Unknown"


def test_cosine_similarity_uses_dot_product(matcher, rng):
    """모든 embedding 이 L2 정규화되어 있으므로 dot product = cosine similarity."""
    vec = rng.normal(size=512).astype(np.float32)
    vec /= np.linalg.norm(vec)

    class _P:
        person_id, target_id, name, embedding_count = "person_001", 1, "유재석", 1

    matcher.load({"persons": {"person_001": _P()}, "matrices": {"person_001": vec[None, :]}})
    scores = matcher.person_scores(vec)
    assert len(scores) == 1
    assert scores[0][2] == pytest.approx(1.0, abs=1e-5)


def test_matches_correct_person(matcher, rng):
    gallery, centers = build_gallery(
        rng,
        [
            ("person_001", 1, "유재석", 15, None),
            ("person_002", 2, "조세호", 12, None),
        ],
    )
    matcher.load(gallery)

    result = matcher.match(centers["person_001"])
    assert result.accepted is True
    assert result.person_id == "person_001"
    assert result.target_id == 1
    assert result.name == "유재석"
    assert result.score > 0.5


def test_second_best_and_margin_are_reported(matcher, rng):
    gallery, centers = build_gallery(
        rng,
        [
            ("person_001", 1, "유재석", 15, None),
            ("person_002", 2, "조세호", 12, None),
            ("person_003", 3, "박명수", 9, None),
        ],
    )
    matcher.load(gallery)

    result = matcher.match(centers["person_002"])
    assert result.person_id == "person_002"
    assert result.second_person_id in ("person_001", "person_003")
    assert result.margin == pytest.approx(result.score - result.second_score, abs=1e-6)
    assert len(result.all_scores) == 3
    # all_scores 는 내림차순
    values = [s for _, _, s in result.all_scores]
    assert values == sorted(values, reverse=True)


def test_unknown_person_is_rejected(matcher, rng):
    gallery, _ = build_gallery(rng, [("person_001", 1, "유재석", 15, None)])
    matcher.load(gallery)

    stranger = rng.normal(size=512).astype(np.float32)
    stranger /= np.linalg.norm(stranger)
    result = matcher.match(stranger)

    assert result.accepted is False
    assert result.person_id is None
    assert result.target_id is None
    assert result.name == "Unknown"


def test_threshold_gate(rng):
    """acquire_threshold 를 올리면 같은 query 가 거절되어야 한다."""
    gallery, centers = build_gallery(rng, [("person_001", 1, "유재석", 10, None)])

    lenient = GalleryMatcher(acquire_threshold=0.30, score_margin=0.0, top_k=3)
    lenient.load(gallery)
    assert lenient.match(centers["person_001"]).accepted is True

    strict = GalleryMatcher(acquire_threshold=0.999, score_margin=0.0, top_k=3)
    strict.load(gallery)
    assert strict.match(centers["person_001"]).accepted is False


def test_margin_gate_rejects_ambiguous_match(rng):
    """1위와 2위가 거의 같은 점수면 margin 조건에서 거절되어야 한다."""
    center = rng.normal(size=512).astype(np.float32)
    center /= np.linalg.norm(center)

    class _P:
        def __init__(self, pid, tid, name):
            self.person_id, self.target_id, self.name = pid, tid, name
            self.embedding_count = 0

    # 두 사람의 embedding 을 사실상 동일하게 만든다 (쌍둥이 상황)
    vecs_a, _ = make_unit_vectors(rng, 8, center=center, spread=0.01)
    vecs_b, _ = make_unit_vectors(rng, 8, center=center, spread=0.01)
    gallery = {
        "persons": {"person_001": _P("person_001", 1, "A"), "person_002": _P("person_002", 2, "B")},
        "matrices": {"person_001": vecs_a, "person_002": vecs_b},
    }

    m = GalleryMatcher(acquire_threshold=0.30, score_margin=0.15, top_k=3)
    m.load(gallery)
    result = m.match(center)
    assert result.score > 0.30          # threshold 는 통과하지만
    assert result.margin < 0.15         # margin 이 부족해서
    assert result.accepted is False     # 거절된다


def test_single_person_gallery_ignores_margin(rng):
    """인물이 1명뿐이면 2위가 없으므로 margin 조건은 통과로 본다."""
    gallery, centers = build_gallery(rng, [("person_001", 1, "유재석", 10, None)])
    m = GalleryMatcher(acquire_threshold=0.40, score_margin=0.9, top_k=3)
    m.load(gallery)
    assert m.match(centers["person_001"]).accepted is True


def test_top_k_averaging(rng):
    """person_score 는 상위 K개 similarity 의 평균이다."""
    center = rng.normal(size=512).astype(np.float32)
    center /= np.linalg.norm(center)
    near, _ = make_unit_vectors(rng, 3, center=center, spread=0.02)
    far, _ = make_unit_vectors(rng, 7, center=center, spread=0.9)
    mat = np.vstack([near, far]).astype(np.float32)

    class _P:
        person_id, target_id, name, embedding_count = "person_001", 1, "A", 10

    m = GalleryMatcher(acquire_threshold=0.0, score_margin=0.0, top_k=3)
    m.load({"persons": {"person_001": _P()}, "matrices": {"person_001": mat}})

    sims = mat @ center
    expected = float(np.mean(np.sort(sims)[-3:]))
    assert m.person_scores(center)[0][2] == pytest.approx(expected, abs=1e-6)


def test_load_from_real_db(tmp_path, rng):
    """DB -> matcher preload 경로가 실제로 동작하는지."""
    db = GalleryDB(tmp_path / "g.db")
    try:
        vecs, center = make_unit_vectors(rng, 9, spread=0.03)
        candidates = [
            EnrollmentCandidate(
                frame_index=i * 6,
                embedding=vecs[i],
                pose=[Pose.LEFT, Pose.FRONTAL, Pose.RIGHT][i % 3],
                yaw_proxy=0.0,
                quality_score=0.8,
                detection_confidence=0.9,
            )
            for i in range(9)
        ]
        db.add_person_with_embeddings("person_001", 1, "유재석", candidates)

        m = GalleryMatcher(acquire_threshold=0.4, score_margin=0.05, top_k=3)
        m.load_from_db(db)
        assert m.person_count == 1

        result = m.match(center)
        assert result.accepted is True
        assert result.target_id == 1
    finally:
        db.close()
