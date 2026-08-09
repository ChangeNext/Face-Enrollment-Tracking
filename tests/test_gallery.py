"""Gallery DB 테스트.

PoC 테스트 시나리오 1~3 을 자동화한다.
    Test 1. 인물 A 등록 (유재석, target_id=1)
    Test 2. 인물 B 등록 (조세호, target_id=2)
    Test 3. 동일 target_id 로 다른 사람 등록 시도 -> 실패해야 함
"""
from __future__ import annotations

import numpy as np
import pytest

from app.common.types import EnrollmentCandidate, Pose
from app.identity.gallery_db import DuplicateTargetIdError, GalleryDB


@pytest.fixture
def db(tmp_path):
    database = GalleryDB(tmp_path / "gallery.db")
    yield database
    database.close()


def make_candidates(rng, count_per_pose: int = 5) -> list[EnrollmentCandidate]:
    center = rng.normal(size=512).astype(np.float32)
    center /= np.linalg.norm(center)
    candidates = []
    frame = 0
    for pose in (Pose.LEFT, Pose.FRONTAL, Pose.RIGHT):
        for _ in range(count_per_pose):
            vec = center + rng.normal(scale=0.15, size=512).astype(np.float32)
            vec /= np.linalg.norm(vec)
            frame += 6
            candidates.append(
                EnrollmentCandidate(
                    frame_index=frame,
                    embedding=vec.astype(np.float32),
                    pose=pose,
                    yaw_proxy=0.0,
                    quality_score=0.7,
                    detection_confidence=0.9,
                )
            )
    return candidates


# ------------------------------------------------------------
def test_schema_is_created(db):
    stats = db.stats()
    assert stats == {"persons": 0, "embeddings": 0}


def test_person_id_autoincrement(db, rng):
    assert db.next_person_id() == "person_001"
    db.add_person_with_embeddings("person_001", 1, "유재석", make_candidates(rng))
    assert db.next_person_id() == "person_002"


def test_1_enroll_person_a(db, rng):
    """Test 1: 유재석 / target_id=1 등록 -> person_001, embedding 9~15개"""
    candidates = make_candidates(rng, 5)
    record = db.add_person_with_embeddings(
        "person_001", 1, "유재석", candidates, source_video="a.mp4"
    )

    assert record.person_id == "person_001"
    assert record.target_id == 1

    persons = db.list_persons()
    assert len(persons) == 1
    p = persons[0]
    assert p.name == "유재석"
    assert p.target_id == 1
    assert 9 <= p.embedding_count <= 15
    assert p.left_count == 5
    assert p.frontal_count == 5
    assert p.right_count == 5


def test_2_enroll_person_b(db, rng):
    """Test 2: 조세호 / target_id=2 등록"""
    db.add_person_with_embeddings("person_001", 1, "유재석", make_candidates(rng))
    db.add_person_with_embeddings("person_002", 2, "조세호", make_candidates(rng))

    persons = {p.target_id: p for p in db.list_persons()}
    assert set(persons) == {1, 2}
    assert persons[2].name == "조세호"
    assert persons[2].person_id == "person_002"


def test_3_duplicate_target_id_is_rejected(db, rng):
    """Test 3: 같은 target_id 로 다른 사람 등록 시도 -> 반드시 실패"""
    db.add_person_with_embeddings("person_001", 1, "유재석", make_candidates(rng))

    with pytest.raises(DuplicateTargetIdError):
        db.add_person_with_embeddings("person_002", 1, "다른사람", make_candidates(rng))

    # 실패한 등록이 부분 반영되지 않아야 한다 (트랜잭션 롤백)
    assert db.stats()["persons"] == 1
    assert db.get_person("person_002") is None


def test_duplicate_name_is_allowed(db, rng):
    db.add_person_with_embeddings("person_001", 1, "유재석", make_candidates(rng))
    assert db.name_exists("유재석")
    # 같은 이름 + 다른 target_id 는 허용된다 (동명이인)
    db.add_person_with_embeddings("person_002", 2, "유재석", make_candidates(rng))
    assert db.stats()["persons"] == 2


def test_embedding_roundtrip_preserves_values(db, rng):
    candidates = make_candidates(rng, 3)
    db.add_person_with_embeddings("person_001", 1, "유재석", candidates)

    records = db.get_embeddings("person_001")
    assert len(records) == 9
    for original, loaded in zip(candidates, records):
        assert loaded.embedding.dtype == np.float32
        assert loaded.embedding.shape == (512,)
        np.testing.assert_allclose(loaded.embedding, original.embedding, rtol=0, atol=0)


def test_wrong_dimension_is_rejected(db, rng):
    db.add_person("person_001", 1, "유재석")
    with pytest.raises(ValueError):
        db.add_embedding("person_001", np.zeros(256, dtype=np.float32), "FRONTAL")


def test_nan_embedding_is_rejected(db):
    db.add_person("person_001", 1, "유재석")
    bad = np.zeros(512, dtype=np.float32)
    bad[0] = np.nan
    with pytest.raises(ValueError):
        db.add_embedding("person_001", bad, "FRONTAL")


def test_load_gallery_shapes(db, rng):
    db.add_person_with_embeddings("person_001", 1, "유재석", make_candidates(rng, 5))
    db.add_person_with_embeddings("person_002", 2, "조세호", make_candidates(rng, 4))

    gallery = db.load_gallery()
    assert gallery["matrices"]["person_001"].shape == (15, 512)
    assert gallery["matrices"]["person_002"].shape == (12, 512)
    for mat in gallery["matrices"].values():
        norms = np.linalg.norm(mat, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)


def test_load_gallery_renormalizes_bad_norm(db, rng, caplog):
    db.add_person("person_001", 1, "유재석")
    vec = rng.normal(size=512).astype(np.float32)
    vec /= np.linalg.norm(vec)
    db.add_embedding("person_001", (vec * 7.5).astype(np.float32), "FRONTAL")

    gallery = db.load_gallery()
    mat = gallery["matrices"]["person_001"]
    np.testing.assert_allclose(np.linalg.norm(mat[0]), 1.0, atol=1e-5)


def test_delete_person_cascades(db, rng):
    db.add_person_with_embeddings("person_001", 1, "유재석", make_candidates(rng))
    assert db.stats()["embeddings"] == 15

    assert db.delete_person("person_001") is True
    assert db.stats() == {"persons": 0, "embeddings": 0}
    # 삭제 후 같은 target_id 를 재사용할 수 있어야 한다
    assert db.target_id_exists(1) is False


def test_empty_candidates_rejected(db):
    with pytest.raises(ValueError):
        db.add_person_with_embeddings("person_001", 1, "유재석", [])
