"""SQLite Gallery DB.

Vector DB 를 쓰지 않는다. Gallery 규모가 매우 작으므로 SQLite + NumPy 로 충분하다.

schema
------
persons
    person_id    TEXT PRIMARY KEY     내부 자동 생성 (person_001, person_002, ...)
    target_id    INTEGER UNIQUE       사용자가 직접 지정한 영구 ID
    name         TEXT
    created_at   TEXT
    source_video TEXT

embeddings
    id                   INTEGER PK AUTOINCREMENT
    person_id            TEXT -> persons.person_id
    pose                 TEXT (LEFT/FRONTAL/RIGHT)
    embedding            BLOB  (np.float32 512개, tobytes())
    embedding_dim        INTEGER
    quality_score        REAL
    yaw_proxy            REAL
    detection_confidence REAL
    frame_index          INTEGER
    preview_path         TEXT
"""
from __future__ import annotations

import re
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from app.common.types import EnrollmentCandidate, Pose
from app.common.utils import EPS, get_logger, now_stamp, resolve_path

logger = get_logger(__name__)

EMBEDDING_DIM = 512


class DuplicateTargetIdError(ValueError):
    """이미 존재하는 target_id 로 등록을 시도했을 때."""


@dataclass
class PersonRecord:
    person_id: str
    target_id: int
    name: str
    created_at: str
    source_video: str = ""
    embedding_count: int = 0
    left_count: int = 0
    frontal_count: int = 0
    right_count: int = 0


@dataclass
class EmbeddingRecord:
    id: int
    person_id: str
    pose: str
    embedding: np.ndarray
    quality_score: float
    yaw_proxy: float
    detection_confidence: float
    frame_index: int
    preview_path: str


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS persons (
    person_id    TEXT PRIMARY KEY,
    target_id    INTEGER UNIQUE NOT NULL,
    name         TEXT NOT NULL,
    created_at   TEXT,
    source_video TEXT
);

CREATE TABLE IF NOT EXISTS embeddings (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id            TEXT NOT NULL,
    pose                 TEXT,
    embedding            BLOB NOT NULL,
    embedding_dim        INTEGER,
    quality_score        REAL,
    yaw_proxy            REAL,
    detection_confidence REAL,
    frame_index          INTEGER,
    preview_path         TEXT,
    FOREIGN KEY (person_id) REFERENCES persons(person_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_embeddings_person ON embeddings(person_id);
CREATE INDEX IF NOT EXISTS idx_persons_target ON persons(target_id);
"""


class GalleryDB:
    """스레드 안전한 SQLite gallery 저장소.

    PySide 워커 스레드에서도 쓰이므로 내부 Lock 으로 직렬화한다.
    (check_same_thread=False + Lock)
    """

    def __init__(self, db_path: str | Path):
        self.db_path = resolve_path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._create_schema()
        logger.info("Gallery DB 열기: %s", self.db_path)

    # ------------------------------------------------------------
    def _create_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass

    # ------------------------------------------------------------
    # person_id 생성
    # ------------------------------------------------------------
    def next_person_id(self) -> str:
        """person_001, person_002 ... 형태로 다음 ID 를 만든다."""
        with self._lock:
            rows = self._conn.execute("SELECT person_id FROM persons").fetchall()
        max_n = 0
        pattern = re.compile(r"^person_(\d+)$")
        for r in rows:
            m = pattern.match(r["person_id"])
            if m:
                max_n = max(max_n, int(m.group(1)))
        return f"person_{max_n + 1:03d}"

    # ------------------------------------------------------------
    # 조회
    # ------------------------------------------------------------
    def target_id_exists(self, target_id: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM persons WHERE target_id = ?", (int(target_id),)
            ).fetchone()
        return row is not None

    def get_person_by_target_id(self, target_id: int) -> Optional[PersonRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM persons WHERE target_id = ?", (int(target_id),)
            ).fetchone()
        return self._row_to_person(row) if row else None

    def get_person(self, person_id: str) -> Optional[PersonRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM persons WHERE person_id = ?", (person_id,)
            ).fetchone()
        return self._row_to_person(row) if row else None

    def name_exists(self, name: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM persons WHERE name = ?", (name,)
            ).fetchone()
        return row is not None

    def list_persons(self) -> list[PersonRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM persons ORDER BY target_id ASC"
            ).fetchall()
            counts = self._conn.execute(
                "SELECT person_id, pose, COUNT(*) AS c "
                "FROM embeddings GROUP BY person_id, pose"
            ).fetchall()

        by_person: dict[str, dict[str, int]] = {}
        for c in counts:
            by_person.setdefault(c["person_id"], {})[c["pose"] or ""] = int(c["c"])

        persons = []
        for row in rows:
            p = self._row_to_person(row)
            pc = by_person.get(p.person_id, {})
            p.left_count = pc.get(Pose.LEFT.value, 0)
            p.frontal_count = pc.get(Pose.FRONTAL.value, 0)
            p.right_count = pc.get(Pose.RIGHT.value, 0)
            p.embedding_count = sum(pc.values())
            persons.append(p)
        return persons

    @staticmethod
    def _row_to_person(row: sqlite3.Row) -> PersonRecord:
        return PersonRecord(
            person_id=row["person_id"],
            target_id=int(row["target_id"]),
            name=row["name"],
            created_at=row["created_at"] or "",
            source_video=row["source_video"] or "",
        )

    # ------------------------------------------------------------
    # 등록
    # ------------------------------------------------------------
    def add_person(
        self,
        person_id: str,
        target_id: int,
        name: str,
        source_video: str = "",
        created_at: Optional[str] = None,
    ) -> PersonRecord:
        target_id = int(target_id)
        with self._lock:
            if self.target_id_exists(target_id):
                existing = self.get_person_by_target_id(target_id)
                raise DuplicateTargetIdError(
                    f"고정 ID {target_id} 는 이미 '{existing.name}'"
                    f"({existing.person_id}) 에게 사용 중입니다. 다른 ID를 입력하세요."
                )
            created = created_at or now_stamp()
            self._conn.execute(
                "INSERT INTO persons (person_id, target_id, name, created_at, source_video) "
                "VALUES (?,?,?,?,?)",
                (person_id, target_id, name, created, source_video),
            )
            self._conn.commit()
        logger.info(
            "인물 등록: person_id=%s target_id=%d name=%s", person_id, target_id, name
        )
        return PersonRecord(person_id, target_id, name, created, source_video)

    def add_embedding(
        self,
        person_id: str,
        embedding: np.ndarray,
        pose: str,
        quality_score: float = 0.0,
        yaw_proxy: float = 0.0,
        detection_confidence: float = 0.0,
        frame_index: int = -1,
        preview_path: str = "",
    ) -> int:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != EMBEDDING_DIM:
            raise ValueError(
                f"embedding 차원이 {vec.shape[0]} 입니다. {EMBEDDING_DIM} 이어야 합니다."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError("embedding 에 NaN/Inf 가 있습니다.")

        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO embeddings "
                "(person_id, pose, embedding, embedding_dim, quality_score, yaw_proxy, "
                " detection_confidence, frame_index, preview_path) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    person_id,
                    pose,
                    vec.tobytes(),
                    EMBEDDING_DIM,
                    float(quality_score),
                    float(yaw_proxy),
                    float(detection_confidence),
                    int(frame_index),
                    preview_path,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def add_person_with_embeddings(
        self,
        person_id: str,
        target_id: int,
        name: str,
        candidates: Iterable[EnrollmentCandidate],
        source_video: str = "",
    ) -> PersonRecord:
        """인물 + embedding 을 하나의 트랜잭션으로 등록한다."""
        candidates = list(candidates)
        if not candidates:
            raise ValueError("등록할 embedding 이 하나도 없습니다.")

        target_id = int(target_id)
        with self._lock:
            if self.target_id_exists(target_id):
                existing = self.get_person_by_target_id(target_id)
                raise DuplicateTargetIdError(
                    f"고정 ID {target_id} 는 이미 '{existing.name}'"
                    f"({existing.person_id}) 에게 사용 중입니다. 다른 ID를 입력하세요."
                )
            created = now_stamp()
            try:
                self._conn.execute("BEGIN")
                self._conn.execute(
                    "INSERT INTO persons "
                    "(person_id, target_id, name, created_at, source_video) VALUES (?,?,?,?,?)",
                    (person_id, target_id, name, created, source_video),
                )
                for c in candidates:
                    vec = np.asarray(c.embedding, dtype=np.float32).reshape(-1)
                    if vec.shape[0] != EMBEDDING_DIM or not np.all(np.isfinite(vec)):
                        raise ValueError("유효하지 않은 embedding 이 포함되어 있습니다.")
                    self._conn.execute(
                        "INSERT INTO embeddings "
                        "(person_id, pose, embedding, embedding_dim, quality_score, "
                        " yaw_proxy, detection_confidence, frame_index, preview_path) "
                        "VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            person_id,
                            c.pose.value if isinstance(c.pose, Pose) else str(c.pose),
                            vec.tobytes(),
                            EMBEDDING_DIM,
                            float(c.quality_score),
                            float(c.yaw_proxy),
                            float(c.detection_confidence),
                            int(c.frame_index),
                            c.preview_path or "",
                        ),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

        logger.info(
            "Gallery 등록 완료: %s (target_id=%d, name=%s, embeddings=%d)",
            person_id, target_id, name, len(candidates),
        )
        return PersonRecord(person_id, target_id, name, created, source_video,
                            embedding_count=len(candidates))

    # ------------------------------------------------------------
    # 삭제
    # ------------------------------------------------------------
    def delete_person(self, person_id: str) -> bool:
        with self._lock:
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.execute("DELETE FROM embeddings WHERE person_id = ?", (person_id,))
            cur = self._conn.execute("DELETE FROM persons WHERE person_id = ?", (person_id,))
            self._conn.commit()
            deleted = cur.rowcount > 0
        if deleted:
            logger.info("인물 삭제: %s", person_id)
        return deleted

    # ------------------------------------------------------------
    # embedding 로드
    # ------------------------------------------------------------
    def get_embeddings(self, person_id: str) -> list[EmbeddingRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM embeddings WHERE person_id = ? ORDER BY id", (person_id,)
            ).fetchall()
        return [self._row_to_embedding(r) for r in rows if r is not None]

    @staticmethod
    def _row_to_embedding(row: sqlite3.Row) -> Optional[EmbeddingRecord]:
        dim = int(row["embedding_dim"] or EMBEDDING_DIM)
        blob = row["embedding"]
        vec = np.frombuffer(blob, dtype=np.float32)
        if dim != EMBEDDING_DIM or vec.shape[0] != EMBEDDING_DIM:
            logger.warning(
                "embedding id=%s 의 차원이 잘못되었습니다 (dim=%s, len=%d). 건너뜁니다.",
                row["id"], dim, vec.shape[0],
            )
            return None
        return EmbeddingRecord(
            id=int(row["id"]),
            person_id=row["person_id"],
            pose=row["pose"] or "",
            embedding=vec.copy(),
            quality_score=float(row["quality_score"] or 0.0),
            yaw_proxy=float(row["yaw_proxy"] or 0.0),
            detection_confidence=float(row["detection_confidence"] or 0.0),
            frame_index=int(row["frame_index"] or -1),
            preview_path=row["preview_path"] or "",
        )

    def load_gallery(self) -> dict:
        """Gallery 전체를 메모리로 로드한다.

        반환:
            {
              "persons": {person_id: PersonRecord},
              "matrices": {person_id: np.ndarray (N,512) float32},
              "poses":    {person_id: [pose, ...]},
            }

        로드하면서 모든 embedding 의 norm 을 검사하고
        1 에서 크게 벗어나면 warning 을 출력한 뒤 재정규화한다.
        """
        persons = {p.person_id: p for p in self.list_persons()}
        with self._lock:
            rows = self._conn.execute("SELECT * FROM embeddings ORDER BY person_id, id").fetchall()

        buckets: dict[str, list[np.ndarray]] = {}
        poses: dict[str, list[str]] = {}
        bad_norm = 0

        for row in rows:
            rec = self._row_to_embedding(row)
            if rec is None:
                continue
            if rec.person_id not in persons:
                logger.warning(
                    "고아 embedding 발견 (person_id=%s). 무시합니다.", rec.person_id
                )
                continue
            norm = float(np.linalg.norm(rec.embedding))
            if abs(norm - 1.0) > 1e-2:
                bad_norm += 1
                logger.warning(
                    "embedding id=%d 의 norm 이 %.4f 입니다 (1.0 이어야 함). 재정규화합니다.",
                    rec.id, norm,
                )
            vec = rec.embedding / max(norm, EPS)
            buckets.setdefault(rec.person_id, []).append(vec.astype(np.float32))
            poses.setdefault(rec.person_id, []).append(rec.pose)

        matrices = {
            pid: np.vstack(vecs).astype(np.float32) for pid, vecs in buckets.items() if vecs
        }
        for pid, mat in matrices.items():
            persons[pid].embedding_count = int(mat.shape[0])

        if bad_norm:
            logger.warning("정규화되지 않은 embedding %d 개를 보정했습니다.", bad_norm)

        logger.info(
            "Gallery 로드: 인물 %d명, embedding %d개",
            len(matrices), sum(m.shape[0] for m in matrices.values()),
        )
        return {"persons": persons, "matrices": matrices, "poses": poses}

    # ------------------------------------------------------------
    def stats(self) -> dict:
        with self._lock:
            n_persons = self._conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0]
            n_emb = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        return {"persons": int(n_persons), "embeddings": int(n_emb)}
