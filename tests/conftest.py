import sys
from pathlib import Path

# 프로젝트 루트를 import 경로에 추가
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def rng():
    return np.random.default_rng(20260808)


def make_unit_vectors(rng, n: int, dim: int = 512, center=None, spread: float = 0.03):
    """center 근처에 뭉친 L2 정규화 벡터 n개 생성 (한 사람의 embedding 군집 모사).

    주의: 512차원에서는 성분별 표준편차 s 의 노이즈 노름이 s*sqrt(512) ≈ 22.6s 이다.
    실제 ArcFace 동일인 similarity(대략 0.6~0.9)를 모사하려면 s 를 0.03 근처로 둬야 한다.
    (s=0.15 이면 사실상 무작위 벡터가 되어 similarity 가 0.4 아래로 떨어진다)
    """
    if center is None:
        center = rng.normal(size=dim).astype(np.float32)
        center /= np.linalg.norm(center)
    vecs = center[None, :] + rng.normal(scale=spread, size=(n, dim)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs.astype(np.float32), center.astype(np.float32)
