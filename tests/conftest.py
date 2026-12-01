"""Shared fixtures: the D1 cache (built by scripts.train_eval) or a skip."""
from pathlib import Path

import pytest

CACHE = Path("data/d1/cache.npz")


@pytest.fixture(scope="session")
def d1_cases():
    if not CACHE.exists():
        pytest.skip("D1 cache missing: run python -m scripts.train_eval --dataset d1")
    from src.dataset import load_pack
    return load_pack("", cache=CACHE)
