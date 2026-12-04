"""
tests/unit/test_reproducibility.py
Unit tests for centralized SSIF PRNG seed management and reproducible contexts.
"""
import random

import numpy as np

from src.reproducibility import (
    DEFAULT_SEED,
    get_global_seed,
    get_rng,
    reproducible_context,
    reset_global_seed,
    resolve_seed,
    set_global_seed,
)


def test_default_configured_seed():
    reset_global_seed()
    assert get_global_seed() == DEFAULT_SEED


def test_env_seed_override(monkeypatch):
    reset_global_seed()
    monkeypatch.setenv("SSIF_RANDOM_SEED", "1337")
    assert get_global_seed() == 1337
    assert resolve_seed(None) == 1337
    assert resolve_seed(99) == 99
    reset_global_seed()


def test_reproducible_context_restores_state():
    reset_global_seed()
    with reproducible_context(2026) as active:
        assert active == 2026
        assert get_global_seed() == 2026
        a_np = np.random.random(4)
        a_py = [random.random() for _ in range(4)]

    assert get_global_seed() == DEFAULT_SEED

    with reproducible_context(2026):
        b_np = np.random.random(4)
        b_py = [random.random() for _ in range(4)]

    assert np.allclose(a_np, b_np)
    assert a_py == b_py
    reset_global_seed()


def test_get_rng_deterministic_offsets():
    r1 = get_rng(offset=5, seed=100).normal(size=5)
    r2 = get_rng(offset=5, seed=100).normal(size=5)
    r3 = get_rng(offset=6, seed=100).normal(size=5)
    assert np.allclose(r1, r2)
    assert not np.allclose(r1, r3)
