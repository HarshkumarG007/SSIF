"""
reproducibility.py — Centralized PRNG Key Management & Reproducibility Registry
Student Success Intelligence Framework (SSIF)

Single source of truth for deterministic seeding across cross-validation splits,
bootstrap resampling, Double Machine Learning cross-fitting, and model fitting.

Resolution precedence:
  1. Explicit argument (`random_state=...`)
  2. Active runtime override via `set_global_seed(...)`
  3. Environment variable `SSIF_RANDOM_SEED`
  4. Configured `validation.random_state` in `configs/data.yaml`
  5. Framework default (`42`)
"""
from __future__ import annotations

import os
import random
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

DEFAULT_SEED = 42
_ACTIVE_SEED: int | None = None


def _load_configured_seed() -> int:
    """Read `validation.random_state` from configs/data.yaml if present."""
    env_seed = os.getenv("SSIF_RANDOM_SEED")
    if env_seed is not None:
        try:
            return int(env_seed)
        except ValueError:
            pass

    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "data.yaml"
    if cfg_path.exists():
        try:
            with open(cfg_path, encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            seed = raw.get("validation", {}).get("random_state")
            if isinstance(seed, int):
                return seed
        except Exception:
            pass

    return DEFAULT_SEED


def get_global_seed() -> int:
    """Return the active centralized SSIF random seed."""
    if _ACTIVE_SEED is not None:
        return _ACTIVE_SEED
    return _load_configured_seed()


def resolve_seed(random_state: int | None = None) -> int:
    """Resolve an optional local random_state override against the global seed."""
    if random_state is not None:
        return int(random_state)
    return get_global_seed()


def set_global_seed(seed: int | None = None) -> int:
    """
    Synchronize Python `random`, NumPy legacy RNG, and PYTHONHASHSEED
    to a single deterministic integer seed.
    """
    global _ACTIVE_SEED
    resolved = int(seed) if seed is not None else _load_configured_seed()
    _ACTIVE_SEED = resolved
    random.seed(resolved)
    np.random.seed(resolved)
    os.environ["PYTHONHASHSEED"] = str(resolved)
    return resolved


def reset_global_seed() -> None:
    """Clear any runtime seed override so configuration/environment governs again."""
    global _ACTIVE_SEED
    _ACTIVE_SEED = None


def get_rng(offset: int = 0, seed: int | None = None) -> np.random.Generator:
    """Create an isolated NumPy Generator seeded deterministically with optional offset."""
    base = resolve_seed(seed)
    return np.random.default_rng(base + int(offset))


@contextmanager
def reproducible_context(seed: int | None = None) -> Iterator[int]:
    """Temporarily apply a global seed and restore previous RNG/override state on exit."""
    global _ACTIVE_SEED
    prev_active = _ACTIVE_SEED
    prev_py_state = random.getstate()
    prev_np_state = np.random.get_state()
    active = set_global_seed(seed)
    try:
        yield active
    finally:
        _ACTIVE_SEED = prev_active
        random.setstate(prev_py_state)
        np.random.set_state(prev_np_state)
