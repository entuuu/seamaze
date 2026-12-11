"""pytest configuration for the unit tests of stage I (PLAN.md, section 4).

Run from studies/iso_variant:
    MPLBACKEND=Agg ../../.venv/Scripts/python.exe -m pytest tests -q

The variant modules compile all numba kernels eagerly at import (a few
minutes on the first import in a process).
"""

import sys
from pathlib import Path

TESTS = Path(__file__).resolve().parent
VARIANTS = TESTS.parent / 'variants'

for path in (TESTS, VARIANTS, TESTS.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from numba import njit  # noqa: E402


@njit
def _seed_numba(seed):
    np.random.seed(seed)


@pytest.fixture(autouse=True)
def seed_global_rngs():
    """Seed the generators that random_state does not cover: the global
    numpy RNG (initial basis) and numba's RNG (random augmentation
    vectors), as ../parameter_study/study.py does per run."""
    np.random.seed(12345)
    _seed_numba(12345)
