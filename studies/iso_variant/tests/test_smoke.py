"""S Smoke runs of DLRCMAESIso with fixed rank (not part of U1-U7).

Complete optimizations on small problems without non-positive
eigenvalues or psi clamping; Sphere and Ellipsoid at r = n must reach
f < 1e-8, low-rank Ellipsoid and Rosenbrock are only recorded. Iterations are recorded in
results/unit_tests/S_smoke.txt (single seed, no statistics).
"""

import numpy as np
import pytest

from seamaze.benchmarks import Ellipsoid, Rosenbrock, Sphere
from iso_helpers import make_iso, write_protocol

CASES = [
    (Sphere, 10, 1), (Sphere, 10, 5), (Sphere, 10, 10),
    (Ellipsoid, 10, 2), (Ellipsoid, 10, 10),
    (Rosenbrock, 10, 3), (Rosenbrock, 10, 10),
    ]
RECORDS = []


@pytest.mark.parametrize('benchmark, n, r', CASES,
                         ids=lambda v: getattr(v, '__name__', str(v)))
def test_reaches_target(benchmark, n, r):
    problem = benchmark(n)
    solver = make_iso(n, r, objective=problem.__call__,
                      maximum_iterations=20000, fitness_threshold=1e-8,
                      tolerance=0.0, sigma_threshold=0.0, random_state=3)
    result = solver.optimize(np.full(n, 0.5))
    RECORDS.append(
        f'{benchmark.__name__:<11}{n:>4}{r:>4}{result["iterations"]:>7}'
        f'{result["iterations"] * solver._pop_size:>9}'
        f'  {result["solver_info"]:<22}{result["optimal_value"]:>10.2e}'
        f'{solver._count_reorth:>7}{solver._trace_dev_max:>11.1e}')
    # Target asserted only where the isotropic remainder cannot slow the
    # run down (Sphere; Ellipsoid at r = n). Low-rank Ellipsoid and all
    # Rosenbrock runs are recorded only (Rosenbrock, n >= 4, has a local
    # minimum at f ~ 3.99 that a single seed may hit)
    if benchmark is Sphere or (benchmark is Ellipsoid and r == n):
        assert result['optimal_value'] < 1e-8
    assert solver._count_nonpos_eig == 0
    assert solver._count_psi_clamped == 0


def test_write_protocol():
    """Runs after the cases above (file order)."""
    write_protocol('S_smoke.txt', [
        'S: DLRCMAESIso fixed rank, start 0.5, sigma 1, seed 3, target 1e-8',
        f'{"function":<11}{"n":>4}{"r":>4}{"iter":>7}{"evals":>9}'
        f'  {"stop":<22}{"f_best":>10}{"reorth":>7}{"tr_dev_max":>11}',
        *RECORDS])
