"""U10 Form of the K-step, option k_step (PLAN.md 2.6 b, section 4).

Intermediates of the kernel (K, Uhat, Galerkin matrix) via
tests/nojit_probe.py (JIT disabled, recorded qr/eigh):
- forms A and B against dense C^+ U and (C^+ - psi_0 I) U, psi_0 =
  (1 - d) psi; Galerkin matrix against Uhat^T C^+ Uhat;
- form B against the library K-step with diagonal psi I and core
  s = lam - psi: same K and Uhat, and M = S_lib + (1 - d) psi I (2.3);
- protocol: overlap of the K-step basis with a short direction (test of
  2.6 b, 500 repetitions) and the start C_0 = I with n = 100, r = 30,
  where K = R U in form B has rank at most 1 + lambda.
"""

import numpy as np
import pytest

from iso_helpers import run_probe, write_protocol


@pytest.fixture(scope='module')
def probe():
    return run_probe('u10')


def test_forms_against_dense(probe):
    for rec in probe['dense']:
        assert rec['k'] <= 1e-12, rec
        assert rec['m'] <= 1e-12, rec
        assert rec['orth'] <= 1e-12, rec
    assert {rec['form'] for rec in probe['dense']} == {'A', 'B'}


def test_form_b_is_library_k_step(probe):
    for rec in probe['library']:
        assert rec['k'] <= 1e-12, rec
        assert rec['uhat'] <= 1e-12, rec
        assert rec['m'] <= 1e-12, rec


def test_start_identity_form_a_is_equivariant(probe):
    """Control for the recorded form B case: form A keeps span(Q)."""
    start = probe['start']['A']
    assert start['k_rank'] == 30
    assert start['span_q'] <= 1e-10


def test_write_protocol(probe):
    over = {form: np.array(values) for form, values in
            probe['overlap'].items()}
    lines = ['U10: K-step form A (C^+ U) and form B ((C^+ - psi_0 I) U)',
             'max rel. error against dense, forms A/B : '
             f'K {max(r["k"] for r in probe["dense"]):.1e}, Galerkin '
             f'{max(r["m"] for r in probe["dense"]):.1e}',
             'form B against library (psi I, s = lam - psi): K '
             f'{max(r["k"] for r in probe["library"]):.1e}, Uhat '
             f'{max(r["uhat"] for r in probe["library"]):.1e}, '
             f'M - (1-d) psi I vs S '
             f'{max(r["m"] for r in probe["library"]):.1e}',
             '',
             'overlap ||Q^T u_short|| (n=50, r=2, lam=(100, 0.01), psi=1, '
             'random selection, 500 repetitions)']
    for form, values in over.items():
        lines.append(f'  form {form}: median {np.median(values):.6f}, '
                     f'min {values.min():.6f}, 5% quantile '
                     f'{np.quantile(values, 0.05):.6f}')
    lines += ['', 'start C_0 = I, n=100, r=30 (one update, Haar rotation): '
              'numerical rank of K, sin of the largest principal angle '
              'between R^T span(.) of run A and span(.) of run B']
    for form, rec in probe['start'].items():
        lines.append(
            f'  form {form}: lambda {rec["pop"]}, rank K {rec["k_rank"]}, '
            f'sv_min/sv_max {rec["sv_min_rel"]:.1e}, span Q '
            f'{rec["span_q"]:.1e}, span Uhat {rec["span_uhat"]:.1e}')
    write_protocol('U10_k_step.txt', lines)
