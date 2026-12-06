"""Create dlr_variant_lr.py: library DLR-CMA-ES with a constant factor on
the covariance learning rates c_1 and c_mu (PLAN.md, section 3). The
library file is not changed.

New constructor argument lr_factor (default 1.0):
    c_1'  = lr_factor * c_1
    c_mu' = min(1 - c_1', lr_factor * c_mu)
c_c, c_sigma, d_sigma and c_m are unchanged. The negative-weight
coefficients and the weights are computed after this point in __init__,
so they use the scaled rates. With lr_factor = 1.0 the variant must run
bitwise identical to the library (run_lr.py idcheck).
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / 'seamaze' / 'optimizers' / '_dlrcmaes.py'

PATCHES = [
    # 1. constructor argument
    ("            random_state=42):\n",
     "            random_state=42,\n"
     "            lr_factor=1.0):\n"),
    # 2. scale the base rates before the rates and weights are derived
    ("        (self._lr_cov, self._lr_rank_one,\n"
     "         self._lr_rank_mu) = self._get_learning_rates()\n"
     "        self._lr_mean = 1.0\n",
     "        # Variant (learning_rate_study): scale c_1 and c_mu\n"
     "        self._lr_factor = lr_factor\n"
     "        self._lr_rank_one_base = lr_factor * self._lr_rank_one_base\n"
     "        self._lr_rank_mu_base = min(\n"
     "            1.0 - self._lr_rank_one_base,\n"
     "            lr_factor * self._lr_rank_mu_base)\n"
     "        (self._lr_cov, self._lr_rank_one,\n"
     "         self._lr_rank_mu) = self._get_learning_rates()\n"
     "        self._lr_mean = 1.0\n"),
    ]

if __name__ == '__main__':
    text = SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in PATCHES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'dlr_variant_lr.py').write_text(text, encoding='utf-8')
    print('written dlr_variant_lr.py')
