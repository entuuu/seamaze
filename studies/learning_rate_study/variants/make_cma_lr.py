"""Create cma_variant_lr.py: library CMA-ES with a constant factor on the
covariance learning rates c_1 and c_mu (control for the DLR variant,
PLAN.md, section 8). The library file is not changed.

New constructor argument lr_factor (default 1.0):
    c_1'  = lr_factor * c_1
    c_mu' = min(1 - c_1', lr_factor * c_mu)
c_c, c_sigma, d_sigma and c_m are unchanged; the negative-weight
coefficients and the weights are computed afterwards from the scaled
rates, exactly as in dlr_variant_lr.py. With lr_factor = 1.0 the variant
must run bitwise identical to the library (run_lr.py idcheck).
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / 'seamaze' / 'optimizers' / '_cmaes.py'

PATCHES = [
    ("            random_state=42):\n",
     "            random_state=42,\n"
     "            lr_factor=1.0):\n"),
    ("        self._lr_mean = 1.0\n\n        # Determine the alpha values\n",
     "        # Variant (learning_rate_study): scale c_1 and c_mu\n"
     "        self._lr_factor = lr_factor\n"
     "        self._lr_rank_one = lr_factor * self._lr_rank_one\n"
     "        self._lr_rank_mu = min(\n"
     "            1.0 - self._lr_rank_one,\n"
     "            lr_factor * self._lr_rank_mu)\n"
     "        self._lr_mean = 1.0\n\n        # Determine the alpha values\n"),
    ]

if __name__ == '__main__':
    text = SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in PATCHES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'cma_variant_lr.py').write_text(text, encoding='utf-8')
    print('written cma_variant_lr.py')
