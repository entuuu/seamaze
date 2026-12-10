"""Create dlr_variant_tunescale.py: dlr_variant_tune plus an optional
rescaling of the covariance (PLAN.md, section 10, T3e/T3f). The library
file is not changed.

CMA-ES is invariant under C -> a C, sigma -> sigma / sqrt(a),
p_c -> sqrt(a) p_c: the search distribution N(m, sigma^2 C) is the same.
The library has absolute floors of 1e-15 that break this once C itself is
that small. New constructor argument:
    rescale_exponent=None   off (bitwise identical to dlr_variant_tune);
                            k: after every generation, if the mean variance
                            tr(C) / n lies outside [2^-k, 2^k], C is
                            brought back to order 1 with a power of 4
                            (exact in floating point)
The sum of the applied exponents is kept in _rescale_total
(true sigma at scale 1 = _sigma; C_unscaled = C / 4^_rescale_total).
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PATCHES_SCALE = [
    # 1. constructor argument
    ("            interval_kappa=1.0):\n",
     "            interval_kappa=1.0,\n"
     "            rescale_exponent=None):\n"),
    ("        self._interval_kappa = float(interval_kappa)\n",
     "        self._interval_kappa = float(interval_kappa)\n"
     "        self._rescale_exponent = rescale_exponent\n"
     "        self._rescale_total = 0\n"),
    # 2. rescale at the end of tell
    ("                    # Refresh the update interval\n"
     "                    self._update_interval = self._get_update_interval()\n"
     "\n"
     "    def optimize(\n",
     "                    # Refresh the update interval\n"
     "                    self._update_interval = self._get_update_interval()\n"
     "\n"
     "        # Keep the covariance at order 1 (variant tunescale)\n"
     "        if self._rescale_exponent is not None:\n"
     "            self._rescale_covariance()\n"
     "\n"
     "    def _rescale_covariance(self):\n"
     "        \"\"\"Scale C by 4^k and sigma by 2^-k if the mean variance\n"
     "        left [2^-e, 2^e] (variant tunescale).\"\"\"\n"
     "\n"
     "        mean_var = (\n"
     "            float(self._core.sum() + self._psi.sum())\n"
     "            / self._number_of_variables\n"
     "            )\n"
     "        limit = 2.0 ** self._rescale_exponent\n"
     "        if not mean_var > 0.0 or 1.0 / limit <= mean_var <= limit:\n"
     "            return\n"
     "        k = -int(round(float(log(mean_var)) / (2.0 * 0.6931471805599453)))\n"
     "        self._core *= 4.0 ** k\n"
     "        self._psi *= 4.0 ** k\n"
     "        self._path_cov *= 2.0 ** k\n"
     "        self._sigma *= 2.0 ** -k\n"
     "        self._rescale_total += k\n"
     "\n"
     "    def optimize(\n"),
    ]

if __name__ == '__main__':
    tune = _load('make_dlr_tune')
    text = tune.SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in (tune._lrsplit_patches() + tune.PATCHES_TUNE
                     + PATCHES_SCALE):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'dlr_variant_tunescale.py').write_text(text, encoding='utf-8')
    print('written dlr_variant_tunescale.py')
