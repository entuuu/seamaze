"""Create dlr_variant_tunecc.py: dlr_variant_tunescale plus a factor on
c_c, the learning rate of the evolution path p_c (PLAN.md, section 10, T6).
The library file is not changed.

New constructor argument:
    cc_factor=1.0   c_c -> min(1, cc_factor * c_c); 1 is bitwise identical
                    to dlr_variant_tunescale
c_c also enters the interval rule, so use it with interval_kappa=0.
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PATCHES_CC = [
    ("            rescale_exponent=None):\n",
     "            rescale_exponent=None,\n"
     "            cc_factor=1.0):\n"),
    # before the first call of _get_learning_rates
    ("        c1_lib, cmu_lib = self._lr_rank_one_base, self._lr_rank_mu_base\n",
     "        # Variant tunecc: factor on c_c\n"
     "        self._lr_cov_base = min(1.0, float(cc_factor) * self._lr_cov_base)\n"
     "        c1_lib, cmu_lib = self._lr_rank_one_base, self._lr_rank_mu_base\n"),
    ]

if __name__ == '__main__':
    tune, scale = _load('make_dlr_tune'), _load('make_dlr_tunescale')
    text = tune.SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in (tune._lrsplit_patches() + tune.PATCHES_TUNE
                     + scale.PATCHES_SCALE + PATCHES_CC):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'dlr_variant_tunecc.py').write_text(text, encoding='utf-8')
    print('written dlr_variant_tunecc.py')
