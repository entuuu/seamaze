"""Create dlr_variant_tune.py: library DLR-CMA-ES with all hand-set
constants of the rank and rate heuristics as constructor arguments
(PLAN.md, sections 3 and 4). The library file is not changed.

Builds on the patches of ../../learning_rate_study/variants/
make_dlr_lrsplit.py (separate factors lr_one_u, lr_mu_u, lr_one_d,
lr_mu_d, weight factor lr_w) and adds:
    persist_up=5, persist_down=2   hysteresis of the rank selection
                                   (library: hard-coded constants)
    interval_kappa=1.0             factor in the interval rule
                                   max(1, ceil(kappa sqrt(r / (n c_cov))));
                                   0 gives interval 1; only used when
                                   update_interval is None
With all defaults the variant must run bitwise identical to the library
(run_tune.py idcheck).
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / 'seamaze' / 'optimizers' / '_dlrcmaes.py'
_LRSPLIT = (HERE.parents[1] / 'learning_rate_study' / 'variants'
            / 'make_dlr_lrsplit.py')


def _lrsplit_patches():
    spec = importlib.util.spec_from_file_location('make_dlr_lrsplit',
                                                  _LRSPLIT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PATCHES


PATCHES_TUNE = [
    # 1. constructor arguments (after those of lrsplit)
    ("            lr_w=None):\n",
     "            lr_w=None,\n"
     "            persist_up=5,\n"
     "            persist_down=2,\n"
     "            interval_kappa=1.0):\n"),
    # 2. store them before the first call of _get_update_interval
    ("        self._update_interval_user = update_interval\n",
     "        # Variant (parameter_tuning): hysteresis and interval factor\n"
     "        self._persist_up = int(persist_up)\n"
     "        self._persist_down = int(persist_down)\n"
     "        self._interval_kappa = float(interval_kappa)\n"
     "        self._update_interval_user = update_interval\n"),
    # 3. interval rule with factor kappa
    ("        return ceil(sqrt(\n"
     "            self.rank / (self._number_of_variables * self._lr_cov)\n"
     "            ))\n",
     "        return max(1, ceil(self._interval_kappa * sqrt(\n"
     "            self.rank / (self._number_of_variables * self._lr_cov)\n"
     "            )))\n"),
    # 4. pass the hysteresis to the kernel
    ("                self._low_rank_bootstrap_quantile,\n"
     "                self._streak,\n",
     "                self._low_rank_bootstrap_quantile,\n"
     "                self._persist_up,\n"
     "                self._persist_down,\n"
     "                self._streak,\n"),
    # 5. kernel signature and arguments
    ("        f8,             # low_rank_bootstrap_quantile\n",
     "        f8,             # low_rank_bootstrap_quantile\n"
     "        i8,             # persist_up (variant tune)\n"
     "        i8,             # persist_down (variant tune)\n"),
    ("    low_rank_bootstrap_quantile, streak, update_switch):\n",
     "    low_rank_bootstrap_quantile, persist_up, persist_down, streak,\n"
     "    update_switch):\n"),
    # 6. hysteresis from the arguments
    ("        required_persistence_up = 5\n"
     "        required_persistence_down = 2\n",
     "        required_persistence_up = persist_up\n"
     "        required_persistence_down = persist_down\n"),
    ]

if __name__ == '__main__':
    text = SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in _lrsplit_patches() + PATCHES_TUNE:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'dlr_variant_tune.py').write_text(text, encoding='utf-8')
    print('written dlr_variant_tune.py')
