"""Create cma_variant_lrrel.py: the CMA-ES control of make_cma_lr.py (factor
lr_factor on c_1 and c_mu) with Hansen's relative condition stop instead
of the library's (PLAN.md, stage LC). The library file is not changed.

Library (CMAES.check_termination, _cmaes.py, l. 700):
    min_eval < 1e-14 or (max_eval / (min_eval + 1e-15)) >= 1e14
This variant:
    min_eval <= 0.0 or max_eval >= 1e14 * min_eval
Hansen, Tutorial, App. B.3, p. 34 (ConditionCov): stop if the condition
number of C exceeds 1e14. Stage D showed that all CMA-ES stops at large f
came from the absolute bound 1e-14 at condition numbers <= 1.1e7.
"""

from pathlib import Path

from make_cma_lr import PATCHES as LR_PATCHES, SRC

HERE = Path(__file__).resolve().parent

PATCHES = LR_PATCHES + [
    ("        if min_eval < 1e-14 or (max_eval / (min_eval + 1e-15)) >= 1e14:\n",
     "        # Variant (learning_rate_study, stage LC): Hansen's relative\n"
     "        # condition stop only (Tutorial, App. B.3, ConditionCov)\n"
     "        if min_eval <= 0.0 or max_eval >= 1e14 * min_eval:\n"),
    ]

if __name__ == '__main__':
    text = SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in PATCHES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'cma_variant_lrrel.py').write_text(text, encoding='utf-8')
    print('written cma_variant_lrrel.py')
