"""Create dlr_variant_lrbeta.py: library DLR-CMA-ES with the rank-dependent
factor (n/r)^beta on c_1 and c_mu (PLAN.md, stage L3). The library file is
not changed.

New constructor argument lr_beta (default 0.0):
    c_1'  = (n/r)^beta * c_1
    c_mu' = min(1 - c_1', (n/r)^beta * c_mu)
    c_c   unchanged (the library hook would scale it too; at beta = 1,
          r = 1 that gives c_c > 1 and NaN in the path update)
The negative-weight coefficients (alpha_min) depend on c_1 and c_mu. The
library computes the weights only once in __init__; this variant moves the
computation into _refresh_weights(), called in __init__ and after every
rank change, right after _get_learning_rates(). With lr_beta = 0 the
variant must run bitwise identical to the library (run_lr.py idcheck).
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / 'seamaze' / 'optimizers' / '_dlrcmaes.py'

PATCHES = [
    # 1. constructor argument, stored before the first rate computation
    ("            random_state=42):\n",
     "            random_state=42,\n"
     "            lr_beta=0.0):\n"),
    ("        # Initialize the learning rates\n",
     "        # Variant (learning_rate_study, L3): exponent of (n/r)\n"
     "        self._lr_beta = lr_beta\n\n"
     "        # Initialize the learning rates\n"),
    # 2. keep what the weights need, so they can be recomputed
    ("            (alpha_min / (abs(bw_neg_sum) + 1e-15)) * base_weights\n"
     "            ).reshape(-1, 1)\n",
     "            (alpha_min / (abs(bw_neg_sum) + 1e-15)) * base_weights\n"
     "            ).reshape(-1, 1)\n"
     "        self._weight_parts = (base_weights.copy(), bw_pos_sum,\n"
     "                              bw_neg_sum, mu_eff_neg)\n"),
    # 3. rank-dependent factor on c_1, c_mu only
    ("        # Determine the scaling factor\n"
     "        beta = 0.0\n"
     "        factor = (self._number_of_variables / self.rank) ** beta\n"
     "\n"
     "        # Get the scaled learning rates\n"
     "        lr_cov = factor * self._lr_cov_base\n"
     "        lr_rank_one = factor * self._lr_rank_one_base\n"
     "        lr_rank_mu = factor * self._lr_rank_mu_base\n",
     "        # Variant (learning_rate_study, L3): factor on c_1, c_mu only\n"
     "        factor = (self._number_of_variables / self.rank) ** self._lr_beta\n"
     "        lr_cov = self._lr_cov_base\n"
     "        lr_rank_one = factor * self._lr_rank_one_base\n"
     "        lr_rank_mu = min(1.0 - lr_rank_one,\n"
     "                         factor * self._lr_rank_mu_base)\n"),
    # 4. weights as a method (same formulas as in __init__)
    ("    def _get_update_interval(self):\n",
     "    def _refresh_weights(self):\n"
     "        \"\"\"Variant (L3): recompute the weights for the current\n"
     "        c_1, c_mu (same formulas as in __init__).\"\"\"\n"
     "        base_weights, bw_pos_sum, bw_neg_sum, mu_eff_neg = (\n"
     "            self._weight_parts)\n"
     "        alpha_mu_neg = 1.0 + self._lr_rank_one / (self._lr_rank_mu + 1e-15)\n"
     "        alpha_mu_eff_neg = 1.0 + (2.0 * mu_eff_neg) / (self._mu_eff + 2.0)\n"
     "        alpha_posdef_neg = (\n"
     "            (1.0 - self._lr_rank_one - self._lr_rank_mu)\n"
     "            / (self._number_of_variables * self._lr_rank_mu + 1e-15)\n"
     "            )\n"
     "        alpha_min = min(alpha_mu_neg, alpha_mu_eff_neg, alpha_posdef_neg)\n"
     "        self._weights = where(\n"
     "            base_weights > 0,\n"
     "            (1.0 / bw_pos_sum) * base_weights,\n"
     "            (alpha_min / (abs(bw_neg_sum) + 1e-15)) * base_weights\n"
     "            ).reshape(-1, 1)\n"
     "\n"
     "    def _get_update_interval(self):\n"),
    # 5. after a rank change: new rates, then new weights
    ("                # Refresh the learning rates\n"
     "                (self._lr_cov, self._lr_rank_one,\n"
     "                 self._lr_rank_mu) = self._get_learning_rates()\n",
     "                # Refresh the learning rates\n"
     "                (self._lr_cov, self._lr_rank_one,\n"
     "                 self._lr_rank_mu) = self._get_learning_rates()\n"
     "                self._refresh_weights()      # variant (L3)\n"),
    ]

if __name__ == '__main__':
    text = SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in PATCHES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'dlr_variant_lrbeta.py').write_text(text, encoding='utf-8')
    print('written dlr_variant_lrbeta.py')
