"""Create dlr_variant_tunerate.py: dlr_variant_tunescale plus learning
rates that follow from n, lambda and the current rank
(PLAN_RATENREGEL.md, sections 2 and 4). The library file is not changed.

New constructor argument:
    rate_rule=None      off (bitwise identical to dlr_variant_tunescale)
              'A'       rates for m = n r - r (r - 1) / 2 degrees of freedom
              'B'       m = min(n r - r (r - 1) / 2 + n, n (n + 1) / 2)
              'const'   the constant rates given by lr_one_u, lr_mu_u, but
                        set through the code path of the rules (test only)
Rates (dd-CMA-ES, Akimoto and Hansen, arXiv:1905.05885v1, Eq. (36), (37)):
    c_1(m)  = 1 / (2 (m / n + 1) (n + 1)^(3/4) + mu_eff / 2)
    c_mu(m) = min(mu' c_1(m), 1 - c_1(m)),
    mu'     = mu_eff + 1 / mu_eff - 2 + lambda / (2 (lambda + 5))
c_c is unchanged. The low-rank part, the target diagonal and the weights
use the same rates. They are set in __init__ and again after every rank
change. With 'A' and 'B' the factors lr_* must stay at 1.
"""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PATCHES_RATE = [
    # 1. constructor argument, stored before the first rate computation
    ("            rescale_exponent=None):\n",
     "            rescale_exponent=None,\n"
     "            rate_rule=None):\n"),
    ("        # Initialize the learning rates\n",
     "        # Variant (tunerate): rule for c_1, c_mu\n"
     "        if rate_rule not in (None, 'A', 'B', 'const'):\n"
     "            raise ValueError(f'unknown rate_rule {rate_rule!r}')\n"
     "        if rate_rule in ('A', 'B') and (\n"
     "                (lr_one_u, lr_mu_u, lr_one_d, lr_mu_d) != (1, 1, 1, 1)\n"
     "                or lr_w is not None):\n"
     "            raise ValueError('rate_rule A/B needs all lr factors at 1')\n"
     "        self._rate_rule = rate_rule\n\n"
     "        # Initialize the learning rates\n"),
    # 2. weights in __init__ from the rates of the rule
    ("        self._lr_mean = 1.0\n",
     "        self._lr_mean = 1.0\n"
     "        lr_one_w, lr_mu_w = self._lr_weights\n"),
    # 3. keep what the weights need, so they can be recomputed
    ("            (alpha_min / (abs(bw_neg_sum) + 1e-15)) * base_weights\n"
     "            ).reshape(-1, 1)\n",
     "            (alpha_min / (abs(bw_neg_sum) + 1e-15)) * base_weights\n"
     "            ).reshape(-1, 1)\n"
     "        self._weight_parts = (base_weights.copy(), bw_pos_sum,\n"
     "                              bw_neg_sum, mu_eff_neg)\n"),
    # 4. rates from the rule, same for low-rank part, diagonal and weights
    ("        lr_rank_mu = factor * self._lr_rank_mu_base\n",
     "        lr_rank_mu = factor * self._lr_rank_mu_base\n"
     "\n"
     "        # Variant (tunerate)\n"
     "        if self._rate_rule is not None:\n"
     "            if self._rate_rule != 'const':\n"
     "                lr_rank_one, lr_rank_mu = self._rule_rates()\n"
     "            self._lr_rank_one_diag = lr_rank_one\n"
     "            self._lr_rank_mu_diag = lr_rank_mu\n"
     "            self._lr_weights = (lr_rank_one, lr_rank_mu)\n"),
    # 5. the rule, and the weights as a method (formulas as in __init__)
    ("    def _get_update_interval(self):\n",
     "    def _rule_rates(self):\n"
     "        \"\"\"Variant (tunerate): c_1, c_mu for the current rank.\"\"\"\n"
     "        n, r, mu_eff = self._number_of_variables, self.rank, self._mu_eff\n"
     "        dof = n * r - r * (r - 1) / 2\n"
     "        if self._rate_rule == 'B':\n"
     "            dof = min(dof + n, n * (n + 1) / 2)\n"
     "        lr_rank_one = 1.0 / (\n"
     "            2.0 * (dof / n + 1.0) * (n + 1.0) ** 0.75 + mu_eff / 2.0\n"
     "            )\n"
     "        mu_prime = (\n"
     "            mu_eff + 1.0 / mu_eff - 2.0\n"
     "            + self._pop_size / (2.0 * (self._pop_size + 5.0))\n"
     "            )\n"
     "        return (float(lr_rank_one),\n"
     "                float(min(mu_prime * lr_rank_one, 1.0 - lr_rank_one)))\n"
     "\n"
     "    def _refresh_weights(self):\n"
     "        \"\"\"Variant (tunerate): recompute the weights for the current\n"
     "        rates.\"\"\"\n"
     "        base_weights, bw_pos_sum, bw_neg_sum, mu_eff_neg = (\n"
     "            self._weight_parts)\n"
     "        one, mu = self._lr_weights\n"
     "        alpha_min = min(\n"
     "            1.0 + one / (mu + 1e-15),\n"
     "            1.0 + (2.0 * mu_eff_neg) / (self._mu_eff + 2.0),\n"
     "            (1.0 - one - mu)\n"
     "            / (self._number_of_variables * mu + 1e-15)\n"
     "            )\n"
     "        self._weights = where(\n"
     "            base_weights > 0,\n"
     "            (1.0 / bw_pos_sum) * base_weights,\n"
     "            (alpha_min / (abs(bw_neg_sum) + 1e-15)) * base_weights\n"
     "            ).reshape(-1, 1)\n"
     "\n"
     "    def _get_update_interval(self):\n"),
    # 6. after a rank change: new rates, then new weights
    ("                # Refresh the learning rates\n"
     "                (self._lr_cov, self._lr_rank_one,\n"
     "                 self._lr_rank_mu) = self._get_learning_rates()\n",
     "                # Refresh the learning rates\n"
     "                (self._lr_cov, self._lr_rank_one,\n"
     "                 self._lr_rank_mu) = self._get_learning_rates()\n"
     "                if self._rate_rule is not None:     # variant tunerate\n"
     "                    self._refresh_weights()\n"),
    ]

if __name__ == '__main__':
    tune, scale = _load('make_dlr_tune'), _load('make_dlr_tunescale')
    text = tune.SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in (tune._lrsplit_patches() + tune.PATCHES_TUNE
                     + scale.PATCHES_SCALE + PATCHES_RATE):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'dlr_variant_tunerate.py').write_text(text, encoding='utf-8')
    print('written dlr_variant_tunerate.py')
