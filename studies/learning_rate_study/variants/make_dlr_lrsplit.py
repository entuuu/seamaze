"""Create dlr_variant_lrsplit.py: library DLR-CMA-ES with separate factors
on c_1 and c_mu for the low-rank part and for the target diagonal
(PLAN.md, stage L4). The library file is not changed.

New constructor arguments (all default 1.0, lr_w default None):
    lr_one_u, lr_mu_u   factors on c_1, c_mu in the K-step, the S-step and
                        the bootstrap noise matrix (low-rank part)
    lr_one_d, lr_mu_d   factors on c_1, c_mu in the target diagonal delta^+
                        (the variances, diag C^+ = delta^+)
    lr_w                factor on c_1, c_mu used only for the weights
                        (alpha_min); None: elementwise maximum of the rates
                        of both parts
Per part: c_1' = f_1 c_1, c_mu' = min(1 - c_1', f_mu c_mu), each part with
its own decay rate d. c_c is unchanged. With all factors 1 the variant must
run bitwise identical to the library, with all factors 16 bitwise identical
to dlr_variant_lr.py with lr_factor = 16 (run_lr.py idcheck).
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / 'seamaze' / 'optimizers' / '_dlrcmaes.py'

PATCHES = [
    # 1. constructor arguments
    ("            random_state=42):\n",
     "            random_state=42,\n"
     "            lr_one_u=1.0,\n"
     "            lr_mu_u=1.0,\n"
     "            lr_one_d=1.0,\n"
     "            lr_mu_d=1.0,\n"
     "            lr_w=None):\n"),
    # 2. rates of both parts and of the weights, from the unscaled bases
    ("        (self._lr_cov, self._lr_rank_one,\n"
     "         self._lr_rank_mu) = self._get_learning_rates()\n"
     "        self._lr_mean = 1.0\n",
     "        # Variant (learning_rate_study, L4): separate rates\n"
     "        c1_lib, cmu_lib = self._lr_rank_one_base, self._lr_rank_mu_base\n"
     "        self._lr_rank_one_base = lr_one_u * c1_lib\n"
     "        self._lr_rank_mu_base = min(\n"
     "            1.0 - self._lr_rank_one_base, lr_mu_u * cmu_lib)\n"
     "        self._lr_rank_one_diag = lr_one_d * c1_lib\n"
     "        self._lr_rank_mu_diag = min(\n"
     "            1.0 - self._lr_rank_one_diag, lr_mu_d * cmu_lib)\n"
     "        if lr_w is None:\n"
     "            lr_one_w = max(self._lr_rank_one_base, self._lr_rank_one_diag)\n"
     "            lr_mu_w = max(self._lr_rank_mu_base, self._lr_rank_mu_diag)\n"
     "        else:\n"
     "            lr_one_w = lr_w * c1_lib\n"
     "            lr_mu_w = min(1.0 - lr_one_w, lr_w * cmu_lib)\n"
     "        self._lr_weights = (lr_one_w, lr_mu_w)\n"
     "        (self._lr_cov, self._lr_rank_one,\n"
     "         self._lr_rank_mu) = self._get_learning_rates()\n"
     "        self._lr_mean = 1.0\n"),
    # 3. weights from the weight rates
    ("        alpha_mu_neg = 1.0 + self._lr_rank_one / (self._lr_rank_mu + 1e-15)\n",
     "        alpha_mu_neg = 1.0 + lr_one_w / (lr_mu_w + 1e-15)\n"),
    ("        alpha_posdef_neg = (\n"
     "            (1.0 - self._lr_rank_one - self._lr_rank_mu)\n"
     "            / (self._number_of_variables * self._lr_rank_mu + 1e-15)\n"
     "            )\n",
     "        alpha_posdef_neg = (\n"
     "            (1.0 - lr_one_w - lr_mu_w)\n"
     "            / (self._number_of_variables * lr_mu_w + 1e-15)\n"
     "            )\n"),
    # 4. pass the diagonal rates to the kernel
    ("                self._lr_rank_mu,\n"
     "                self._low_rank_max_dimension,\n",
     "                self._lr_rank_mu,\n"
     "                self._lr_rank_one_diag,\n"
     "                self._lr_rank_mu_diag,\n"
     "                self._low_rank_max_dimension,\n"),
    # 5. kernel signature and arguments
    ("        f8,             # lr_rank_mu\n"
     "        i8,             # low_rank_max_dimension\n",
     "        f8,             # lr_rank_mu\n"
     "        f8,             # lr_rank_one_diag (variant L4)\n"
     "        f8,             # lr_rank_mu_diag (variant L4)\n"
     "        i8,             # low_rank_max_dimension\n"),
    ("    lr_rank_mu, low_rank_max_dimension, low_rank_is_adaptive,\n",
     "    lr_rank_mu, lr_rank_one_diag, lr_rank_mu_diag,\n"
     "    low_rank_max_dimension, low_rank_is_adaptive,\n"),
    # 6. target diagonal with its own rates and decay
    ("    # Get the diagonal of the covariance update\n"
     "    lr_diag_upd = (\n"
     "        lr_rank_one * path_cov**2\n"
     "        + lr_rank_mu * nsum(weights_sorted_2d * steps_sorted**2, axis=0)\n"
     "        + (1.0 - lr_decay) * (nsum(basis**2 * core, axis=1) + psi)\n"
     "        )\n",
     "    # Variant (L4): the target diagonal uses its own rates and decay\n"
     "    lr_rank_one_adj_diag = (\n"
     "        (1.0 - update_switch) * lr_rank_one_diag * lr_cov * (2.0 - lr_cov)\n"
     "        )\n"
     "    lr_decay_diag = (\n"
     "        lr_rank_one_diag + lr_rank_mu_diag * nsum(weights_sorted)\n"
     "        - lr_rank_one_adj_diag\n"
     "        )\n"
     "\n"
     "    # Get the diagonal of the covariance update\n"
     "    lr_diag_upd = (\n"
     "        lr_rank_one_diag * path_cov**2\n"
     "        + lr_rank_mu_diag * nsum(weights_sorted_2d * steps_sorted**2,\n"
     "                                 axis=0)\n"
     "        + (1.0 - lr_decay_diag) * (nsum(basis**2 * core, axis=1) + psi)\n"
     "        )\n"),
    ]

if __name__ == '__main__':
    text = SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    for old, new in PATCHES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (HERE / 'dlr_variant_lrsplit.py').write_text(text, encoding='utf-8')
    print('written dlr_variant_lrsplit.py')
