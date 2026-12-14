"""Create dlr_variant_iso.py: DLR-CMA-ES with an isotropic remainder on the
complement of the basis (PLAN.md, section 2), class DLRCMAESIso. The
library file is not changed.

Covariance model
    C = U diag(lam) U^T + psi (I - U U^T),   U^T U = I_r,  lam > 0,
    psi > 0 a scalar. lam holds the full eigenvalues of C in the U
    directions (not an excess over a diagonal as the library's _core).
    State: _basis, _lam, _psi_iso (instead of _core, _psi). C_0 = I.

Replaced parts (PLAN.md 2.2, 2.3)
    ask                      sampling with the isotropic remainder
    _add_gradient_steps      natural gradient C g
    _tell                    exact C^(-1/2) v instead of Lanczos
    check_termination        exact extreme eigenvalues instead of Lanczos
    _adaptive_bug_step       -> _iso_bug_step: K-step, augmentation as in
                             the library, Galerkin matrix including the
                             isotropic part, eigh, largest r_new pairs,
                             psi = tr(P_perp C^+) / (n - r_new)

Rank (PLAN.md 2.4): fixed (low_rank_is_adaptive=False) or adaptive. The
adaptive rule is that of the library (Rademacher bootstrap, soft threshold,
energy tolerance; restriction, hysteresis and rank step are copied from the
library source at generation time), only the statistic differs:
    signal   |eig(M / psi_ref - I)|, M the Galerkin matrix
    noise    max |eig(c_mu sum_i +-w_i y_i y_i^T)| / psi_ref in the
             augmented basis
(library: whitened with the diagonal, diagonal removed). psi_ref is the
isotropic remainder of step 6 at the current rank, computed as the trace
difference (tr C^+ - sum of the r largest eigenvalues) / (n - r); at r = n
there is no remainder and psi_ref is the mean of the smallest max(1, n//10)
eigenvalues of M. If the augmented dimension exceeds lambda, the noise
eigenvalues are computed from an equal lambda x lambda problem.

Deviation from the library augmentation (documented, counted): if the
augmented basis is not orthonormal (max |U^T U - I| > 1e-10, e.g. when the
augmentation candidates are linearly dependent), it is re-orthonormalized
by a QR step. The span of the K-step basis is kept. Counter _count_reorth.

Diagnostics on the solver (cumulative over all updates)
    _count_nonpos_eig    eigenvalues <= 0 of the Galerkin matrix
    _count_psi_clamped   updates with psi <= 0 (clamped to a floor)
    _count_reorth        re-orthonormalized augmented bases
    _trace_perp          last (robust tr(P_perp C^+), trace difference)
    _trace_dev_max       max relative deviation of the two

Rotation hook: as in make_dlr_ident_rot.py (z_2, initial basis, random
augmentation vectors). No Lanczos start vector any more.

Options (PLAN.md 2.6), constructor arguments of DLRCMAESIso. The defaults
run bitwise as commit a53711d (test U8). psi_0 = (1 - d) psi_old.
    selection   'largest' (default)  largest eigenvalues mu_j of M
                'deviation'          largest |mu_j / psi_0 - 1|
                'kl'                 k largest and r - k smallest, k by the
                                     KL objective
    k_step      'A' (default)        K = C^+ U
                'B'                  K = (C^+ - psi_0 I) U
    rank_ref    'trace' (default)    reference of the rank statistic as
                                     described above
                'background'         psi_0
    sampling    'two' (default)      z_1 (dim. r) and z_2 (dim. n)
                'one'                y = C^(1/2) z, one z (dim. n)
    selection   'logdev'             largest |ln(mu_j / psi_0)| (PLAN.md 2.7)
    rank_rule   'energy' (default)   adaptive rank by the statistic above
                'probe'              probe rule (PLAN.md 2.7): confirmed =
                                     kept pairs (largest |ln x|, x = mu /
                                     psi_0) with |ln x| > probe_tau;
                                     proposal = confirmed + 1; a smaller
                                     proposal is passed on only after
                                     probe_wait generations below (counter
                                     _probe_below, restarted after every
                                     shrink); then the library hysteresis.
                                     No bootstrap. rank_ref has no effect.
    probe_tau   ln 5 (default), probe_wait 1000 (default)
    augment     'best' (default)     candidates: path and best steps
                'worst'              one candidate more, step candidates
                                     alternately worst and best, worst
                                     first
A run started at r = n has no psi yet; psi_0 is then the mean of the
smallest max(1, n//10) eigenvalues of M (flag _psi_known, set at the first
update with r_new < n).
"""

from pathlib import Path

from make_dlr_ident_rot import PATCH_ROTATION_STORE, SRC, apply

HERE = Path(__file__).resolve().parent

# %% Kernels replacing the two Lanczos functions

ISO_SPECTRAL_KERNELS = '''\
@njit(
    types.Tuple((f8, f8))(
        # Return: Tuple(max_eval, min_eval)
        f8_1d,          # lam
        f8,             # psi
        i8,             # dim
        ),
    fastmath=True
    )
def _iso_spectrum_extremes(lam, psi, dim):
    """Exact extreme eigenvalues of C = U diag(lam) U^T + psi P_perp."""

    # Get the extreme eigenvalues in the basis directions
    max_eval = nmax(lam)
    min_eval = nmin(lam)

    # Check if the complement of the basis is non-trivial
    if lam.size < dim:

        # Include the isotropic remainder
        max_eval = max(max_eval, psi)
        min_eval = min(min_eval, psi)

    return max_eval, min_eval


@njit(
    f8_1d(
        # Return: C^(-1/2) vector
        f8_1d,          # vector
        f8_2d,          # basis
        f8_1d,          # lam
        f8,             # psi
        ),
    fastmath=True
    )
def _iso_inverse_sqrt_product(vector, basis, lam, psi):
    """Exact product C^(-1/2) v = U (lam^(-1/2) * a) + psi^(-1/2) v_perp."""

    # Get the coordinates in the basis
    coeffs = basis.T @ vector

    # Apply the inverse square root in the basis directions
    result = basis @ (coeffs / sqrt(lam))

    # Check if the complement of the basis is non-trivial
    if basis.shape[1] < basis.shape[0]:

        # Add the scaled component orthogonal to the basis
        result = result + (vector - basis @ coeffs) / sqrt(psi)

    return result


'''

# %% Kernel replacing _adaptive_bug_step

ISO_NOISE_KERNEL = '''\
@njit(
    f8(                 # Return: noise threshold
        f8_2d,          # steps_aug (lambda x aug_dim)
        f8_1d,          # weights_sorted
        f8,             # lr_rank_mu
        f8,             # psi_ref
        i8,             # bootstrap_size
        f8,             # bootstrap_quantile
        ),
    fastmath=True
    )
def _iso_noise_threshold(steps_aug, weights_sorted, lr_rank_mu, psi_ref,
                         bootstrap_size, bootstrap_quantile):
    """Bootstrap quantile of the largest absolute eigenvalue of
    c_mu sum_i +-w_i y_i y_i^T / psi_ref (Rademacher signs)."""

    # Get the number of steps and the augmented dimension
    n_steps, aug_dim = steps_aug.shape

    # Factor whose columns are the (scaled) steps: noise = F diag(.) F^T
    factor = asfortranarray(steps_aug.T / sqrt(psi_ref))

    # Check if there are fewer steps than dimensions
    if n_steps < aug_dim:

        # F = Q R: F D F^T and R D R^T have the same non-zero eigenvalues
        _, factor_r = qr(factor)
        factor = asfortranarray(factor_r)

    # Initialize the noise spectrum
    noise_spectrum = zeros(bootstrap_size)

    # Loop over the bootstrap sampling size
    for index in range(bootstrap_size):

        # Generate Rademacher multipliers
        signs = 2.0 * (rand(len(weights_sorted)) > 0.5) - 1.0

        # Compute the bootstrap covariance update
        noise_matrix = lr_rank_mu * (
            (factor * (weights_sorted * signs)) @ factor.T
            )

        # Enforce symmetry
        noise_matrix = 0.5 * (noise_matrix + noise_matrix.T)

        # Get the maximum absolute eigenvalue
        noise_eigenvalues, _ = eigh(noise_matrix)
        noise_spectrum[index] = nmax(nabs(noise_eigenvalues))

    # Estimate the empirical noise threshold by the corresponding quantile
    return sort(noise_spectrum)[
        int(bootstrap_quantile * (bootstrap_size - 1))
        ]


'''

ISO_OPTION_KERNELS = '''\
@njit(
    i8_1d(              # Return: indices of the selected pairs, ascending
        f8_1d,          # evals (descending)
        f8,             # psi_zero
        f8,             # trace_total (tr C^+)
        f8,             # floor
        i8,             # dim
        i8,             # rank_new
        i8              # selection (0: largest, 1: deviation, 2: kl,
                        #   3: logdev)
        ),
    fastmath=False
    )
def _iso_select(evals, psi_zero, trace_total, floor, dim, rank_new,
                selection):
    """Select rank_new eigenpairs (PLAN.md 2.6 a)."""

    # Get the number of candidates
    n_evals = evals.size

    # Check if there is nothing to choose
    if selection == 0 or rank_new >= n_evals:

        return arange(min(rank_new, n_evals))

    # Check if the largest deviations from the background are kept
    if selection == 1:

        deviation = nabs(evals / psi_zero - 1.0)

        return sort(argsort(-deviation)[:rank_new])

    # Check if the largest log-deviations are kept (same measure as the
    # confirmation of the probe rule, PLAN.md 2.7)
    if selection == 3:

        deviation = nabs(log(maximum(evals, floor) / psi_zero))

        return sort(argsort(-deviation)[:rank_new])

    # KL: the discarded block is contiguous, keep the k largest and the
    # rank_new - k smallest; minimize sum_sel ln mu + (n - r) ln psi_k
    best_k = rank_new
    best_value = inf
    log_evals = log(maximum(evals, floor))

    for k in range(rank_new, -1, -1):

        # Get the kept variance and log-variance
        n_low = rank_new - k
        kept = nsum(evals[:k]) + nsum(evals[n_evals - n_low:])
        kept_log = nsum(log_evals[:k]) + nsum(log_evals[n_evals - n_low:])

        # Get the remainder by the trace difference
        psi_k = (trace_total - kept) / (dim - rank_new)

        # Skip candidates without positive remainder (only numerically)
        if psi_k <= 0.0:
            continue

        # Evaluate the KL objective (without constants)
        value = kept_log + (dim - rank_new) * log(psi_k)

        if value < best_value:
            best_value = value
            best_k = k

    selected = arange(n_evals)
    n_low = rank_new - best_k

    return hstack((selected[:best_k], selected[n_evals - n_low:]))


'''

ISO_BUG_KERNEL = '''\
@njit(
    types.Tuple((f8_2d, f8_1d, f8, i8, i8, i8, i8, i8, f8, f8, i8))(
        # Return: Tuple(basis_new, lam_new, psi_new, rank_new, streak,
        #   count_nonpos_eig, count_psi_clamped, count_reorth,
        #   trace_perp_robust, trace_perp_diff, probe_below)
        f8_2d,          # basis
        f8_1d,          # lam
        f8,             # psi
        f8_2d,          # steps
        i8_1d,          # sorting
        f8_2d,          # weights
        f8_1d,          # path_cov
        f8,             # lr_cov
        f8,             # lr_rank_one
        f8,             # lr_rank_mu
        i8,             # low_rank_max_dimension
        bo,             # low_rank_is_adaptive
        f8,             # low_rank_energy_tolerance
        i8,             # low_rank_bootstrap_size
        f8,             # low_rank_bootstrap_quantile
        i8,             # streak
        f8,             # update_switch
        f8_2d,          # rotation_t
        i8,             # selection (0: largest, 1: deviation, 2: kl,
                        #   3: logdev)
        i8,             # k_step (0: A, 1: B)
        i8,             # rank_ref (0: trace, 1: background)
        bo,             # psi_known
        i8,             # rank_rule (0: energy, 1: probe)
        i8,             # augment (0: best, 1: worst)
        f8,             # probe_tau
        i8,             # probe_wait
        i8              # probe_below
        ),
    fastmath=True
    )
def _iso_bug_step(
    basis, lam, psi, steps, sorting, weights, path_cov, lr_cov, lr_rank_one,
    lr_rank_mu, low_rank_max_dimension, low_rank_is_adaptive,
    low_rank_energy_tolerance, low_rank_bootstrap_size,
    low_rank_bootstrap_quantile, streak, update_switch, rotation_t,
    selection, k_step, rank_ref, psi_known, rank_rule, augment, probe_tau,
    probe_wait, probe_below):
    """Perform a BUG step for C = U diag(lam) U^T + psi P_perp (PLAN.md 2.3).
    The rank selection arguments are used for low_rank_is_adaptive only.
    """

    # Ensure array layouts
    basis = asfortranarray(basis)
    steps_sorted = ascontiguousarray(steps[sorting])

    # Get the problem dimensionality and current rank
    dim, rank = basis.shape

    # Check if the basis spans the whole space (psi has no effect then)
    full_rank = rank >= dim

    # Determine the maximum rank and the augmentation size
    max_rank = min(2 * rank, dim)
    if augment == 1:
        # One candidate more for the worst steps (PLAN.md 2.7)
        max_rank = min(2 * rank + 1, dim)
    aug_size = max_rank - rank

    # Copy and flatten the weights
    weights_sorted = weights.ravel().copy()

    # Get the indices for the negative weights
    neg_indices = where(weights_sorted < 0.0)[0]

    # Check if any negative weights are present
    if neg_indices.size > 0:

        # Extract negative steps into a contiguous block
        steps_neg = steps_sorted[neg_indices]

        # Exact quadratic forms y^T C^(-1) y (PLAN.md 2.2)
        coeffs_neg = steps_neg @ basis
        quadratic_forms = nsum(coeffs_neg**2 / lam, axis=1)

        # Check if the complement of the basis is non-trivial
        if not full_rank:

            # Add the part orthogonal to the basis
            residual_neg = steps_neg - coeffs_neg @ basis.T
            quadratic_forms += nsum(residual_neg**2, axis=1) / psi

        # Convert into scaling factors as in the library (min(1, n/q))
        factors = minimum(1.0, dim / (quadratic_forms + 1e-15))

        # Apply the weight rescaling using the factors
        weights_sorted[neg_indices] *= factors

    # Lift the weights
    weights_sorted_2d = weights_sorted.reshape((-1, 1))

    # Get the adjusted rank-1 learning rate
    lr_rank_one_adj = (
        (1.0 - update_switch) * lr_rank_one * lr_cov * (2.0 - lr_cov)
        )

    # Get the decay rate and the keep factor 1 - d
    lr_decay = (
        lr_rank_one + lr_rank_mu * nsum(weights_sorted) - lr_rank_one_adj
        )
    keep = 1.0 - lr_decay

    # K-step (PLAN.md 2.6 b): rank-one and rank-mu terms on the basis
    rank_one_term_u = path_cov[:, None] * (path_cov @ basis)
    steps_basis = steps_sorted @ basis
    rank_mu_term_u = steps_sorted.T @ (weights_sorted_2d * steps_basis)

    # Check if the default form A is used: K = C^+ U (the isotropic part
    # drops out, P_perp U = 0); inline expression as in the version without
    # options (a separate kernel changes the rounding at rank 1, test U8)
    if k_step == 0:

        k_slice = (
            lr_rank_one * rank_one_term_u
            + lr_rank_mu * rank_mu_term_u
            + keep * (basis * lam)
            )

    else:

        # Form B: K = (C^+ - (1 - d) psi I) U
        k_slice = (
            lr_rank_one * rank_one_term_u
            + lr_rank_mu * rank_mu_term_u
            + keep * (basis * (lam - psi))
            )

    # Compute the orthonormal basis of the K-step
    q_slice, _ = qr(k_slice)

    # Check if the basis should be augmented (as in the library)
    if aug_size > 0:

        # Initialize the augmentation matrix
        augmentation = zeros((dim, aug_size))

        # Add the covariance evolution path
        augmentation[:, 0] = path_cov - q_slice @ (q_slice.T @ path_cov)

        # Get the number of mutation steps
        n_steps = steps_sorted.shape[0]

        # Loop over the augmentation size
        for index in range(1, aug_size):

            # Check if the next mutation step can be selected
            if index - 1 < n_steps:

                # Get the mutation step
                candidate = steps_sorted[index - 1]

                # Variant: worst and best steps alternately, worst first
                # (augment='worst', PLAN.md 2.7)
                if augment == 1:
                    step_index = index - 1
                    if step_index % 2 == 0:
                        candidate = steps_sorted[
                            n_steps - 1 - step_index // 2]
                    else:
                        candidate = steps_sorted[step_index // 2]

            else:

                # Get a random vector (rotation hook)
                candidate = randn(dim)
                if rotation_t.shape[0] > 0:
                    candidate = rotation_t @ candidate

            # Add the orthogonal vector
            augmentation[:, index] = (
                candidate - q_slice @ (q_slice.T @ candidate)
                )

        # Reorthogonalize against the current basis for stabilization
        for _ in range(2):
            augmentation -= q_slice @ (q_slice.T @ augmentation)

        # Extract the directions for augmentation
        q_augm, _ = qr(augmentation)

        # Merge into the augmented basis
        uhat_aug = hstack((q_slice, q_augm))

    else:

        # Use the non-augmented basis directly
        uhat_aug = q_slice

    # Check the orthonormality of the augmented basis
    count_reorth = 0
    gram = uhat_aug.T @ uhat_aug
    if nmax(nabs(gram - eye(gram.shape[0]))) > 1e-10:

        # Re-orthonormalize (keeps the span of the K-step basis)
        uhat_aug, _ = qr(uhat_aug)
        count_reorth = 1

    # Get the transposed basis and the augmented dimension
    uhat_aug_tr = uhat_aug.T
    aug_dim = uhat_aug.shape[1]

    # Galerkin matrix M = Uhat^T C^+ Uhat, including the isotropic part
    path_aug = uhat_aug_tr @ path_cov
    steps_aug = steps_sorted @ uhat_aug
    basis_proj = uhat_aug_tr @ basis
    m_hat = (
        lr_rank_one * outer(path_aug, path_aug)
        + lr_rank_mu * (steps_aug.T @ (weights_sorted_2d * steps_aug))
        + keep * ((basis_proj * lam) @ basis_proj.T)
        )

    # Check if the complement of the old basis is non-trivial
    if not full_rank:

        # Add the projected isotropic remainder psi (I - A A^T)
        m_hat += (keep * psi) * (
            eye(aug_dim) - basis_proj @ basis_proj.T
            )

    # Enforce the symmetry
    m_hat = 0.5 * (m_hat + m_hat.T)

    # Decompose the Galerkin matrix, descending order
    evals, evecs = eigh(m_hat)
    evals = evals[::-1].copy()
    evecs = evecs[:, ::-1]

    # Count non-positive eigenvalues (C^+ > 0 implies M > 0)
    count_nonpos_eig = 0
    for index in range(evals.size):
        if evals[index] <= 0.0:
            count_nonpos_eig += 1

    # Small positive floor relative to the largest eigenvalue of C^+
    top = evals[0]
    if not full_rank:
        top = max(top, psi)
    floor = finfo(float64).eps * top
    if floor <= 0.0:
        floor = 1e-300

    # Trace of C^+
    trace_cplus = (
        lr_rank_one * (path_cov @ path_cov)
        + lr_rank_mu * nsum(weights_sorted * nsum(steps_sorted**2, axis=1))
        )
    if full_rank:
        trace_cplus += keep * nsum(lam)
    else:
        trace_cplus += keep * (nsum(lam) + (dim - rank) * psi)

    # Background psi_0 = (1 - d) psi (PLAN.md 2.6)
    if psi_known:
        psi_zero = max(keep * psi, floor)
    else:
        n_lowest = max(1, dim // 10)
        psi_zero = max(nsum(evals[dim - n_lowest:]) / n_lowest, floor)

    # Check if the rank should be adapted (PLAN.md 2.4)
    if low_rank_is_adaptive:

        # Check if the background is the reference (PLAN.md 2.6 c)
        if rank_ref == 1:

            psi_ref = psi_zero

        # Check if there is no isotropic remainder
        elif full_rank:

            # Reference variance: mean of the smallest eigenvalues
            n_small = max(1, dim // 10)
            psi_ref = nsum(evals[dim - n_small:]) / n_small

        else:

            # Reference variance: remainder at the current rank
            trace_ref = (
                keep * (nsum(lam) + (dim - rank) * psi)
                + lr_rank_one * (path_cov @ path_cov)
                + lr_rank_mu * nsum(
                    weights_sorted * nsum(steps_sorted**2, axis=1))
                )
            psi_ref = (trace_ref - nsum(evals[:rank])) / (dim - rank)

        # Keep the reference positive
        psi_ref = max(psi_ref, floor)

        # Check if the probe rule proposes the rank (PLAN.md 2.7)
        if rank_rule == 1:

            # Confirmed directions: among the rank pairs with the largest
            # |ln x|, x = mu / psi_0, those with |ln x| > probe_tau
            log_dev = nabs(log(maximum(evals, floor) / psi_zero))
            kept = argsort(-log_dev)[:rank]
            n_confirmed = 0
            for index in kept:
                if log_dev[index] > probe_tau:
                    n_confirmed += 1

            # Proposal: confirmed directions plus one probe; a smaller
            # proposal is passed on only after probe_wait generations below
            rank_wanted = n_confirmed + 1
            if rank_wanted < rank:
                probe_below += 1
            else:
                probe_below = 0
            if rank_wanted < rank and probe_below < probe_wait:
                rank_energy = rank
            else:
                rank_energy = rank_wanted

        else:

            # Signal spectrum: relative deviation from the remainder
            sigma_dev = sort(nabs(evals / psi_ref - 1.0))[::-1]

            # Noise threshold from the bootstrap
            noise_threshold = _iso_noise_threshold(
                steps_aug, weights_sorted, lr_rank_mu, psi_ref,
                low_rank_bootstrap_size, low_rank_bootstrap_quantile
                )

            # Apply a soft filter to the signal spectrum
            signal_spectrum = maximum(sigma_dev - noise_threshold, 0.0)

            # Select the rank from the relative spectral energy
            rank_energy = _energy_rank_selection(
                eigenvalues=signal_spectrum,
                energy_fraction=1.0-low_rank_energy_tolerance,
                min_rank=1
                )

@@LIBRARY_HYSTERESIS@@
        # Probe rule: the wait restarts after every shrink
        if rank_new < rank:
            probe_below = 0

    else:

        # Keep the rank fixed
        rank_new = max(1, min(rank, low_rank_max_dimension, dim))

    # Check if the largest eigenpairs are kept (default; own branch with the
    # slices of the version without options, test U8)
    if selection == 0:

        sel_evals = evals[:rank_new].copy()
        basis_new = uhat_aug @ evecs[:, :rank_new]

    else:

        # Select the eigenpairs (PLAN.md 2.6 a)
        selected = _iso_select(
            evals, psi_zero, trace_cplus, floor, dim, rank_new, selection
            )
        sel_evals = evals[selected]
        basis_new = uhat_aug @ evecs[:, selected]
    lam_new = maximum(sel_evals, floor)

    # Initialize the remainder and its diagnostics
    psi_new = psi
    count_psi_clamped = 0
    trace_perp_robust = 0.0
    trace_perp_diff = 0.0

    # Check if the complement of the new basis is non-trivial
    if rank_new < dim:

        # Old low-rank part: sum_j lam_j ||P_perp u_j||^2 (new basis)
        overlap = basis_new.T @ basis
        perp_old = basis - basis_new @ overlap
        trace_old = nsum(lam * nsum(perp_old**2, axis=0))

        # Old isotropic part: psi tr(P_perp,new P_perp,old)
        if not full_rank:
            trace_old += psi * (
                dim - rank - rank_new + nsum(overlap**2)
                )

        # Rank-one and rank-mu parts orthogonal to the new basis
        perp_path = path_cov - basis_new @ (basis_new.T @ path_cov)
        perp_steps = steps_sorted - (steps_sorted @ basis_new) @ basis_new.T
        trace_mu = nsum(weights_sorted * nsum(perp_steps**2, axis=1))

        # Robust tr(P_perp C^+)
        trace_perp_robust = (
            keep * trace_old
            + lr_rank_one * (perp_path @ perp_path)
            + lr_rank_mu * trace_mu
            )

        # Control: tr C^+ minus the selected eigenvalues
        trace_total_old = nsum(lam)
        if not full_rank:
            trace_total_old += (dim - rank) * psi
        trace_total = (
            keep * trace_total_old
            + lr_rank_one * (path_cov @ path_cov)
            + lr_rank_mu * nsum(weights_sorted * nsum(steps_sorted**2, axis=1))
            )
        trace_perp_diff = trace_total - nsum(sel_evals)

        # Set the isotropic remainder
        psi_new = trace_perp_robust / (dim - rank_new)

        # Clamp non-positive values (only possible numerically)
        if psi_new <= 0.0:
            psi_new = floor
            count_psi_clamped = 1

    return (basis_new, lam_new, psi_new, rank_new, streak, count_nonpos_eig,
            count_psi_clamped, count_reorth, trace_perp_robust,
            trace_perp_diff, probe_below)
'''

# %% Patches of the class part

PATCHES_CLASS = [
    # module docstring
    ('"""\n'
     'Dynamical low-rank covariance matrix adaptation evolution strategy\n'
     '(DLR-CMA-ES).\n'
     '"""\n',
     '"""\n'
     'Dynamical low-rank covariance matrix adaptation evolution strategy\n'
     '(DLR-CMA-ES).\n'
     '\n'
     'Variant iso (studies/iso_variant): isotropic remainder on the\n'
     'complement of the basis, C = U diag(lam) U^T + psi (I - U U^T).\n'
     'Generated by variants/make_dlr_iso.py from seamaze ec782a1, do not\n'
     'edit by hand.\n'
     '"""\n'),
    # import eye
    ("    maximum, minimum, ptp, ones, outer, sort, sqrt, where, zeros)\n",
     "    maximum, minimum, ptp, ones, outer, sort, sqrt, where, zeros, eye)\n"),
    # class name
    ("class DLRCMAES:\n", "class DLRCMAESIso:\n"),
    # docstring of the model
    ("    Here, the covariance matrix is represented as a sum of a low-rank "
     "component\n"
     "    and a residual-variance component:\n"
     "\n"
     "        C = USU^T + diag(psi),\n"
     "\n"
     "    where USU^T captures the learned dependency structure, while psi "
     "accounts\n"
     "    for residual marginal variances.\n",
     "    Variant iso: the covariance matrix is represented as\n"
     "\n"
     "        C = U diag(lam) U^T + psi (I - U U^T),\n"
     "\n"
     "    where lam are the full eigenvalues of C in the basis directions\n"
     "    and the scalar psi is the variance on the complement of U.\n"),
    # logger name
    ("        self.logger = Logging('DLR-CMA-ES', min_log_level)\n",
     "        self.logger = Logging('DLR-CMA-ES-Iso', min_log_level)\n"),
    *PATCH_ROTATION_STORE,
    # options (PLAN.md 2.6): constructor arguments
    ("            rotation=None):\n",
     "            rotation=None,\n"
     "            selection='largest',\n"
     "            k_step='A',\n"
     "            rank_ref='trace',\n"
     "            sampling='two',\n"
     "            rank_rule='energy',\n"
     "            augment='best',\n"
     "            probe_tau=PROBE_TAU,\n"
     "            probe_wait=1000):\n"),
    # options: validation, stored as integer codes for the kernels
    ("        # Variant (iso_variant): optional rotation hook, all\n",
     "        # Variant (iso_variant): options (PLAN.md 2.6, 2.7)\n"
     "        for name, value, allowed in (\n"
     "                ('selection', selection, SELECTIONS),\n"
     "                ('k_step', k_step, K_STEPS),\n"
     "                ('rank_ref', rank_ref, RANK_REFS),\n"
     "                ('sampling', sampling, SAMPLINGS),\n"
     "                ('rank_rule', rank_rule, RANK_RULES),\n"
     "                ('augment', augment, AUGMENTS)):\n"
     "            if value not in allowed:\n"
     "                raise ValueError(\n"
     "                    f'{name} must be one of {allowed}, got {value!r}')\n"
     "        try:\n"
     "            tau_ok = float(probe_tau) > 0.0\n"
     "        except (TypeError, ValueError):\n"
     "            tau_ok = False\n"
     "        if not tau_ok:\n"
     "            raise ValueError(f'probe_tau must be > 0, got {probe_tau!r}')\n"
     "        try:\n"
     "            wait_ok = int(probe_wait) == probe_wait and probe_wait >= 0\n"
     "        except (TypeError, ValueError):\n"
     "            wait_ok = False\n"
     "        if not wait_ok:\n"
     "            raise ValueError(\n"
     "                f'probe_wait must be an integer >= 0, got {probe_wait!r}')\n"
     "        self._selection = SELECTIONS.index(selection)\n"
     "        self._k_step = K_STEPS.index(k_step)\n"
     "        self._rank_ref = RANK_REFS.index(rank_ref)\n"
     "        self._sampling = sampling\n"
     "        self._rank_rule = RANK_RULES.index(rank_rule)\n"
     "        self._augment = AUGMENTS.index(augment)\n"
     "        self._probe_tau = float(probe_tau)\n"
     "        self._probe_wait = int(probe_wait)\n"
     "\n"
     "        # Variant (iso_variant): optional rotation hook, all\n"),
    ("# %% Class definition\n",
     "# Options of the variant (PLAN.md 2.6, 2.7), index = code in the kernels\n"
     "SELECTIONS = ('largest', 'deviation', 'kl', 'logdev')\n"
     "K_STEPS = ('A', 'B')\n"
     "RANK_REFS = ('trace', 'background')\n"
     "SAMPLINGS = ('two', 'one')\n"
     "RANK_RULES = ('energy', 'probe')\n"
     "AUGMENTS = ('best', 'worst')\n"
     "PROBE_TAU = 1.6094379124341003     # ln 5\n"
     "\n"
     "\n"
     "# %% Class definition\n"),
    # initial state
    ("        self._basis, _ = qr(\n"
     "            standard_normal((self._number_of_variables, self.rank))\n"
     "            )\n"
     "        self._core = zeros(self.rank, dtype=float64)\n"
     "        self._psi = ones(self._number_of_variables, dtype=float64)\n",
     "        initial_gauss = standard_normal(\n"
     "            (self._number_of_variables, self.rank))\n"
     "        if self._rotation is not None:\n"
     "            initial_gauss = self._rotation_t @ initial_gauss\n"
     "        self._basis, _ = qr(initial_gauss)\n"
     "\n"
     "        # Variant (iso_variant): full eigenvalues in the basis directions\n"
     "        # and a scalar remainder on the complement, C_0 = I\n"
     "        self._lam = ones(self.rank, dtype=float64)\n"
     "        self._psi_iso = 1.0\n"
     "\n"
     "        # Variant (iso_variant): psi is a remainder (not at start r = n)\n"
     "        self._psi_known = self.rank < self._number_of_variables\n"
     "\n"
     "        # Variant (iso_variant): generations in a row with a probe-rule\n"
     "        # proposal below the rank (PLAN.md 2.7)\n"
     "        self._probe_below = 0\n"
     "\n"
     "        # Variant (iso_variant): diagnostics (PLAN.md 2.3, steps 4, 6)\n"
     "        self._count_nonpos_eig = 0\n"
     "        self._count_psi_clamped = 0\n"
     "        self._count_reorth = 0\n"
     "        self._trace_perp = (0.0, 0.0)\n"
     "        self._trace_dev_max = 0.0\n"),
    # random numbers of the sampling (PLAN.md 2.6 d)
    ("        z_low_rank = self._rng.standard_normal((num_random, self.rank))\n",
     "        if self._sampling == 'two':\n"
     "            z_low_rank = self._rng.standard_normal(\n"
     "                (num_random, self.rank))\n"),
    # sampling
    ("        # Calculate the root of the covariance matrix\n"
     "        sqrt_core = sqrt(maximum(self._core, 0.0))\n"
     "\n"
     "        # Transform the samples into low-rank and noisy components\n"
     "        structured_part = (z_low_rank * sqrt_core) @ self._basis.T\n"
     "        noise_part = z_noise * sqrt(self._psi)\n",
     "        # Variant (iso_variant): rotation hook\n"
     "        if self._rotation is not None:\n"
     "            z_noise = z_noise @ self._rotation\n"
     "\n"
     "        # Variant (iso_variant): y = C^(1/2) z with one random vector\n"
     "        if self._sampling == 'one':\n"
     "            z_low_rank = z_noise @ self._basis\n"
     "\n"
     "        # Transform the samples: full eigenvalues on the basis, scalar\n"
     "        # remainder on its complement\n"
     "        structured_part = (z_low_rank * sqrt(self._lam)) @ self._basis.T\n"
     "        if self.rank < self._number_of_variables:\n"
     "            noise_part = sqrt(self._psi_iso) * (\n"
     "                z_noise - (z_noise @ self._basis) @ self._basis.T)\n"
     "        else:\n"
     "            noise_part = 0.0\n"),
    # natural gradient
    ("        low_rank_gradient = (\n"
     "            self._basis @ (self._core * (self._basis.T @ gradient))\n"
     "            )\n"
     "        natural_gradient = low_rank_gradient + self._psi * gradient\n",
     "        coeffs = self._basis.T @ gradient\n"
     "        natural_gradient = self._basis @ (self._lam * coeffs)\n"
     "        if self.rank < self._number_of_variables:\n"
     "            natural_gradient = natural_gradient + self._psi_iso * (\n"
     "                gradient - self._basis @ coeffs)\n"),
    # _tell call
    ("            self._basis,\n"
     "            self._core,\n"
     "            self._psi,\n"
     "            self._path_sigma,\n",
     "            self._basis,\n"
     "            self._lam,\n"
     "            self._psi_iso,\n"
     "            self._path_sigma,\n"),
    # exact condition check
    ("            # Approximate the maximum and minimum eigenvalue\n"
     "            max_eval, min_eval = _lanczos_spectrum_extremes(\n"
     "                self._basis, self._core, self._psi\n"
     "                )\n",
     "            # Variant (iso_variant): exact extreme eigenvalues\n"
     "            max_eval, min_eval = _iso_spectrum_extremes(\n"
     "                self._lam, self._psi_iso, self._number_of_variables\n"
     "                )\n"),
    ]

# Covariance update call in tell (replaced as a block)
TELL_UPDATE_START = "            # Update the covariance factors\n"
TELL_UPDATE_END = "            self._streak = streak\n"
TELL_UPDATE_NEW = '''\
            # Variant (iso_variant): update with isotropic remainder
            (basis_new, lam_new, psi_new, rank_new, streak, n_nonpos,
             n_clamped, n_reorth, trace_robust, trace_diff, probe_below
             ) = _iso_bug_step(
                self._basis,
                self._lam,
                self._psi_iso,
                self._steps,
                sorting,
                self._weights,
                self._path_cov,
                self._lr_cov,
                self._lr_rank_one,
                self._lr_rank_mu,
                self._low_rank_max_dimension,
                self._low_rank_is_adaptive,
                self._low_rank_energy_tolerance,
                self._low_rank_bootstrap_size,
                self._low_rank_bootstrap_quantile,
                self._streak,
                update_switch,
                self._rotation_t,
                self._selection,
                self._k_step,
                self._rank_ref,
                self._psi_known,
                self._rank_rule,
                self._augment,
                self._probe_tau,
                self._probe_wait,
                self._probe_below
                )

            # Save the covariance state variables
            self._basis = basis_new
            self._lam = lam_new
            self._psi_iso = psi_new
            self.rank = rank_new
            self._streak = streak
            self._probe_below = probe_below
            if rank_new < self._number_of_variables:
                self._psi_known = True

            # Variant (iso_variant): counters and trace check
            self._count_nonpos_eig += n_nonpos
            self._count_psi_clamped += n_clamped
            self._count_reorth += n_reorth
            self._trace_perp = (trace_robust, trace_diff)
            if rank_new < self._number_of_variables:
                trace_dev = abs(trace_robust - trace_diff) / max(
                    abs(trace_robust), 1e-300)
                self._trace_dev_max = max(self._trace_dev_max, trace_dev)
                self.logger.debug(
                    f'tr(P_perp C+): robust {trace_robust:.6e}, '
                    f'difference {trace_diff:.6e}, rel. dev. {trace_dev:.2e}'
                    )
'''

# %% Patches of the kernel part

PATCHES_KERNELS = [
    # _tell: signature and exact C^(-1/2)
    ("        f8_2d,          # basis\n"
     "        f8_1d,          # core\n"
     "        f8_1d,          # psi\n"
     "        f8_1d,          # path_sigma\n",
     "        f8_2d,          # basis\n"
     "        f8_1d,          # lam (variant iso)\n"
     "        f8,             # psi (variant iso, scalar)\n"
     "        f8_1d,          # path_sigma\n"),
    ("    steps, sorting, weights, basis, core, psi, path_sigma, path_cov, "
     "mean,\n",
     "    steps, sorting, weights, basis, lam, psi, path_sigma, path_cov, "
     "mean,\n"),
    ("        * _lanczos_inverse_sqrt_product(elite_mean_step, basis, core, "
     "psi)\n",
     "        * _iso_inverse_sqrt_product(elite_mean_step, basis, lam, psi)\n"),
    ]

# Lanczos kernels (replaced as a block, up to the start of _tell)
LANCZOS_START = ("@njit(\n"
                 "    types.Tuple((f8, f8))(\n"
                 "        # Return: Tuple(max_eval, min_eval)\n")
LANCZOS_END = ("@njit(\n"
               "    types.Tuple((f8_1d, f8_1d, f8, f8_1d, f8))(\n")

# Restriction, hysteresis and rank step, copied from the library source
HYSTERESIS_START = (
    "        # Restrict the proposed rank to the available dimensions\n")
HYSTERESIS_END = (
    "        rank_new = max(1, min(rank + rank_delta, low_rank_max_dimension, "
    "dim))\n")

# _adaptive_bug_step (replaced as a block, up to the end of the file)
BUG_START = ("@njit(\n"
             "    types.Tuple((f8_2d, f8_1d, f8_1d, i8, i8))(\n")


def extract_block(text, start, end):
    """Text from marker start to marker end (inclusive, each unique)."""
    assert text.count(start) == 1, start
    assert text.count(end) == 1, end
    return text[text.index(start):text.index(end) + len(end)]


def replace_block(text, start, end, new, include_end=False):
    """Replace text[start marker : end marker] (each unique) by new."""
    assert text.count(start) == 1, start
    i = text.index(start)
    if end is None:
        j = len(text)
    else:
        assert text.count(end) == 1, end
        j = text.index(end) + (len(end) if include_end else 0)
    assert i < j, (start, end)
    return text[:i] + new + text[j:]


if __name__ == '__main__':
    text = SRC.read_text(encoding='utf-8').replace('\r\n', '\n')
    hysteresis = extract_block(text, HYSTERESIS_START, HYSTERESIS_END)
    assert ISO_BUG_KERNEL.count('@@LIBRARY_HYSTERESIS@@\n') == 1
    bug_kernel = ISO_BUG_KERNEL.replace('@@LIBRARY_HYSTERESIS@@\n',
                                        hysteresis + '\n')
    text = apply(text, PATCHES_CLASS)
    text = replace_block(text, TELL_UPDATE_START, TELL_UPDATE_END,
                         TELL_UPDATE_NEW, include_end=True)
    text = replace_block(text, LANCZOS_START, LANCZOS_END,
                         ISO_SPECTRAL_KERNELS)
    text = apply(text, PATCHES_KERNELS)
    text = replace_block(text, BUG_START, None,
                         ISO_NOISE_KERNEL + ISO_OPTION_KERNELS + bug_kernel)
    # No library kernel that works on core/psi may remain
    for name in ('_lanczos_spectrum_extremes', '_lanczos_inverse_sqrt_product',
                 '_adaptive_bug_step', 'self._core', 'self._psi\n',
                 'self._psi[', 'self._psi)', 'self._psi,',
                 'self._psi '):
        assert name not in text, name
    (HERE / 'dlr_variant_iso.py').write_text(text, encoding='utf-8')
    print('written dlr_variant_iso.py')
