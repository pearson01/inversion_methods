"""
AR(1)/OU treatment of same-site, temporally-correlated observation residuals.

`bristau` assimilates a whole calendar month as one joint Kalman update,
still assuming a diagonal observation-error covariance across every
observation in it. In reality, transport-model error at a given site is
correlated over a timescale of hours to a few days (see e.g. Brunner et al.
2012), so nearby-in-time observations at the same site are not independent
evidence the way a diagonal R assumes.

This module adds an optional, temporally-invariant correlation-length
hyperparameter `tau` (in hours), modelling same-site residual correlation as
phi(gap) = exp(-gap / tau) (a continuous-time AR(1)/Ornstein-Uhlenbeck
process). Because an AR(1)/OU process has a tridiagonal precision matrix,
removing the correlation is a cheap, one-shot, vectorised GLS decorrelation
transform applied directly to the fixed (Y, Hz) data -- it never touches the
evolving state, so it can be recomputed once per Gibbs iteration (after
`tau` and `sigma2_exc` are resampled) with no changes needed to the
Kalman-gain/Woodbury machinery in `bristau_filter_sampler.py` or
`matrix_identities.py`. The transform only removes correlation
(whiten_observations()'s own output covariance is diag(err_var), not I);
the accompanying variance normalisation that completes the whitening is
applied implicitly downstream, via err_var_inv, by the existing diagonal-R
Kalman-gain machinery.

The correlation is modelled within each period only. The first observation
at each site in a period would otherwise be decorrelated against an
observation from an earlier period, which depends on that period's state.
With tau > 0 these observations are conditioned on rather than modelled:
whiten_observations() gives them infinite variance and
sigma_exc.sigma2_exc_log_posterior() leaves them out, so every factor of the
likelihood involves a single period's state. Later observations in the
period are still decorrelated against them.

`tau_resid = 0.0` (the default) disables this entirely: phi is 0
everywhere, whiten_observations() returns Y/Hz unchanged and err_var exactly
as computed before this module existed.
"""

import os

import numba
import numpy as np


def tau_scheme_select(config):
    """
    Select the tau (residual-correlation-length) scheme from
    config.tau_resid, mirroring kappa_x_scheme_select / sigma_exc_scheme_select.
    """
    tau_is_fixed = (
        isinstance(config.tau_resid, (int, float, np.integer, np.floating))
        and not isinstance(config.tau_resid, (bool, np.bool_))
    )

    if tau_is_fixed:
        scheme = "fixed"
        fixed_tau = float(config.tau_resid)

        if not np.isfinite(fixed_tau):
            raise ValueError("Fixed config.tau_resid must be finite.")

        if fixed_tau < 0:
            raise ValueError("Fixed config.tau_resid must be non-negative.")

    elif isinstance(config.tau_resid, str):
        scheme = " ".join(config.tau_resid.lower().split())
        fixed_tau = None

    else:
        raise TypeError("config.tau_resid must be a numeric fixed value (hours) or 'global'.")

    valid_schemes = {"fixed", "global"}

    if scheme not in valid_schemes:
        raise ValueError(f"Unknown config.tau_resid value: {config.tau_resid!r}. Expected one of {sorted(valid_schemes)} or a numeric value.")

    return scheme, fixed_tau


def tau_trace_params(scheme):
    return ["global"], 1


def initialise_tau(scheme, fixed_tau, initial_tau):
    if scheme == "fixed":
        return float(fixed_tau)
    return float(initial_tau)


def _gap_hours(t_new, t_old):
    if isinstance(t_new, np.datetime64):
        return (t_new - t_old) / np.timedelta64(1, "h")
    return float(t_new - t_old)


def prepare_tau_resid_indexing(Y_dic, Hz_dic, Ytime_dic, siteindicator_dic, sigma_obs_dic, nperiod):
    """
    One-time precomputation of same-site temporal adjacency.

    This depends only on the fixed, raw Y/Hz/Ytime/siteindicator/sigma_obs
    data, not on any Gibbs-sampled hyperparameter, so it only needs to be
    computed once per inversion run rather than once per iteration.

    Returns
    -------
    prev_Y_dic, prev_H_dic : dict[int, np.ndarray]
        Per period: the raw Y value / Hz row of the preceding same-site
        observation in the same period. Zero where no preceding observation
        exists (that observation is the first of its site in the period).
    prev_sigma_obs_dic : dict[int, np.ndarray]
        Per period: sigma_obs of that preceding same-site observation. Zero
        where no preceding observation exists.
    gap_dic : dict[int, np.ndarray]
        Per period: the time gap in hours to that preceding observation.
    has_prev_dic : dict[int, np.ndarray of bool]
        Per period: whether a preceding same-site observation exists in the
        same period.
    gap_flat : np.ndarray
        Per-observation gap, in the flat order
        np.concatenate([Y_dic[t] for t in range(nperiod)]) -- the same order
        `state_residuals` is built in by `augmented_backward_sampler`.
    prev_index_flat : np.ndarray of int
        For each observation (same flat order as above), the flat index of
        its preceding same-site observation, or -1 if none.
    """
    prev_Y_dic, prev_H_dic, prev_sigma_obs_dic, gap_dic, has_prev_dic = {}, {}, {}, {}, {}
    gap_flat_parts, prev_index_flat_parts = [], []

    flat_offset = 0

    for t in range(nperiod):
        # Reset every period: predecessors are only looked for within the
        # same period (see the module docstring).
        last_time, last_Y, last_H, last_sigma_obs, last_flat_index = {}, {}, {}, {}, {}
        Y = Y_dic[t]
        H = Hz_dic[t]
        times = Ytime_dic[t]
        sites = siteindicator_dic[t]
        sigma_obs = sigma_obs_dic[t]
        n = len(Y)

        prev_Y = np.zeros(n, dtype=float)
        # Same dtype as H, so a float32 H (h_precision = "float32") gives a
        # float32 prev_H rather than a float64 copy twice the size.
        prev_H = np.zeros_like(H)
        prev_sigma_obs = np.zeros(n, dtype=float)
        gap = np.zeros(n, dtype=float)
        has_prev = np.zeros(n, dtype=bool)
        prev_index = np.full(n, -1, dtype=int)

        # Process in time order so "preceding observation" is correct even
        # if a period's rows aren't already time-sorted; results are written
        # back at each row's original position.
        order = np.argsort(times, kind="stable")

        for idx in order:
            site = sites[idx]

            if site in last_time:
                prev_Y[idx] = last_Y[site]
                prev_H[idx] = last_H[site]
                prev_sigma_obs[idx] = last_sigma_obs[site]
                gap[idx] = _gap_hours(times[idx], last_time[site])
                has_prev[idx] = True
                prev_index[idx] = last_flat_index[site]

            last_time[site] = times[idx]
            last_Y[site] = Y[idx]
            last_H[site] = H[idx]
            last_sigma_obs[site] = sigma_obs[idx]
            last_flat_index[site] = flat_offset + idx

        prev_Y_dic[t] = prev_Y
        prev_H_dic[t] = prev_H
        prev_sigma_obs_dic[t] = prev_sigma_obs
        gap_dic[t] = gap
        has_prev_dic[t] = has_prev
        gap_flat_parts.append(gap)
        prev_index_flat_parts.append(prev_index)
        flat_offset += n

    gap_flat = np.concatenate(gap_flat_parts)
    prev_index_flat = np.concatenate(prev_index_flat_parts)

    return prev_Y_dic, prev_H_dic, prev_sigma_obs_dic, gap_dic, has_prev_dic, gap_flat, prev_index_flat


def match_numba_threads_to_blas():
    """
    Give numba the same number of threads as BLAS (OMP_NUM_THREADS).

    whiten_observations() runs its heaviest step on numba threads (see
    _subtract_scaled_previous_rows below). numba ignores OMP_NUM_THREADS:
    by default it starts one thread per CPU the process can see. Every
    chain is its own process, so on a 16-CPU slurm job with nchain = 4 that
    would be 4 x 16 = 64 numba threads competing for 16 cores.

    numba's thread count is a per-process setting, so this has to be called
    inside each chain's own process -- augmented_ffbs_mxkf_gibbs_multi_slice
    calls it once, during its setup, before the Gibbs loop starts.

    An explicitly set NUMBA_NUM_THREADS always wins and is left alone, as is
    numba's default when OMP_NUM_THREADS isn't set either.

    Returns
    -------
    int
        The number of threads numba will now use.
    """
    if "NUMBA_NUM_THREADS" not in os.environ and "OMP_NUM_THREADS" in os.environ:
        try:
            requested = int(os.environ["OMP_NUM_THREADS"])
        except ValueError:
            requested = None

        if requested is not None:
            # numba can't go above the size of the thread pool it started
            # with (numba.config.NUMBA_NUM_THREADS, one per visible CPU).
            numba.set_num_threads(max(1, min(requested, numba.config.NUMBA_NUM_THREADS)))

    return numba.get_num_threads()


@numba.njit(parallel=True)
def _subtract_scaled_previous_rows(Hz, prev_H, phi_mean, out):
    """
    Fill out[i, :] = Hz[i, :] - phi_mean[i] * prev_H[i, :] for every row i.

    This is exactly the numpy expression Hz - phi_mean[:, None] * prev_H,
    written as a loop numba compiles to machine code. On large runs Hz is
    tens of MB per period, and that expression's speed is limited by memory
    traffic rather than arithmetic: numpy makes at least two full passes
    over arrays that size, on a single thread. This loop makes one pass,
    with the rows shared out across numba's threads.

    The result is bit-for-bit identical to the numpy expression, for any
    number of threads: each element is the same single multiply and
    subtract, done independently of every other element. Don't add
    fastmath=True -- it lets the compiler fuse the multiply and subtract,
    which changes the last bits of the result.

    Works for float64 or float32 Hz/prev_H/out (numba compiles a separate
    version for each). With float32 arrays the multiply and subtract are
    done in float64, because phi_mean is float64, and rounded once when
    stored in out.

    Compiled on first call (about 2 s, once per chain process).
    """
    for i in numba.prange(Hz.shape[0]):
        scale = phi_mean[i]
        for j in range(Hz.shape[1]):
            out[i, j] = Hz[i, j] - scale * prev_H[i, j]


def whiten_observations(Y_dic, Hz_dic, sigma_obs_dic, prev_Y_dic, prev_H_dic, prev_sigma_obs_dic, gap_dic, has_prev_dic, sigma2_exc, tau, nperiod):
    """
    One-shot GLS whitening transform for the AR(1)/OU residual-correlation
    model, phi(gap) = exp(-gap / tau).

    Only ever uses fixed, precomputed data (Y_dic, Hz_dic, and the same-site
    adjacency from prepare_ar1_indexing) -- never the evolving state -- so it
    is cheap to recompute every Gibbs iteration as new tau/sigma2_exc values
    are drawn, and its output (Y, Hz, err_var) can be fed directly into the
    existing, unmodified diagonal-R Kalman-gain machinery.

    phi is the *correlation* between an observation's residual and its
    preceding same-site residual, not a raw AR coefficient, so the two need
    not share the same marginal variance (err_var = sigma2_exc +
    sigma_obs**2 can differ between them if sigma_obs does). For jointly
    Gaussian residuals with correlation phi and marginal variances
    err_var_i, err_var_prev:

        E[r_i | r_prev]   = phi * sqrt(err_var_i / err_var_prev) * r_prev
        Var(r_i | r_prev) = err_var_i * (1 - phi**2)

    so the ratio sqrt(err_var_i / err_var_prev) is applied when subtracting
    off the predecessor's contribution to Y/Hz; it doesn't enter the
    variance term, which is already exact in terms of err_var_i alone. The
    ratio reduces to 1 (recovering the earlier, simpler form) whenever
    sigma_obs is constant across a same-site pair.

    With tau > 0, rows with no predecessor in their period are dropped from
    the likelihood: their err_var is inf, so err_var_inv = 0 gives them zero
    weight in the Kalman update. Their Y/Hz are returned unchanged.

    tau <= 0 (including the disabled default) returns Y_dic/Hz_dic unchanged
    and err_var computed exactly as before this module existed.
    """
    Y_out, Hz_out, err_var_out = {}, {}, {}

    for t in range(nperiod):
        sigma_obs = sigma_obs_dic[t]
        err_var = sigma2_exc + sigma_obs**2

        if tau is None or tau <= 0:
            Y_out[t] = Y_dic[t]
            Hz_out[t] = Hz_dic[t]
            err_var_out[t] = err_var
            continue

        has_prev = has_prev_dic[t]
        phi = np.where(has_prev, np.exp(-gap_dic[t] / tau), 0.0)

        # Correlations below the machine epsilon of H's dtype have no
        # representable effect on the whitened H (and for float64, 1 - phi**2
        # already rounds to 1 for phi < ~1e-8). Left in, exp() underflows to
        # subnormal values once gap / tau > ~708, and those propagate into
        # Hz_out wherever Hz is zero, making every later BLAS call on Hz_out
        # (the per-period Gram matrix in particular) ~100x slower. For a
        # float32 H the cut-off is float32's epsilon (~1e-7), which also
        # keeps phi * prev_H out of float32's subnormal range (see
        # FLOAT32_FLUSH_TO_ZERO_BELOW in precision.py). For a float64 H it is
        # float64's epsilon, as before.
        phi[phi < np.finfo(Hz_dic[t].dtype).eps] = 0.0

        err_var_prev = sigma2_exc + prev_sigma_obs_dic[t]**2
        ratio = np.where(has_prev, np.sqrt(err_var / np.maximum(err_var_prev, 1e-12)), 1.0)
        phi_mean = phi * ratio

        Y_out[t] = Y_dic[t] - phi_mean * prev_Y_dic[t]

        # Hz_out[t] = Hz_dic[t] - phi_mean[:, None] * prev_H_dic[t], done by a
        # compiled, multi-threaded loop because on large runs this one line
        # is most of the function's cost. Same result, bit for bit. Hz_out
        # has the same dtype as Hz (float32 with h_precision = "float32").
        Hz_out[t] = np.empty(Hz_dic[t].shape, dtype=Hz_dic[t].dtype)
        _subtract_scaled_previous_rows(Hz_dic[t], prev_H_dic[t], phi_mean, Hz_out[t])

        # Rows with no predecessor in this period are dropped from the likelihood.
        err_var_out[t] = np.where(has_prev, err_var * (1.0 - phi**2), np.inf)

    return Y_out, Hz_out, err_var_out


def prepare_tau_sampler_inputs(state_residuals, sigma_obs, sigma2_exc, prev_index_flat):
    """
    Build the standardised-residual arrays consumed by sample_tau(), from the
    raw (unwhitened) residuals of the just-completed FFBS sweep.
    """
    err_var = sigma2_exc + sigma_obs**2
    standardised = state_residuals / np.sqrt(err_var)

    has_prev = prev_index_flat >= 0
    prev_standardised = np.zeros_like(standardised)
    prev_standardised[has_prev] = standardised[prev_index_flat[has_prev]]

    return standardised, prev_standardised, has_prev


def update_tau_resid(state_residuals, sigma_obs, tau_aprior, tau_bprior, tau_max, tau_scheme, tau_current, fixed_tau, sigma2_exc_current, obs_prev_index_flat, obs_gap_flat, rng=None):


    if tau_scheme == "fixed":
            tau_current = fixed_tau
    else:
        standardised, prev_standardised, has_prev = prepare_tau_sampler_inputs(
            state_residuals, sigma_obs, sigma2_exc_current, obs_prev_index_flat,
        )
        tau_current = sample_tau(
            tau_current, tau_max, standardised, prev_standardised, has_prev,
            obs_gap_flat, tau_aprior, tau_bprior, rng=rng,
            )
    return tau_current


def tau_log_posterior(log_tau, tau_max, standardised, prev_standardised, has_prev, gap, alpha_prior, beta_prior):
    """
    Log posterior for tau under a scaled-Beta prior on tau / tau_max,
    mirroring sigma_exc.sigma2_exc_log_posterior's slice-sampler-friendly
    log-transformed form.
    """
    tau = np.exp(log_tau)

    if tau <= 0 or tau >= tau_max:
        return -np.inf

    phi = np.where(has_prev, np.exp(-gap / tau), 0.0)
    variance = np.where(has_prev, np.maximum(1.0 - phi**2, 1e-12), 1.0)
    innovation = standardised - phi * prev_standardised

    # Rows with no preceding same-site observation in their period are
    # dropped from the likelihood (see whiten_observations), so they're
    # excluded.
    loglik = -0.5 * np.sum(np.where(has_prev, np.log(variance) + innovation**2 / variance, 0.0))

    z = tau / tau_max
    logprior = (alpha_prior - 1) * np.log(z) + (beta_prior - 1) * np.log1p(-z)

    return loglik + logprior + log_tau  # Jacobian for tau = exp(log_tau)


def sample_tau(tau_current, tau_max, standardised, prev_standardised, has_prev, gap, alpha_prior, beta_prior, w=1.0, m=100, rng=None):
    """
    Slice sampler for tau, directly analogous to sigma_exc.sample_sigma2_exc.

    rng : numpy.random.Generator, optional
        Source of randomness for this draw. Defaults to plain
        `numpy.random` (today's exact behaviour) when not supplied; pass a
        seeded Generator for a reproducible chain.
    """
    if rng is None:
        rng = np.random

    s_current = np.log(tau_current)
    s_upper = np.log(tau_max)

    if not np.isfinite(s_current):
        raise ValueError("Current tau has non-finite log posterior")

    logp = lambda s: tau_log_posterior(s, tau_max, standardised, prev_standardised, has_prev, gap, alpha_prior, beta_prior)

    logp_current = logp(s_current)
    if not np.isfinite(logp_current):
        # A NaN/inf here would make the shrinkage loop below run forever.
        raise FloatingPointError(f"tau log posterior is {logp_current} at the current value {tau_current}; the standardised residuals are probably non-finite")

    logy = logp_current - rng.exponential(1)

    u = rng.uniform()
    L = s_current - w * u
    R = L + w
    R = min(R, s_upper)

    j = int(np.floor(m * rng.uniform()))
    k = (m - 1) - j

    while j > 0 and logp(L) > logy:
        L -= w
        j -= 1

    while k > 0 and R < s_upper and logp(R) > logy:
        R += w
        R = min(R, s_upper)
        k -= 1

    while True:
        s_new = rng.uniform(L, R)

        if logp(s_new) > logy:
            return np.exp(s_new)
        elif s_new < s_current:
            L = s_new
        else:
            R = s_new
