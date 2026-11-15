import re
import time
from pathlib import Path

import numpy as np
import xarray as xr
import arviz as az
from scipy.stats import beta, invgamma
from pandas import date_range, to_datetime
from dataclasses import dataclass

from inversion_methods.bristau.sigma_exc import update_sigma2_exc, sigma_exc_scheme_select, initialise_sigma2_exc
from inversion_methods.bristau.siqma_qx import update_sigma2_qx, sigma_qx_scheme_select, initialise_sigma2_qx_vector, sigma_qx_trace_params, build_group_id_coordinate
from inversion_methods.bristau.kappa_x import update_kappa_x, update_kappa_x_marginal, kappa_x_scheme_select, initialise_kappa_x_vector, kappa_x_trace_params, kappa_x_upper_bound, resolve_kappa_x_minfold
from inversion_methods.bristau.bristau_filter_sampler import iterative_augmented_mxkf, augmented_backward_sampler, amxkf_inputs
from inversion_methods.bristau.precision import check_h_precision, store_at_h_precision, observations_minus_reference
from inversion_methods.manipulation.lognormal_transformations import state_vector_mu_transform
from inversion_methods.bristau.tau_resid import tau_scheme_select, tau_trace_params, initialise_tau, update_tau_resid, prepare_tau_resid_indexing, whiten_observations, prepare_tau_sampler_inputs, sample_tau, match_numba_threads_to_blas

from openghg_inversions import utils, convert
from openghg_inversions.hbmcmc.hbmcmc_output import define_output_filename

# How often (in completed Gibbs iterations) each chain prints its cumulative
# CPU time; see log_chain_timing in augmented_ffbs_mxkf_gibbs_multi_slice.
TIMING_EVERY = 50


@dataclass
class MessyInput:
    start_date: str
    end_date: str
    Hx: np.ndarray
    Y: np.ndarray
    Ytime: np.ndarray
    sigma_obs: np.ndarray
    siteindicator: np.ndarray
    nxout: int
    Hbc: np.ndarray | None = None
    use_bc: bool = False
    # h_precision: "float64" (default) or "float32", the precision H is
    # stored at. See InversionParameters in bristau.py and precision.py.
    h_precision: str = "float64"


@dataclass
class InversionInput:
    Y_dic: dict
    sigma_obs_dic: dict
    Ytime_dic: dict
    Hz_dic: dict
    Hx_dic: dict
    Hbc_dic: dict
    siteindicator_dic: dict
    nperiod: int
    nbc: int | None
    nxout: int = 6
    nr: int = 2
    nbasis: int | None = None
    xprior: dict | None = None
    bcprior: dict | None = None
    rprior: dict | None = None
    sigma2_exc_prior: dict | None = None
    sigma2_qx_prior: dict | None = None
    sigma_qbc: float | None = None
    sigma_qr: float | None = None
    kappa_x_prior: dict | None = None
    iterations: int | None = 2500
    burn: int | None = None
    inner_group_id: np.ndarray | None = None
    ningroup: int | None = None
    sigma_exc: str | float | None = 'global additive'
    sigma_exc_max: float | None = 100.0
    sigma_qx: str | float = "inner outer"
    sigma_qx_max: float | None = 0.5
    kappa_x: str | float | None = 0.0
    kappa_x_minfold: int | str | None = 1
    kappa_bc: None = None
    kappa_r: float | None = 0.0
    joint_kappa_sigma_qx: bool = True
    tau_resid: str | float | None = 0.0
    tau_resid_prior: dict | None = None
    tau_resid_max: float | None = 200
    analysis_form: str = "information"
    warm_start: bool = False
    gn_stopping_rule: str = "cost"
    gn_tol: float | None = None
    gn_max_inner_iters: int = 10
    # mean_correction: report post-hoc mean-corrected flux paths (see
    # InversionParameters in bristau.py and augmented_backward_sampler).
    mean_correction: bool = False
    # h_precision: the precision Hz_dic, Hx_dic and Hbc_dic are stored at,
    # "float64" (default) or "float32". Set by bristau_monthly_dictionaries,
    # which is where H is converted. See precision.py.
    h_precision: str = "float64"


def bristau_monthly_dictionaries(config: MessyInput) -> InversionInput:

    """
    Manipulates inversion data into dictionaries separated by month.
    """

    Y_dic = {}
    sigma_obs_dic = {}
    Ytime_dic = {}
    Hz_dic = {}
    Hx_dic = {}
    siteindicator_dic = {}
    allmonth = date_range(config.start_date, config.end_date, freq="MS")[:-1]
    Ymonth = to_datetime(config.Ytime).to_period("M")
    nperiod = len(allmonth)
    HxT = config.Hx.T
    h_precision = check_h_precision(config.h_precision)

    if config.use_bc:
        nbc = config.Hbc.shape[0]
        # bc_count = np.arange(0, nbc, nperiod)
        Hbc_dic = {}
        HbcT = config.Hbc.T
    else:
        nbc = None
        Hbc_dic = None

    if config.nxout > 0:
        nr = 2
    else:
        nr = 1

    for period, timestamp in enumerate(allmonth):
        mnth = timestamp.month
        yr = timestamp.year
        mnthloc = np.where(np.logical_and(Ymonth.month == mnth, Ymonth.year == yr))[0]
        Y_dic[period] = config.Y[mnthloc]
        sigma_obs_dic[period] = config.sigma_obs[mnthloc]
        Ytime_dic[period] = config.Ytime[mnthloc]
        # H is stored at the precision chosen by h_precision: unchanged for
        # "float64" (the default), a float32 copy for "float32".
        Hx_dic[period] = store_at_h_precision(HxT[mnthloc, :], h_precision)
        siteindicator_dic[period] = config.siteindicator[mnthloc]
        if config.use_bc:
            Hbc_dic[period] = store_at_h_precision(HbcT[mnthloc, :], h_precision)
            Hz_dic[period] = np.hstack((Hx_dic[period], Hbc_dic[period]))
        else:
            Hz_dic[period] = Hx_dic[period]
        
        # Hr has the same dtype as the rest of Hz: np.hstack would otherwise
        # turn a float32 Hz back into float64.
        Hr = np.zeros((len(Y_dic[period]), nr), dtype=Hz_dic[period].dtype)
        Hz_dic[period] = np.hstack((Hz_dic[period], Hr))


    return InversionInput(Y_dic=Y_dic, 
                        sigma_obs_dic=sigma_obs_dic,
                        Ytime_dic=Ytime_dic, 
                        Hz_dic=Hz_dic,
                        Hx_dic=Hx_dic,
                        Hbc_dic=Hbc_dic,
                        siteindicator_dic=siteindicator_dic,
                        nperiod=nperiod,
                        nbc=nbc,
                        nxout=config.nxout,
                        nr=nr,
                        h_precision=h_precision) 


def prior_parser(prior):

    if prior["pdf"] in ["normal", "lognormal"]:

        return prior["mu"], prior["sigma"]
    
    elif prior["pdf"] in ["beta", "inv-gamma", "inverse gamma"]:

        return prior["shape"], prior["scale"]

    else:

        raise ValueError(f"Your choice of prior is rather whack, check that ini file for {prior}")


def initial_quantile(chain_index, nchain, parameter_index):
    """
    Prior quantile at which a chain starts one hyperparameter.

    Chains are spread evenly over the central 90% of each prior
    (5th to 95th percentile). The order is rotated by one place for each
    hyperparameter, so no chain starts every hyperparameter low (or high).
    For example, with 4 chains:

                 kappa_x  sigma2_qx  sigma2_exc  tau
        chain 0   0.05     0.35       0.65       0.95
        chain 1   0.35     0.65       0.95       0.05
        chain 2   0.65     0.95       0.05       0.35
        chain 3   0.95     0.05       0.35       0.65

    A single chain starts every hyperparameter at its prior median.
    """
    if nchain == 1:
        return 0.5

    quantiles = np.linspace(0.05, 0.95, nchain)

    return quantiles[(chain_index + parameter_index) % nchain]


def analysis_form_select(config):
    """
    Normalise and validate config.analysis_form, the choice of Kalman gain /
    analysis covariance calculation used by iterative_analysis_update.
    """
    if not isinstance(config.analysis_form, str):
        raise TypeError("config.analysis_form must be 'information' or 'woodbury'.")

    analysis_form = " ".join(config.analysis_form.lower().split())

    valid_forms = {"information", "woodbury"}

    if analysis_form not in valid_forms:
        raise ValueError(f"Unknown config.analysis_form value: {config.analysis_form!r}. Expected one of {sorted(valid_forms)}.")

    return analysis_form


def gn_progress_message(sampler_inputs, period_labels, iteration_seconds, nworst=5):
    """
    Summary of one iteration's Gauss-Newton analysis updates (see
    iterative_analysis_update): how many periods converged, the iterations
    used, the predicted decrease in J left at the returned means, the time
    spent, and the worst periods that did not converge.
    """
    converged = sampler_inputs.gn_converged
    steps = sampler_inputs.gn_steps
    decrease = sampler_inputs.gn_decrease

    message = (
        f"        Gauss-Newton: {converged.sum()}/{converged.size} periods converged"
        f" | iterations mean {steps.mean():.1f}, max {steps.max()}"
        f" | predicted dJ median {np.median(decrease):.3g}, max {decrease.max():.3g}"
        f" | {sampler_inputs.gn_seconds:.2f} s of {iteration_seconds:.2f} s this iteration"
    )

    not_converged = np.flatnonzero(~converged)

    if not_converged.size:
        worst = not_converged[np.argsort(-decrease[not_converged])][:nworst]
        worst_list = ", ".join(f"{period_labels[t]} (dJ {decrease[t]:.3g}, {steps[t]} iterations)" for t in worst)
        message += f"\n            not converged, worst {worst.size}: {worst_list}"

    return message


def augmented_ffbs_mxkf_gibbs_multi_slice(config: InversionInput, rng=None, print_chain_progress=True, chain_index=0, nchain=1):
    """
    Run the augmented FFBS/MXKF Gibbs sampler.

    chain_index, nchain : int, optional
        Which chain this is, out of how many. Sets where each sampled
        hyperparameter starts in its prior -- see initial_quantile().

    rng : numpy.random.Generator, optional
        Source of randomness for every random draw this sampler makes (the
        backward sampler and every hyperparameter slice sampler). Defaults
        to None, which reproduces the exact behaviour this function has
        always had: each hyperparameter draw falls back to plain
        `numpy.random` (i.e. whatever the global random state happens to
        be), and the backward sampler seeds its own, fresh, unseeded
        generator on every call. Passing an explicit, seeded Generator
        (e.g. `numpy.random.default_rng(seed)`) makes an entire run of this
        function -- every iteration, every random draw -- fully
        reproducible; see multichain.py, which does exactly this for each
        chain it runs.

    print_chain_progress : bool, optional
        When True (the default), this chain prints a one-off line at
        start-up giving its numba thread count, then the usual
        per-50-iteration progress lines (current hyperparameter values,
        backward-sampled state summary, Gauss-Newton summary), and the
        total Gauss-Newton time at the end.
        Set to False to run silently -- multichain.py does this for every
        chain except the one it keeps, so running several chains at once
        doesn't interleave nchain copies of the same progress output.

    Supported config.sigma_qx values
    --------------------------------
    "global"
        Sample one sigma2_qx shared by every basis function.

    "inner outer"
        Sample one sigma2_qx for all outer basis functions and one
        sigma2_qx for all inner basis functions.

    "inner outer country"
        Sample one sigma2_qx for all outer basis functions and group-wise
        sigma2_qx values for the inner basis functions.

    float or int
        Use config.sigma_qx as a fixed sigma2_qx value for every basis
        function. No sigma2_qx sampling is performed.

    Returns
    -------
    xtrace : ndarray
        Posterior samples for basis-function states. Shape:
        (retained_iterations, nperiod, nbasis). With config.mean_correction
        these are the post-hoc mean-corrected samples (as are bctrace and
        rtrace); the uncorrected ones are returned at the end of the tuple.

    bctrace : ndarray or None
        Posterior samples for boundary-condition states. Shape:
        (retained_iterations, nperiod, nbc). Returns None when nbc is 0.

    rtrace : ndarray
        Posterior samples for reference states. Shape:
        (retained_iterations, nperiod, 2).

    var_exc_trace : ndarray
        Trace of sigma2_exc, the excess model-data mismatch variance beyond
        sigma_obs**2. Shape:
        (retained_iterations,).

    var_qx_trace : ndarray
        Trace of the sampled or fixed sigma2_qx parameters.

        Shapes by mode:

        fixed or global
            (retained_iterations, 1)

        inner outer
            (retained_iterations, 2), containing outer and inner values.

        inner outer country
            (retained_iterations, 1 + ningroup), containing the outer
            value followed by one value for each inner country group.

    kappaouttrace : ndarray
        Trace of outer kappa. Shape:
        (retained_iterations,).

    kappaintrace : ndarray
        Trace of inner kappa. Shape:
        (retained_iterations,).

    tau_trace : ndarray
        Trace of the AR(1)/OU same-site residual-correlation length (hours).
        Shape: (retained_iterations, 1). Fixed at config.tau_resid (0.0 by
        default, disabling the feature) when config.tau_resid is numeric.

    tau_trace_labels : list[str]
        Labels for the columns of tau_trace.

    gn_steps_trace : ndarray
        Gauss-Newton iterations used in each period's analysis update.
        Shape: (retained_iterations, nperiod).

    gn_decrease_trace : ndarray
        Predicted decrease in the analysis cost from one more Gauss-Newton
        step at each period's returned analysis mean. Shape:
        (retained_iterations, nperiod).

    xtrace_uncorrected, bctrace_uncorrected, rtrace_uncorrected : ndarray or None
        With config.mean_correction, the uncorrected samples (the paths that
        drove the hyperparameter updates), shaped like xtrace, bctrace and
        rtrace, for comparison with the corrected ones. None when
        config.mean_correction is False (bctrace_uncorrected also when nbc
        is 0).
    """

    # CPU-time bookkeeping for the BRISTAU/RHIME cost comparison. Every chain
    # (not only the one printing progress) writes grep-friendly lines:
    #   TIMING bristau.chain chain=<k> nchain=<n> iter=<completed> cpu_s=<..> wall_s=<..>
    # cpu_s is time.process_time(): cumulative CPU of this whole process, all
    # threads (numba, BLAS) included. With nchain > 1 each chain is its own
    # spawned process, so this counts only that chain. iter=start is logged on
    # entry, iter=0 after setup, then every TIMING_EVERY completed iterations
    # and at the end, so the CPU cost of any burn-in length can be read off.
    chain_wall_start = time.perf_counter()

    def log_chain_timing(completed):
        print(
            f"TIMING bristau.chain chain={chain_index} nchain={nchain} iter={completed} "
            f"cpu_s={time.process_time():.3f} wall_s={time.perf_counter() - chain_wall_start:.3f}",
            flush=True,
        )

    log_chain_timing("start")

    # ------------------------------------------------------------------
    # Configuration and validation
    # ------------------------------------------------------------------

    if config.burn is None:
        if config.iterations > 1000:
            burn = 500
        else:
            burn = int(0.2 * config.iterations)
    else:
        burn = int(config.burn)

        if burn < 0 or burn >= config.iterations:
            raise ValueError(f"burn must be between 0 and iterations - 1 ({config.iterations - 1}); received {config.burn}.")

    nxout = config.nxout
    nxin = config.nbasis - nxout

    sigma_exc_scheme, fixed_sigma2_exc = sigma_exc_scheme_select(config)
    sigma_qx_scheme, fixed_sigma2_qx, ningroup, inner_group_id = sigma_qx_scheme_select(config, nxin)
    kappa_x_scheme, fixed_kappa_x = kappa_x_scheme_select(config)
    tau_scheme, fixed_tau = tau_scheme_select(config)
    analysis_form = analysis_form_select(config)

    sigma_obs = np.concatenate([config.sigma_obs_dic[t] for t in range(config.nperiod)])

    # ------------------------------------------------------------------
    # AR(1)/OU same-site residual-correlation setup
    #
    # This depends only on the fixed Y/Hz/Ytime/siteindicator data, not on
    # any Gibbs-sampled hyperparameter, so it is computed once here rather
    # than once per iteration. With tau_scheme == "fixed" and
    # config.tau_resid == 0.0 (the default), whiten_observations() below is
    # a no-op and reproduces the previous behaviour exactly.
    # ------------------------------------------------------------------

    (obs_prev_Y_dic, obs_prev_H_dic, obs_prev_sigma_obs_dic, obs_gap_dic, obs_has_prev_dic,
     obs_gap_flat, obs_prev_index_flat) = prepare_tau_resid_indexing(
        config.Y_dic, config.Hz_dic, config.Ytime_dic, config.siteindicator_dic, config.sigma_obs_dic, config.nperiod,
    )

    # whiten_observations() runs on numba threads, which numba sizes on its
    # own rather than from OMP_NUM_THREADS. Cap them here, in this chain's
    # own process, so nchain chains don't oversubscribe the job's CPUs.
    numba_threads = match_numba_threads_to_blas()

    if print_chain_progress:
        print(f"numba threads for whiten_observations: {numba_threads}", flush=True)

    if tau_scheme != "fixed":
        tau_aprior, tau_bprior = prior_parser(config.tau_resid_prior)
        tau_max = config.tau_resid_max
    else:
        tau_aprior = None
        tau_bprior = None
        tau_max = None

    # ------------------------------------------------------------------
    # Priors
    # ------------------------------------------------------------------

    xprior_mu, xprior_sigma = prior_parser(config.xprior)
    rprior_mu, rprior_sigma = prior_parser(config.rprior)

    if sigma_exc_scheme != "fixed additive":
        sigma2_exc_aprior, sigma2_exc_bprior = prior_parser(config.sigma2_exc_prior)
        sigma2_exc_max=config.sigma_exc_max**2
    else:
        sigma2_exc_aprior = None
        sigma2_exc_bprior = None
        sigma2_exc_max = None

    if sigma_qx_scheme != "fixed":
        sigma2_qx_aprior, sigma2_qx_bprior = prior_parser(config.sigma2_qx_prior)
        # sigma_qx_max=None means no upper truncation of the inverse-gamma conditional.
        sigma2_qx_max = np.inf if config.sigma_qx_max is None else config.sigma_qx_max**2
    else:
        sigma2_qx_aprior = None
        sigma2_qx_bprior = None
        sigma2_qx_max = None


    if kappa_x_scheme != "fixed":
        kappa_x_aprior, kappa_x_bprior = prior_parser(config.kappa_x_prior)
        kappa_x_max = kappa_x_upper_bound(config.kappa_x_minfold, config.nperiod)

    else:
        kappa_x_aprior = None
        kappa_x_bprior = None
        kappa_x_max = None

    # Joint (kappa_x, sigma2_qx) update: only meaningful when both are sampled.
    joint_kappa_sigma_qx = (config.joint_kappa_sigma_qx and kappa_x_scheme != "fixed" and sigma_qx_scheme != "fixed")

    rprior_sigma2 = rprior_sigma**2
    rprior_sigma2s = np.full(2, rprior_sigma2, dtype=float,)

    xprior_mus = np.full(config.nbasis, xprior_mu, dtype=float,)

    rprior_mus = np.full(config.nr, rprior_mu, dtype=float,)

    # ------------------------------------------------------------------
    # Boundary-condition setup
    # ------------------------------------------------------------------

    if config.nbc:
        bcprior_mu, bcprior_sigma = prior_parser(config.bcprior)

        bcprior_mus = np.full(config.nbc, bcprior_mu, dtype=float,)

        bcprior_sigma2s = np.full(config.nbc, bcprior_sigma**2, dtype=float,)

        xprior_mus = np.concatenate((xprior_mus, bcprior_mus,))

        sigma2_qbcs = np.full(config.nbc, config.sigma_qbc**2, dtype=float,)

        bctrace = np.zeros((config.iterations, config.nperiod, config.nbc,), dtype=float,)

    else:
        bcprior_sigma2s = None
        sigma2_qbcs = None
        bctrace = None

    zprior_mus = np.concatenate((xprior_mus, rprior_mus,))

    # ------------------------------------------------------------------
    # Observations given to the forward filter
    #
    # With h_precision = "float64" (the default) the filter is given Y
    # itself. With "float32" it is given Y - H z_reference instead, where
    # z_reference is the prior median state, worked out once here in
    # float64. The large, nearly constant background in Y then cancels in
    # float64, and the float32 products only have to resolve the much
    # smaller departure from the reference state (see precision.py). The
    # filter adds back the z_reference part exactly.
    #
    # Whitening is linear in Y, so whitening Y - H z_reference (with its
    # predecessors' prev_Y - prev_H z_reference) gives exactly the whitened
    # Y minus the whitened H times z_reference.
    # ------------------------------------------------------------------

    if config.h_precision == "float32":
        z_reference = state_vector_mu_transform(zprior_mus, config.xprior, config.bcprior, config.rprior, config.nbasis, config.nbc, config.nr)
        Y_filter_dic = observations_minus_reference(config.Y_dic, config.Hz_dic, z_reference)
        prev_Y_filter_dic = observations_minus_reference(obs_prev_Y_dic, obs_prev_H_dic, z_reference)
    else:
        z_reference = None
        Y_filter_dic = config.Y_dic
        prev_Y_filter_dic = obs_prev_Y_dic

    if print_chain_progress:
        print(f"Observation operator H stored as {config.h_precision}", flush=True)

    # ------------------------------------------------------------------
    # Output traces
    # ------------------------------------------------------------------

    xtrace = np.zeros((config.iterations, config.nperiod, config.nbasis,), dtype=float,)

    rtrace = np.zeros((config.iterations, config.nperiod, config.nr,), dtype=float,)

    var_exc_trace = np.zeros(config.iterations, dtype=float,)

    sigma2_qx_trace_labels, n_sigma2_qx_parameters = sigma_qx_trace_params(sigma_qx_scheme, ningroup)

    sigma2_qx_trace = np.zeros((config.iterations, n_sigma2_qx_parameters,), dtype=float,)

    kappa_x_trace_labels, n_kappa_x_parameters = kappa_x_trace_params(kappa_x_scheme)

    kappa_x_trace = np.zeros((config.iterations, n_kappa_x_parameters), dtype=float,)

    tau_trace_labels, n_tau_parameters = tau_trace_params(tau_scheme)

    tau_trace = np.zeros((config.iterations, n_tau_parameters), dtype=float,)

    # Gauss-Newton diagnostics from the forward filter, per iteration and period.
    gn_steps_trace = np.zeros((config.iterations, config.nperiod), dtype=np.int16,)

    gn_decrease_trace = np.zeros((config.iterations, config.nperiod), dtype=np.float32,)

    # Uncorrected samples, kept only when the post-hoc mean correction is on
    # (the traces above then hold the corrected samples). They are written to
    # the output alongside the corrected ones to show the size of the
    # correction.
    if config.mean_correction:
        xtrace_uncorrected = np.zeros_like(xtrace)
        rtrace_uncorrected = np.zeros_like(rtrace)
        bctrace_uncorrected = np.zeros_like(bctrace) if config.nbc else None
    else:
        xtrace_uncorrected = rtrace_uncorrected = bctrace_uncorrected = None

    gn_seconds_total = 0.0
    sampling_start = time.perf_counter()

    # Month of each period, for the Gauss-Newton progress messages.
    period_labels = []
    for t in range(config.nperiod):
        times = np.asarray(config.Ytime_dic[t])
        if times.size and np.issubdtype(times.dtype, np.datetime64):
            period_labels.append(str(times[0].astype("datetime64[M]")))
        else:
            period_labels.append(f"period {t}")

    za_mu_prev = None

    # ------------------------------------------------------------------
    # Initial values
    #
    # Each sampled hyperparameter starts at a quantile of its own prior
    # (with the same truncation its sampler uses), chosen per chain by
    # initial_quantile(). Fixed hyperparameters ignore these values.
    # ------------------------------------------------------------------

    initial_kappa_x = fixed_kappa_x
    initial_sigma2_qx = None
    initial_sigma2_exc = None
    initial_tau = None

    if kappa_x_scheme != "fixed":
        p = initial_quantile(chain_index, nchain, parameter_index=0)
        p_max = beta.cdf(kappa_x_max, kappa_x_aprior, kappa_x_bprior)
        initial_kappa_x = beta.ppf(p * p_max, kappa_x_aprior, kappa_x_bprior)

    if sigma_qx_scheme != "fixed":
        p = initial_quantile(chain_index, nchain, parameter_index=1)
        p_max = invgamma.cdf(sigma2_qx_max, sigma2_qx_aprior, scale=sigma2_qx_bprior)
        initial_sigma2_qx = invgamma.ppf(p * p_max, sigma2_qx_aprior, scale=sigma2_qx_bprior)

    if sigma_exc_scheme != "fixed additive":
        p = initial_quantile(chain_index, nchain, parameter_index=2)
        initial_sigma2_exc = sigma2_exc_max * beta.ppf(p, sigma2_exc_aprior, sigma2_exc_bprior)

    if tau_scheme != "fixed":
        p = initial_quantile(chain_index, nchain, parameter_index=3)
        initial_tau = tau_max * beta.ppf(p, tau_aprior, tau_bprior)

    sigma2_exc_current = initialise_sigma2_exc(sigma_exc_scheme, fixed_sigma2_exc, initial_sigma2_exc)

    sigma2_qx_bf_current = initialise_sigma2_qx_vector(sigma_qx_scheme, fixed_sigma2_qx, initial_sigma2_qx, config.nbasis, config.nxout, nxin, ningroup, inner_group_id)

    sigma2_qr = config.sigma_qr**2

    sigma2_qrs = np.full(config.nr, sigma2_qr, dtype=float,)

    kappa_x_vector_current = initialise_kappa_x_vector(kappa_x_scheme, fixed_kappa_x, initial_kappa_x, n_kappa_x_parameters)

    tau_current = initialise_tau(tau_scheme, fixed_tau, initial_tau)

    # ------------------------------------------------------------------
    # Gibbs iterations
    # ------------------------------------------------------------------

    log_chain_timing(0)

    for i in range(config.iterations):
        iteration_start = time.perf_counter()

        if print_chain_progress and i % 50 == 0:
            print(
                f"Iteration: {i}, sigma2_exc: {sigma2_exc_current}, sigma2_qx min/max: ({sigma2_qx_bf_current.min()}, {sigma2_qx_bf_current.max()}), kappa_x: ({kappa_x_vector_current}), tau_resid: {tau_current}", flush=True,)

        # --------------------------------------------------------------
        # Construct initial-state prior variances
        # --------------------------------------------------------------

        sigma2_qxin_bf = sigma2_qx_bf_current[nxout:]

        xinprior_sigma2s = (sigma2_qxin_bf + sigma2_qr) / (1.0 - kappa_x_vector_current[-1]**2)
        # xinprior_sigma2s = np.minimum(xinprior_sigma2s, xprior_sigma**2,)

        if nxout > 0:
            sigma2_qxout_bf = sigma2_qx_bf_current[:nxout]

            xoutprior_sigma2s = (sigma2_qxout_bf + sigma2_qr) / (1.0 - kappa_x_vector_current[0]**2)
            # xoutprior_sigma2s = np.minimum(xoutprior_sigma2s, xprior_sigma**2,)
            xprior_sigma2s = np.concatenate((xoutprior_sigma2s, xinprior_sigma2s,))
            
        else:
            xprior_sigma2s = xinprior_sigma2s


        # --------------------------------------------------------------
        # Construct forecast covariance
        # --------------------------------------------------------------

        sigma2_qxs = sigma2_qx_bf_current.copy()

        if config.nbc:
            xprior_sigma2s = np.concatenate((xprior_sigma2s, bcprior_sigma2s,))

            sigma2_qxs = np.concatenate((sigma2_qxs, sigma2_qbcs,))

        zprior_sigma2s = np.concatenate((xprior_sigma2s, rprior_sigma2s,))

        # zprior_covariance = np.diag(zprior_sigma2s)

        sigma2_qzs = np.concatenate((sigma2_qxs, sigma2_qrs,))

        # F_aug = augmented_forecast_jacobian(kappa_xout_current, kappa_xin_current, config.nbasis, config.nbc, nxout,)

        # --------------------------------------------------------------
        # Forward filter
        # --------------------------------------------------------------

        # AR(1)/OU residual-correlation whitening. tau_current only changes
        # once per iteration (below), and Y_dic/Hz_dic never change, so this
        # is the only place this needs recomputing. A no-op (identical
        # Y/Hz, err_var == sigma2_exc + sigma_obs**2) whenever tau_current
        # is 0, i.e. whenever this feature isn't in use. Y_filter_dic is Y,
        # or Y - H z_reference with h_precision = "float32" (see above).
        Y_dic_whitened, Hz_dic_whitened, err_var_dic = whiten_observations(
            Y_filter_dic, config.Hz_dic, config.sigma_obs_dic,
            prev_Y_filter_dic, obs_prev_H_dic, obs_prev_sigma_obs_dic, obs_gap_dic, obs_has_prev_dic,
            sigma2_exc_current, tau_current, config.nperiod,
        )

        filter_inputs = amxkf_inputs(
            Y_dic=Y_dic_whitened,
            sigma_obs_dic=config.sigma_obs_dic,
            Ytime_dic=config.Ytime_dic,
            Hz_dic=Hz_dic_whitened,
            siteindicator_dic=config.siteindicator_dic,
            nbasis=config.nbasis,
            zprior_mus=zprior_mus,
            zprior_sigma2s=zprior_sigma2s,
            forecast_noise=sigma2_qzs,
            nperiod=config.nperiod,
            sigma2_exc=sigma2_exc_current,
            kappa_x_vector=kappa_x_vector_current,
            xprior=config.xprior,
            bcprior=config.bcprior,
            rprior=config.rprior,
            nbc=config.nbc,
            nr=config.nr,
            nxout=nxout,
            kappa_r=config.kappa_r,
            za_mu_warmstart=za_mu_prev,
            err_var_dic=err_var_dic,
            Y_dic_raw=Y_filter_dic,
            Hz_dic_raw=config.Hz_dic,
            z_reference=z_reference,
            analysis_form=analysis_form,
            warm_start=config.warm_start,
            gn_stopping_rule=config.gn_stopping_rule,
            gn_tol=config.gn_tol,
            gn_max_inner_iters=config.gn_max_inner_iters,
            mean_correction=config.mean_correction,
        )

        sampler_inputs = iterative_augmented_mxkf(filter_inputs)

        za_mu_prev = sampler_inputs.za_mu

        gn_steps_trace[i] = sampler_inputs.gn_steps
        gn_decrease_trace[i] = sampler_inputs.gn_decrease
        gn_seconds_total += sampler_inputs.gn_seconds

        # --------------------------------------------------------------
        # Backward sampling
        # --------------------------------------------------------------

        # zmusample, zsample and state_residuals are the uncorrected path and
        # drive all the hyperparameter updates below. zsample_out is the path
        # that is stored in the traces and reported: the post-hoc mean-corrected
        # path if config.mean_correction is True, otherwise zsample itself (see
        # augmented_backward_sampler).
        (zmusample, zsample, state_residuals, zsample_out) = (augmented_backward_sampler(sampler_inputs, rng=rng))

        if print_chain_progress and i % 50 == 0:
            print(f"        z sample: median: {np.median(zsample_out)}, mean: {np.mean(zsample_out)}, std: {np.std(zsample_out)}", flush=True,)

        xtrace[i] = zsample_out[:, :config.nbasis,]

        if config.nbc:
            bctrace[i] = zsample_out[:, config.nbasis:-config.nr,]

        rtrace[i] = zsample_out[:, -config.nr:,]

        if config.mean_correction:
            xtrace_uncorrected[i] = zsample[:, :config.nbasis,]

            if config.nbc:
                bctrace_uncorrected[i] = zsample[:, config.nbasis:-config.nr,]

            rtrace_uncorrected[i] = zsample[:, -config.nr:,]

        # --------------------------------------------------------------
        # Update sigma2_exc
        # --------------------------------------------------------------
 
        sigma2_exc_current = update_sigma2_exc(state_residuals, sigma_obs, sigma2_exc_aprior, sigma2_exc_bprior, sigma2_exc_max, sigma_exc_scheme, sigma2_exc_current, fixed_sigma2_exc, tau_current, obs_prev_index_flat, obs_gap_flat, rng=rng)

        var_exc_trace[i] = sigma2_exc_current

        # --------------------------------------------------------------
        # Update tau (AR(1)/OU same-site residual-correlation length)
        # --------------------------------------------------------------
        
        tau_current = update_tau_resid(state_residuals, sigma_obs, tau_aprior, tau_bprior, tau_max, tau_scheme, tau_current, fixed_tau, sigma2_exc_current, obs_prev_index_flat, obs_gap_flat, rng=rng)

        tau_trace[i] = tau_current

        # --------------------------------------------------------------
        # Optional state split
        # --------------------------------------------------------------

        if nxout > 0:
            zmusample_out = np.column_stack((zmusample[:, :nxout], zmusample[:,-2],))
            zmusample_in = np.column_stack((zmusample[:, nxout:config.nbasis,], zmusample[:,-1],))
        else:
            zmusample_out = None
            zmusample_in = None


        # --------------------------------------------------------------
        # Update kappa (joint with sigma2_qx)
        # --------------------------------------------------------------
        # kappa_x is drawn from its marginal with sigma2_qx integrated out;
        # the sigma2_qx draw below then conditions on this new kappa_x, so
        # together they are a joint draw from p(kappa_x, sigma2_qx | x, r).

        if joint_kappa_sigma_qx:
            kappa_x_vector_current = update_kappa_x_marginal(zmusample,
                                                             zmusample_out,
                                                             zmusample_in,
                                                             config.nbasis,
                                                             nxout,
                                                             nxin,
                                                             kappa_x_aprior,
                                                             kappa_x_bprior,
                                                             kappa_x_max,
                                                             kappa_x_scheme,
                                                             kappa_x_vector_current,
                                                             sigma2_qx_aprior,
                                                             sigma2_qx_bprior,
                                                             sigma2_qx_max,
                                                             sigma_qx_scheme,
                                                             inner_group_id,
                                                             ningroup,
                                                             rng=rng,)

        # --------------------------------------------------------------
        # Update sigma2_qx
        # --------------------------------------------------------------

        (sigma2_qx_trace[i], sigma2_qx_bf_current) = (
            update_sigma2_qx(zmusample, 
                             zmusample_out, 
                             zmusample_in, 
                             sigma2_qx_aprior, 
                             sigma2_qx_bprior, 
                             config.nbasis, 
                             nxout, 
                             nxin, 
                             sigma2_qx_max, 
                             sigma_qx_scheme, 
                             sigma2_qx_bf_current, 
                             fixed_sigma2_qx, 
                             inner_group_id, 
                             ningroup,
                             kappa_x_vector_current,
                             n_kappa_x_parameters,
                             rng=rng,)
                             )

        # --------------------------------------------------------------
        # Update kappa (conditional on sigma2_qx)
        # --------------------------------------------------------------

        if not joint_kappa_sigma_qx:
            kappa_x_vector_current = update_kappa_x(zmusample, 
                                                    zmusample_out, 
                                                    zmusample_in, 
                                                    sigma2_qx_bf_current, 
                                                    kappa_x_aprior, 
                                                    kappa_x_bprior, 
                                                    nxout,
                                                    nxin, 
                                                    kappa_x_max, 
                                                    kappa_x_scheme,
                                                    kappa_x_vector_current,
                                                    fixed_kappa_x,
                                                    rng=rng,)

        kappa_x_trace[i] = kappa_x_vector_current

        if print_chain_progress and i % 50 == 0:
            print(gn_progress_message(sampler_inputs, period_labels, time.perf_counter() - iteration_start), flush=True,)

        if (i + 1) % TIMING_EVERY == 0 or i + 1 == config.iterations:
            log_chain_timing(i + 1)

    if print_chain_progress:
        sampling_seconds = time.perf_counter() - sampling_start
        print(f"Gauss-Newton analysis took {gn_seconds_total:.1f} s of {sampling_seconds:.1f} s sampling ({100 * gn_seconds_total / sampling_seconds:.1f}%).", flush=True,)

    # ------------------------------------------------------------------
    # Remove burn-in and return
    # ------------------------------------------------------------------

    if config.nbc:
        retained_bctrace = bctrace[burn:]
    else:
        retained_bctrace = None

    return (
        xtrace[burn:],
        retained_bctrace,
        rtrace[burn:],
        var_exc_trace[burn:],
        sigma2_qx_trace[burn:],
        kappa_x_trace[burn:],
        sigma2_qx_trace_labels,
        kappa_x_trace_labels,
        tau_trace[burn:],
        tau_trace_labels,
        gn_steps_trace[burn:],
        gn_decrease_trace[burn:],
        # Uncorrected samples (None unless config.mean_correction). Appended at
        # the end so the positions of the elements above are unchanged.
        None if xtrace_uncorrected is None else xtrace_uncorrected[burn:],
        None if bctrace_uncorrected is None else bctrace_uncorrected[burn:],
        None if rtrace_uncorrected is None else rtrace_uncorrected[burn:],
    )


@dataclass
class PostProcessInput:
    xtrace: np.ndarray
    rtrace: np.ndarray
    var_exc_trace: np.ndarray
    sigma2_qx_trace: np.ndarray
    sigma2_qx_trace_labels: list[str]
    kappa_x_trace: np.ndarray
    kappa_x_trace_labels: list[str]
    xprior: dict
    rprior: dict
    Hx_dic: dict
    Y_dic: dict
    sigma_obs_dic: dict
    Ytime_dic: dict
    siteindicator_dic: dict
    domain: str
    species: str
    sites: list[str]
    start_date: str
    end_date: str
    outputname: str
    outputpath: str
    emissions_name: list[str]
    fp_data: dict
    country_file: str
    nbasis: int
    nperiod: int
    nxout: int
    nr: int
    inner_group_id: np.ndarray
    country_unit_prefix: str | None
    nbc: int | None = None
    bctrace: np.ndarray | None = None
    bcprior: dict | None = None
    Hbc_dic: dict | None = None
    ningroup: int | None = None
    tau_trace: np.ndarray | None = None
    tau_trace_labels: list[str] | None = None
    gn_steps_trace: np.ndarray | None = None
    gn_decrease_trace: np.ndarray | None = None
    # Uncorrected samples, set only when the post-hoc mean correction was on
    # (xtrace, bctrace and rtrace then hold the corrected samples). When set,
    # they and the country totals computed from them are written to the
    # output with an "_uncorrected" suffix.
    xtrace_uncorrected: np.ndarray | None = None
    bctrace_uncorrected: np.ndarray | None = None
    rtrace_uncorrected: np.ndarray | None = None
    # Set only when the Gibbs sampler was run as several independent
    # chains (see multichain.run_chains); None for an ordinary,
    # single-chain run. When present, its contents are written into the
    # output file's attributes below so the convergence evidence travels
    # with the result rather than only appearing in a log.
    convergence_report: dict | None = None
    # Every chain's emissions trace, (nchain, steps, nperiod, nbasis), set
    # only when save_chain_traces is on (see multichain.run_chains,
    # keep_chain_x). When set, per-chain country-total traces are written to
    # the output as "countrytrace_chains" so R-hat/ESS of country totals can
    # be computed across chains.
    chain_xtrace: np.ndarray | None = None
    # Every chain's hyperparameter and mean_x traces (save_chain_traces
    # only), a dict of (nchain, steps, ...) arrays as returned in
    # multichain.run_chains' convergence_report["chain_summaries"]. Written
    # as chain_* variables, for choosing burn-in and computing R-hat/ESS
    # after the run.
    chain_summaries: dict | None = None
    # kappa_x setting and its kappa_x_minfold, recorded in the output
    # attributes with the kappa_x upper bound they give.
    kappa_x: str | float | None = None
    kappa_x_minfold: int | str | None = None


def select_period_flux(flux_da: xr.DataArray, period_starts) -> np.ndarray:
    """
    Prior flux for each inversion period, returned with shape (lat, lon, nperiod).

    If the flux has a time coordinate that starts on or before the first period,
    each period uses the latest flux time step at or before the period start
    (so monthly, annual and multi-year flux files are all matched by date).
    A single time step is used for every period. A 12 step flux that does not
    cover the first period is treated as a calendar-month climatology.
    """
    if "time" not in flux_da.dims:
        flux_da = flux_da.expand_dims(time=1)
    flux_da = flux_da.transpose("lat", "lon", "time")
    ntime = flux_da.sizes["time"]
    period_starts = to_datetime(period_starts)

    if ntime == 1:
        print("\nOnly one flux time step found, using it for every period.")
        return np.repeat(flux_da.values, len(period_starts), axis=-1)

    flux_times = to_datetime(flux_da.time.values)

    if flux_times.min() <= period_starts[0]:
        selected = flux_da.sel(time=period_starts, method="ffill")
        stale = (period_starts - to_datetime(selected.time.values)).days > 366
        if stale.any():
            print(f"\nWarning: {stale.sum()} periods use a flux time step more than a year "
                  f"older than the period start (latest flux time {flux_times.max():%Y-%m-%d}).")
        return selected.values

    if ntime == 12:
        print("\nFlux does not cover the inversion start, treating its 12 time steps as a calendar-month climatology.")
        return flux_da.values[:, :, period_starts.month - 1]

    raise ValueError(
        f"Flux time steps ({flux_times.min():%Y-%m-%d} to {flux_times.max():%Y-%m-%d}) do not cover "
        f"the inversion start {period_starts[0]:%Y-%m-%d}."
    )


def country_weights(apriori_flux, bfarray, cntrygrid, ncountry, area, molarmass, unit_factor):
    """
    Prior emissions of each (country, basis function) pair per period, in
    country units per year, so that a country total is weights @ x.

    Args:
      apriori_flux: (lat, lon, nperiod) prior flux in mol/m2/s.
      bfarray: (lat, lon) zero-based basis function index of each grid cell.
      cntrygrid: (lat, lon) country index of each grid cell.
      ncountry: number of countries in the country file.
      area: (lat, lon) grid cell areas in m2.
      molarmass: molar mass of the species in g/mol.
      unit_factor: divisor converting g/yr to the output country units.

    Returns:
      weights (nperiod, ncountry, nbf), with nbf = max(bfarray) + 1.
    """
    nperiod = apriori_flux.shape[2]
    nbf = int(np.max(bfarray)) + 1

    # Each grid cell contributes to one (country, basis function) pair, so the
    # weights for all pairs can be summed in a single bincount per period
    valid = (cntrygrid >= 0) & (cntrygrid < ncountry) & (bfarray >= 0)
    pair_index = (cntrygrid[valid].astype(int) * nbf + bfarray[valid].astype(int))
    to_country_units = area[valid] * 3600 * 24 * 365 * molarmass / unit_factor

    weights = np.zeros((nperiod, ncountry, nbf))
    for period in np.arange(nperiod):
        weights[period] = np.bincount(
            pair_index,
            weights=apriori_flux[:, :, period][valid] * to_country_units,
            minlength=ncountry * nbf,
        ).reshape(ncountry, nbf)
    return weights


def country_total_traces(xtrace, weights):
    """
    Country-total trace for every sample, period and country.

    Args:
      xtrace: (steps, nperiod, nbasis) scaling factor trace.
      weights: (nperiod, ncountry, nbf) from country_weights.

    Returns:
      (steps, nperiod, ncountry) array, in the units of weights.
    """
    steps, nperiod, _ = xtrace.shape
    nbf = weights.shape[2]
    totals = np.zeros((steps, nperiod, weights.shape[1]))
    for period in np.arange(nperiod):
        totals[:, period, :] = xtrace[:, period, :nbf] @ weights[period].T
    return totals


def country_totals(xtrace, apriori_flux, bfarray, cntrygrid, ncountry, area, molarmass, unit_factor):
    """
    Posterior median, 68% and 95% HDI, and prior (x = 1) emission totals for each
    country and period.

    Args:
      xtrace: (steps, nperiod, nbasis) scaling factor trace.
      apriori_flux, bfarray, cntrygrid, ncountry, area, molarmass, unit_factor:
        see country_weights.

    Returns:
      cntrymedian (ncountry, nperiod), cntry68 (ncountry, 2, nperiod),
      cntry95 (ncountry, 2, nperiod), cntryprior (ncountry, nperiod).
    """
    nperiod = xtrace.shape[1]

    cntrymedian = np.zeros((ncountry, nperiod))
    cntry68 = np.zeros((ncountry, 2, nperiod))
    cntry95 = np.zeros((ncountry, 2, nperiod))

    weights = country_weights(apriori_flux, bfarray, cntrygrid, ncountry, area, molarmass, unit_factor)
    cntryprior = weights.sum(axis=2).T
    cntrytottraces_all = country_total_traces(xtrace, weights)

    for period in np.arange(nperiod):
        cntrytottraces = cntrytottraces_all[:, period, :]
        for ci in range(ncountry):
            cntrytottrace = cntrytottraces[:, ci]
            cntrymedian[ci, period] = np.median(cntrytottrace, axis=0)
            cntry68[ci, :, period] = az.hdi(cntrytottrace, 0.68)
            cntry95[ci, :, period] = az.hdi(cntrytottrace, 0.95)

    return cntrymedian, cntry68, cntry95, cntryprior


def bristau_postprocessouts(config: PostProcessInput) -> xr.Dataset:
    r"""Takes the output from inferpymc function, along with some other input
    information, calculates statistics on them and places it all in a dataset.
    Also calculates statistics on posterior emissions for the countries in
    the inversion domain and saves all in netcdf.

    Note that the uncertainties are defined by the highest posterior
    density (HPD) region and NOT percentiles (as the tdMCMC code).
    The HPD region is defined, for probability content (1-a), as:
        1) P(x \in R | y) = (1-a)
        2) for x1 \in R and x2 \notin R, P(x1|y)>=P(x2|y)

    Args:
      xouts:
        MCMC chain for emissions scaling factors for each basis function.
      Hx:
        Transpose of the sensitivity matrix to map emissions to measurement.
        This is the same as what is given from fp_data[site].H.values, where
        fp_data is the output from e.g. footprint_data_merge, but where it
        has been stacked for all sites.
      Y:
        Measurement vector containing all measurements
      error:
        Measurement error vector, containg a value for each element of Y.
      Ytime:
        Time stamp of measurements as used by the inversion.
      siteindicator:
        Numerical indicator of which site the measurements belong to,
        same length at Y.
      domain:
        Inversion spatial domain.
      species:
        Species of interest
      sites:
        List of sites in inversion
      start_date:
        Start time of inversion "YYYY-mm-dd"
      end_date:
        End time of inversion "YYYY-mm-dd"
      outputname:
        Unique identifier for output/run name.
      outputpath:
        Path to where output should be saved.
      country_unit_prefix:
        A prefix for scaling the country emissions. Current options are:
        'T' will scale to Tg, 'G' to Gg, 'M' to Mg, 'P' to Pg.
        To add additional options add to acrg_convert.prefix
        Default is none and no scaling will be applied (output in g).
      emissions_name:
        List with "source" values as used when adding emissions data to the OpenGHG object store.
      bcouts:
        MCMC chain for boundary condition scaling factors.
      Hbc:
        Same as Hx but for boundary conditions
      obs_repeatability:
        Instrument error
      obs_variability:
        Error from resampling observations
      fp_data:
        Output from footprints_data_merge + sensitivies
      country_file:
        Path of country definition file
      use_bc:
        When True, use and infer boundary conditions
      x_freq:
        The period over which the emissions scalings are estimated. Set to "monthly"
        to estimate per calendar month; set to a number of days,
        as e.g. "30D" for 30 days; or set to None to estimate to have one
        scaling for the whole inversion period
      x_correlation:
        The exponential time constant representing the time at which the covariance 
        between period paramters is equal to 1/e. Units reflect the period chosen in x_freq.
      xtrace_uncorrected, bctrace_uncorrected, rtrace_uncorrected:
        Uncorrected samples, present only when the post-hoc mean correction was
        on (all other outputs then come from the corrected samples). Written
        out with the country totals computed from them, as *_uncorrected
        variables, and the file attribute "mean_correction" records whether
        the correction was on.
    Returns:
        xarray dataset containing results from inversion

    """
    print("Post-processing analytical output")

    # Get parameters for output file
    Hx = np.vstack(list(config.Hx_dic.values()))
    Y = np.concatenate(list(config.Y_dic.values()))
    sigma_obs = np.concatenate(list(config.sigma_obs_dic.values()))
    Ytime = np.concatenate(list(config.Ytime_dic.values()))
    siteindicator = np.concatenate(list(config.siteindicator_dic.values()))
    Ymod_dic = {}

    ny = len(Y)
    nui = np.arange(2)
    nmeasure = np.arange(ny)
        
    if config.nbc:
        Hbc = np.vstack(list(config.Hbc_dic.values()))
        # Summed in float64 whatever precision H is stored at.
        YaprioriBC = np.sum(Hbc, axis=1, dtype=np.float64)
        Yapriori = np.sum(Hx, axis=1, dtype=np.float64) + YaprioriBC
        Ymodbc_dic = {}
        bcouts_median = np.median(config.bctrace, axis=0)
        bcouts_68 = np.zeros((config.nperiod, len(nui), config.nbc))
        bcouts_95 = np.zeros((config.nperiod, len(nui), config.nbc))
    else:
        Yapriori = np.sum(Hx, axis=1, dtype=np.float64)

    sitenum = np.arange(len(config.sites))

    lon = config.fp_data[config.sites[0]].lon.values
    lat = config.fp_data[config.sites[0]].lat.values
    site_lat = np.zeros(len(config.sites))
    site_lon = np.zeros(len(config.sites))
    for si, site in enumerate(config.sites):
        site_lat[si] = config.fp_data[site].release_lat.values[0]
        site_lon[si] = config.fp_data[site].release_lon.values[0]
    bfds = config.fp_data[".basis"]

    # Calculate mean  and mode posterior scale map and flux field
    scalemap = []

    xouts_median = np.median(config.xtrace, axis=0)
    xouts_68 = np.zeros((config.nperiod, len(nui), config.nbasis))
    xouts_95 = np.zeros((config.nperiod, len(nui), config.nbasis))

    for period in np.arange(config.nperiod):

        Ymod_dic[period] = config.Hx_dic[period] @ xouts_median[period]

        if config.nbc:

            Ymodbc_dic[period] = config.Hbc_dic[period] @ bcouts_median[period]

            Ymod_dic[period] += Ymodbc_dic[period]

            for bc in np.arange(config.nbc):

                bcouts_68[period, :, bc] = az.hdi(config.bctrace[:, period, bc], 0.68)
                bcouts_95[period, :, bc] = az.hdi(config.bctrace[:, period, bc], 0.95)
        
            
        scalemap_single = np.zeros_like(bfds.values, dtype=float)

        for basis in np.arange(config.nbasis):

            xouts_68[period, :, basis] = az.hdi(config.xtrace[:, period, basis], 0.68)
            xouts_95[period, :, basis] = az.hdi(config.xtrace[:, period, basis], 0.95)
            scalemap_single[bfds.values == (basis + 1)] = xouts_median[period, basis]

        scalemap.append(scalemap_single)
    
    scalemap = np.stack(scalemap, axis=-1)

    emds = config.fp_data[".flux"][config.emissions_name[0]]

    allmonth = date_range(config.start_date, config.end_date, freq="MS")[:-1]

    apriori_flux = select_period_flux(emds.data.flux, allmonth)

    flux = np.zeros_like(scalemap)
    for period in np.arange(config.nperiod):
        flux[:, :, period] = scalemap[:,:,period] * apriori_flux[:,:,period]

    # Basis functions to save
    bfarray = bfds.values - 1

    # Calculate country totals
    area = utils.areagrid(lat, lon)

    c_object = utils.get_country(config.domain, country_file=config.country_file)
    cntryds = xr.Dataset(
        {"country": (["lat", "lon"], c_object.country), "name": (["ncountries"], c_object.name)},
        coords={"lat": (c_object.lat), "lon": (c_object.lon)},
    )
    cntrynames = cntryds.name.values
    cntrygrid = cntryds.country.values

    molarmass = convert.molar_mass(config.species)
    unit_factor = convert.prefix(config.country_unit_prefix)

    if config.country_unit_prefix is None:
        config.country_unit_prefix = ""
    country_units = config.country_unit_prefix + "g"

    obs_units = str(config.fp_data[".units"])

    steps= len(config.var_exc_trace)

    cntrymedian, cntry68, cntry95, cntryprior = country_totals(
        config.xtrace, apriori_flux, bfarray, cntrygrid, len(cntrynames), area, molarmass, unit_factor
    )

    # Country totals from the uncorrected samples, for comparison with the
    # (corrected) totals above when the post-hoc mean correction was on.
    if config.xtrace_uncorrected is not None:
        cntrymedian_unc, cntry68_unc, cntry95_unc, _ = country_totals(
            config.xtrace_uncorrected, apriori_flux, bfarray, cntrygrid, len(cntrynames), area, molarmass, unit_factor
        )

    # Per-chain country-total traces (save_chain_traces only), from the same
    # weights as the totals above. These follow config.xtrace, i.e. they are
    # the mean-corrected samples when the correction is on.
    if config.chain_xtrace is not None:
        weights = country_weights(apriori_flux, bfarray, cntrygrid, len(cntrynames), area, molarmass, unit_factor)
        countrytrace_chains = np.stack(
            [country_total_traces(chain_x, weights) for chain_x in config.chain_xtrace]
        ).astype(np.float32)  # (chain, stepnum, period, countrynames)

    Ymod = np.concatenate(list(Ymod_dic.values()))

    all_group_id = build_group_id_coordinate(config.nxout, config.nbasis, config.inner_group_id)


    # Make output netcdf file
    data_vars = {
        "Yobs": (["nmeasure"], Y),
        "sigma_obs": (["nmeasure"], sigma_obs),
        "Ytime": (["nmeasure"], Ytime),
        "Yapriori": (["nmeasure"], Yapriori),
        "Ymod": (["nmeasure"], Ymod),
        "xtrace": (["stepnum", "period", "bf"], config.xtrace),
        "xouts_median": (["period", "bf"], xouts_median),
        "xouts_68": (["period", "nUI", "bf"], xouts_68),
        "xouts_95": (["period", "nUI", "bf"], xouts_95),
        "rtrace": (["stepnum", "period", "r"], config.rtrace),
        "var_exc_trace": (["stepnum"], config.var_exc_trace),
        "sigma2_qx_trace": (["stepnum", "gqx"], config.sigma2_qx_trace),
        "kappa_x_trace": (["stepnum", "gk"], config.kappa_x_trace),
        "siteindicator": (["nmeasure"], siteindicator),
        "sitenames": (["nsite"], config.sites),
        "sitelons": (["nsite"], site_lon),
        "sitelats": (["nsite"], site_lat),
        "fluxapriori": (["lat", "lon", "period"], apriori_flux),
        "basisfunctions": (["lat", "lon"], bfarray),
        "countrydefinition": (["lat", "lon"], cntrygrid),
        "xsensitivity": (["nmeasure", "bf"], Hx),
        "flux": (["lat", "lon", "period"], flux),
        "scaling": (["lat", "lon", "period"], scalemap),
        "countrymedian": (["countrynames", "period"], cntrymedian),
        "countryapriori": (["countrynames", "period"], cntryprior),
        "country68": (["countrynames", "nUI", "period"], cntry68),
        "country95": (["countrynames", "nUI", "period"], cntry95)
    }

    stepnum = np.arange(steps)
    numbf = np.arange(config.nbasis)
    numr = np.arange(config.nr)

    coords = {
        "stepnum": ("stepnum", stepnum),
        "numbf": ("numbf", numbf),
        "group_id": ("numbf", all_group_id),
        "numr": ("numr", numr),
        "qxgroup": ("gqx", config.sigma2_qx_trace_labels),
        "kgroup": ("gk", config.kappa_x_trace_labels),
        "nmeasure": ("nmeasure", nmeasure),
        "nUI": ("nUI", nui),
        "nsite": ("nsite", sitenum),
        "lat": ("lat", lat),
        "lon": ("lon", lon),
        "countrynames": ("countrynames", cntrynames),
        "periodstart": ("period", date_range(to_datetime(config.start_date), to_datetime(config.end_date), freq="MS")[:-1]),
        }

    if config.tau_trace is not None:
        data_vars["tau_trace"] = (["stepnum", "gtau"], config.tau_trace)
        coords["taugroup"] = ("gtau", config.tau_trace_labels)

    if config.gn_steps_trace is not None:
        data_vars["gn_steps_trace"] = (["stepnum", "period"], config.gn_steps_trace)
        data_vars["gn_decrease_trace"] = (["stepnum", "period"], config.gn_decrease_trace)

    if config.xtrace_uncorrected is not None:
        data_vars.update({
            "xtrace_uncorrected": (["stepnum", "period", "bf"], config.xtrace_uncorrected),
            "rtrace_uncorrected": (["stepnum", "period", "r"], config.rtrace_uncorrected),
            "countrymedian_uncorrected": (["countrynames", "period"], cntrymedian_unc),
            "country68_uncorrected": (["countrynames", "nUI", "period"], cntry68_unc),
            "country95_uncorrected": (["countrynames", "nUI", "period"], cntry95_unc),
        })
        if config.nbc:
            data_vars["bctrace_uncorrected"] = (["stepnum", "period", "bc"], config.bctrace_uncorrected)

    if config.chain_xtrace is not None:
        data_vars["countrytrace_chains"] = (["chain", "stepnum", "period", "countrynames"], countrytrace_chains)

    if config.chain_summaries is not None:
        chain_summaries = config.chain_summaries
        data_vars["chain_var_exc_trace"] = (["chain", "stepnum"], chain_summaries["sigma2_exc"])
        data_vars["chain_sigma2_qx_trace"] = (["chain", "stepnum", "gqx"], chain_summaries["sigma2_qx"])
        data_vars["chain_kappa_x_trace"] = (["chain", "stepnum", "gk"], chain_summaries["kappa_x"])
        data_vars["chain_mean_x"] = (["chain", "stepnum", "period"], chain_summaries["mean_x"])
        if config.tau_trace is not None:
            data_vars["chain_tau_trace"] = (["chain", "stepnum", "gtau"], chain_summaries["tau_resid"])

    if config.nbc:

        Ymodbc = np.concatenate(list(Ymodbc_dic.values()))
        numbc = np.arange(config.nbc)

        coords["numbc"] = (["bc"], numbc)
        data_vars.update({
            "YaprioriBC": (["nmeasure"], YaprioriBC),
            "YmodBC": (["nmeasure"], Ymodbc),
            "bctrace": (["stepnum", "period", "bc"], config.bctrace),
            "bcouts_median": (["period", "bc"], bcouts_median),
            "bcouts_68": (["period", "nUI", "bc"], bcouts_68),
            "bcouts_95": (["period", "nUI", "bc"], bcouts_95),
            "bcsensitivity": (["nmeasure", "bc"], Hbc),
        })

    outds = xr.Dataset(data_vars, coords=coords)

    outds.flux.attrs["units"] = "mol/m2/s"
    outds.fluxapriori.attrs["units"] = "mol/m2/s"
    outds.Yobs.attrs["units"] = obs_units + " " + "mol/mol"
    outds.sigma_obs.attrs["units"] = obs_units + " " + "mol/mol"
    outds.Yapriori.attrs["units"] = obs_units + " " + "mol/mol"
    outds.Ymod.attrs["units"] = obs_units + " " + "mol/mol"
    outds.countrymedian.attrs["units"] = country_units
    outds.countryapriori.attrs["units"] = country_units

    outds.Yobs.attrs["longname"] = "observations"
    outds.sigma_obs.attrs["longname"] = "measurement error"
    outds.Ytime.attrs["longname"] = "time of measurements"
    outds.Yapriori.attrs["longname"] = "a priori simulated measurements"
    outds.Ymod.attrs["longname"] = "Analytical posterior simulated measurements"
    outds.siteindicator.attrs["longname"] = "index of site of measurement corresponding to sitenames"
    outds.sitenames.attrs["longname"] = "site names"
    outds.sitelons.attrs["longname"] = "site longitudes corresponding to site names"
    outds.sitelats.attrs["longname"] = "site latitudes corresponding to site names"
    outds.fluxapriori.attrs["longname"] = "mean a priori flux over period"
    outds.flux.attrs["longname"] = "Mean posterior flux over period"
    outds.scaling.attrs["longname"] = f"Mean scaling factor field over period"
    outds.basisfunctions.attrs["longname"] = "basis function field"
    outds.countrymedian.attrs["longname"] = "median of ocean and country totals"
    outds.countryapriori.attrs["longname"] = "prior mean of ocean and country totals"
    outds.countrydefinition.attrs["longname"] = "grid definition of countries"
    outds.xsensitivity.attrs["longname"] = "emissions sensitivity timeseries"
    outds.rtrace.attrs["longname"] = "state relaxation term trace"
    outds.var_exc_trace.attrs["longname"] = "excess model-data mismatch variance trace"
    outds.sigma2_qx_trace.attrs["longname"] = "trace for the state forecast model error variance of each bf group"
    outds.kappa_x_trace.attrs["longname"] = "trace for the state persistance terms"

    if config.tau_trace is not None:
        outds.tau_trace.attrs["longname"] = "trace for the AR(1)/OU same-site residual-correlation length"
        outds.tau_trace.attrs["units"] = "hours"

    if config.gn_steps_trace is not None:
        outds.gn_steps_trace.attrs["longname"] = "Gauss-Newton iterations used in each period's analysis update"
        outds.gn_decrease_trace.attrs["longname"] = "predicted decrease in the analysis cost J (-2 log posterior) from one more Gauss-Newton step at each period's analysis mean"

    if config.chain_xtrace is not None:
        outds.countrytrace_chains.attrs["units"] = country_units
        outds.countrytrace_chains.attrs["longname"] = (
            "country total emissions trace for every chain (chain 0..nchain-1; the kept chain "
            "is the one whose xtrace is saved), for cross-chain R-hat/ESS of country totals"
        )

    if config.xtrace_uncorrected is not None:
        outds.countrymedian_uncorrected.attrs["units"] = country_units
        outds.country68_uncorrected.attrs["units"] = country_units
        outds.country95_uncorrected.attrs["units"] = country_units
        outds.xtrace_uncorrected.attrs["longname"] = "scaling factor trace before the post-hoc mean correction"
        outds.rtrace_uncorrected.attrs["longname"] = "state relaxation term trace before the post-hoc mean correction"
        outds.countrymedian_uncorrected.attrs["longname"] = "median of ocean and country totals before the post-hoc mean correction"
        outds.country68_uncorrected.attrs["longname"] = "68% HDI of ocean and country totals before the post-hoc mean correction"
        outds.country95_uncorrected.attrs["longname"] = "95% HDI of ocean and country totals before the post-hoc mean correction"
        if config.nbc:
            outds.bctrace_uncorrected.attrs["longname"] = "boundary condition trace before the post-hoc mean correction"

    if config.nbc:
        outds.YmodBC.attrs["units"] = obs_units + " " + "mol/mol"
        outds.YaprioriBC.attrs["units"] = obs_units + " " + "mol/mol"
        outds.bcsensitivity.attrs["units"] = obs_units + " " + "mol/mol"

        outds.YaprioriBC.attrs["longname"] = "a priori simulated boundary conditions"
        outds.YmodBC.attrs["longname"] = "mean of posterior simulated boundary conditions"
        outds.bcsensitivity.attrs["longname"] = "boundary conditions sensitivity timeseries"
        
    outds.attrs["Start date"] = config.start_date
    outds.attrs["End date"] = config.end_date
    # Whether xtrace, rtrace, bctrace and everything derived from them
    # (scaling, flux, Ymod, country totals) are post-hoc mean-corrected.
    outds.attrs["mean_correction"] = str(config.xtrace_uncorrected is not None)
    # kappa_x upper bound actually used (only meaningful when kappa_x is sampled).
    if isinstance(config.kappa_x, str):
        resolved_minfold = resolve_kappa_x_minfold(config.kappa_x_minfold, config.nperiod)
        outds.attrs["kappa_x_minfold"] = str(config.kappa_x_minfold)
        outds.attrs["kappa_x_minfold_resolved"] = "None" if resolved_minfold is None else float(resolved_minfold)
        outds.attrs["kappa_x_max"] = float(kappa_x_upper_bound(config.kappa_x_minfold, config.nperiod))

    # If this run used multiple chains (config.nchain > 1 in the ini file,
    # see multichain.py), record the convergence check's results as plain
    # attributes on the output file. This is deliberately simple (just
    # numbers and strings, no new data variables/dimensions) so the
    # evidence for whether the kept chain can be trusted travels with the
    # result file itself, rather than only ever appearing in a log that is
    # easy to lose track of.
    if config.convergence_report is not None:
        report = config.convergence_report
        outds.attrs["nchain"] = report["nchain"]
        outds.attrs["nchain_rhat_threshold"] = report["rhat_threshold"]
        outds.attrs["nchain_worst_rhat"] = report["worst_rhat"]
        # netCDF attributes can't hold Python booleans directly, so these
        # are written out as the plain words "True"/"False".
        outds.attrs["nchain_converged"] = str(report["converged"])
        outds.attrs["nchain_any_parameter_checked"] = str(report["any_parameter_checked"])
        for parameter_name, values in report["parameters"].items():
            outds.attrs[f"nchain_rhat_{parameter_name}"] = values["rhat"]
            outds.attrs[f"nchain_ess_{parameter_name}"] = values["ess"]
            if "ess_tail" in values:
                outds.attrs[f"nchain_ess_tail_{parameter_name}"] = values["ess_tail"]

    # variables with variable length data types shouldn't be compressed
    # e.g. object ("O") or unicode ("U") type
    do_not_compress = []
    dtype_pat = re.compile(r"[<>=]?[UO]")  # regex for Unicode and Object dtypes
    for dv in outds.data_vars:
        if dtype_pat.match(outds[dv].data.dtype.str):
            do_not_compress.append(dv)

    # setting compression levels for data vars in outds
    comp = dict(zlib=True, complevel=5)
    encoding = {var: comp for var in outds.data_vars if var not in do_not_compress}

    output_filename = define_output_filename(config.outputpath, config.species, config.domain, config.outputname, config.start_date, ext=".nc")
    Path(config.outputpath).mkdir(parents=True, exist_ok=True)
    outds.to_netcdf(output_filename, encoding=encoding, mode="w")

    return outds