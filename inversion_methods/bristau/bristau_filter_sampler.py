import re
import time
from pathlib import Path
import warnings

import numpy as np
from dataclasses import dataclass
from scipy.linalg import cho_solve, solve_triangular

from inversion_methods.manipulation.matrix_identities import kalman_gain_woodbury_from_gram, covariance_from_woodbury_factor, precision_from_cholesky, kalman_gain_information_from_gram, covariance_from_information_factor, _symmetrize_square, _cholesky_with_repair, _sample_gaussian_cholesky
from inversion_methods.manipulation.lognormal_transformations import state_vector_mu_transform, build_Wb


@dataclass
class amxkf_inputs:
    Y_dic: dict
    sigma_obs_dic: dict
    Ytime_dic: dict
    Hz_dic: dict
    siteindicator_dic: dict
    nbasis: int
    zprior_mus: np.ndarray
    zprior_sigma2s : np.ndarray
    forecast_noise: np.ndarray
    nperiod: int
    sigma2_exc: float
    kappa_x_vector: np.ndarray
    xprior: dict
    bcprior: dict
    rprior: dict
    nxout: int
    nr: int
    kappa_r: float = 0.0
    nbc: int | None = None
    za_mu_warmstart: np.ndarray | None = None
    err_var_dic: dict | None = None
    Y_dic_raw: dict | None = None
    Hz_dic_raw: dict | None = None
    analysis_form: str = "information"
    warm_start: bool = False
    gn_stopping_rule: str = "cost"
    gn_tol: float | None = None
    gn_max_inner_iters: int = 10
    # mean_correction: passed through to abs_inputs so that the backward
    # sampler can return a mean-corrected copy of each sampled path (see
    # augmented_backward_sampler). The forward filter itself is unchanged.
    mean_correction: bool = False
    # z_reference: None (default) when Hz_dic is float64. With a float32
    # Hz_dic (h_precision = "float32", see precision.py) it is the fixed
    # reference state, and Y_dic and Y_dic_raw then hold Y - H z_reference
    # rather than Y. The Gram step and the backward sampler's residuals add
    # the z_reference part back in float64.
    z_reference: np.ndarray | None = None


@dataclass
class abs_inputs:
    zf_mu: np.ndarray
    # Pf: np.ndarray
    Pf_chol: np.ndarray
    za_mu: np.ndarray
    Pa: np.ndarray
    nperiod: int
    Y_dic: dict
    Hz_dic: dict
    nbasis: int
    nxout: int
    nbc: int
    xprior: dict
    bcprior: dict
    rprior: dict
    nr: int
    kappa_xin: float
    kappa_xout: float | None
    kappa_r: float = 0.0
    # Gauss-Newton diagnostics from the forward filter, one entry per period
    # (see iterative_analysis_update), and the time spent in it.
    gn_converged: np.ndarray | None = None
    gn_steps: np.ndarray | None = None
    gn_decrease: np.ndarray | None = None
    gn_seconds: float = 0.0
    # Post-hoc mean correction (see augmented_backward_sampler). G_list and
    # g_list are the per-period G_t = H_t' R_t^-1 H_t and g_t = H_t' R_t^-1 Y_t
    # used by the forward filter's analysis; they are only needed when
    # mean_correction is True.
    mean_correction: bool = False
    G_list: list | None = None
    g_list: list | None = None
    # z_reference: as in amxkf_inputs. When it is given, Y_dic holds
    # Y - Hz z_reference, and observation_residuals() uses it to form the
    # residuals.
    z_reference: np.ndarray | None = None



def augmented_forecast_model(
    z_mu,
    P_aug,
    kappa_out,
    kappa_in,
    Q_aug,
    nbasis,
    nbc,
    nxout,
    nr,
    kappa_r=0.0,
    rprior=0.0,
):
    """
    Vectorised forecast model for the augmented MXKF.

    The augmented state is ordered as:

        z = [x_out, x_in, x_bc, r_out, r_in]

    where:

        x_out : outer basis coefficients, length nout
        x_in  : inner basis coefficients, length nbasis - nout
        x_bc  : optional boundary-condition states, length nbc
        r_out : scalar reference state driving x_out
        r_in  : scalar reference state driving x_in

    The basis coefficients relax toward their respective reference states:

        x_out(t + 1) = kappa_out * x_out(t) + (1 - kappa_out) * r_out(t)

        x_in(t + 1) = kappa_in * x_in(t) + (1 - kappa_in) * r_in(t)

    The reference states relax toward rprior:

        r_out(t + 1) = kappa_r * r_out(t) + (1 - kappa_r) * rprior

        r_in(t + 1) = kappa_r * r_in(t) + (1 - kappa_r) * rprior

    This is an affine Gaussian forecast model:

        zf_mu = F_aug @ z_mu + b
        Pf_aug = F_aug @ P_aug @ F_aug.T + Q_aug

    where b contains the deterministic prior contributions for r_out
    and r_in.

    Parameters
    ----------
    z_mu : ndarray, shape (nstate,)
        Current augmented-state mean.

    P_aug : ndarray, shape (nstate, nstate)
        Current augmented-state covariance matrix.

    kappa_out : float
        Persistence parameter for the outer basis coefficients.

        Values between zero and one cause the outer coefficients to
        relax toward r_out.

    kappa_in : float
        Persistence parameter for the inner basis coefficients.

        Values between zero and one cause the inner coefficients to
        relax toward r_in.

    Q_aug : ndarray
        Forecast-noise covariance. This can be either:

        - a full matrix with shape (nstate, nstate), or
        - a vector with shape (nstate,), interpreted as its diagonal.

    nbasis : int
        Total number of basis coefficients.

    nbc : int or None, default=None
        Number of boundary-condition states.

    nxout : int, default=6
        Number of outer basis coefficients.

    kappa_r : float, default=0.0
        Persistence parameter for both scalar reference states.

        Typical interpretations are:

        - kappa_r = 0:
          reference states move immediately to rprior;

        - 0 < kappa_r < 1:
          reference states relax exponentially toward rprior;

        - kappa_r = 1:
          reference states are persistent and rprior has no effect.

    rprior : float, default=0.0
        Prior or equilibrium value toward which both r_out and r_in
        relax.

        This is treated as a fixed deterministic input, not as an
        uncertain component of the augmented state.

    Returns
    -------
    zf_mu : ndarray, shape (nstate,)
        Forecast augmented-state mean.

    Pf_aug : ndarray, shape (nstate, nstate)
        Forecast augmented-state covariance.
    """
    # ------------------------------------------------------------------
    # Dimensions and input validation
    # ------------------------------------------------------------------
    nbc = 0 if nbc is None else nbc
    nxin = nbasis - nxout
    nstate = nbasis + nbc + nr

    z_mu = np.asarray(z_mu)
    P_aug = np.asarray(P_aug)

    # Use a floating-point-compatible dtype for the calculations.
    dtype = np.result_type(
        z_mu.dtype,
        P_aug.dtype,
        kappa_out,
        kappa_in,
        kappa_r,
        rprior,
        np.float64,
    )

    z_mu = z_mu.astype(dtype, copy=False)
    P_aug = P_aug.astype(dtype, copy=False)

    # ------------------------------------------------------------------
    # State indices
    # ------------------------------------------------------------------
    iout = slice(0, nxout)
    iin = slice(nxout, nbasis)
    ibc = slice(nbasis, nbasis + nbc)
    ir = slice(nbasis + nbc, nstate)
    irout = slice(nbasis + nbc, nstate - 1)
    irin = slice(-1, nstate)
    # rout = nbasis + nbc

    alpha_out = 1.0 - kappa_out
    alpha_in = 1.0 - kappa_in
    alpha_r = 1.0 - kappa_r

    # ------------------------------------------------------------------
    # Mean forecast
    #
    #     zf_mu = F_aug @ z_mu + b
    # ------------------------------------------------------------------
    zf_mu = np.empty(nstate, dtype=dtype)

    # Outer basis coefficients relax toward the current outer
    # reference state.
    zf_mu[iout] = (
        kappa_out * z_mu[iout]
        + alpha_out * z_mu[irout]
    )

    # Inner basis coefficients relax toward the current inner
    # reference state.
    zf_mu[iin] = (
        kappa_in * z_mu[iin]
        + alpha_in * z_mu[irin]
    )

    # Boundary-condition states are persistent.
    if nbc:
        zf_mu[ibc] = z_mu[ibc]

    # Reference states relax toward the fixed prior value.
    zf_mu[irout] = (
        kappa_r * z_mu[irout]
        + alpha_r * rprior
    )

    zf_mu[irin] = (
        kappa_r * z_mu[irin]
        + alpha_r * rprior
    )

    # ------------------------------------------------------------------
    # Covariance forecast
    #
    #     Pf_aug = F_aug @ P_aug @ F_aug.T
    #
    # The prior contribution:
    #
    #     (1 - kappa_r) * rprior
    #
    # is deterministic. It shifts the forecast mean but does not add
    # uncertainty, so it does not appear in the covariance calculation.
    #
    # Apply F_aug to the rows first and then apply F_aug.T to the
    # columns. This avoids constructing the full Jacobian.
    # ------------------------------------------------------------------

    # Left multiplication:
    #
    #     FP = F_aug @ P_aug
    #
    FP = P_aug.copy()

    # Outer coefficient rows.
    FP[iout, :] = (kappa_out * P_aug[iout, :] + alpha_out * P_aug[irout, :])

    # Inner coefficient rows.
    FP[iin, :] = (kappa_in * P_aug[iin, :] + alpha_in * P_aug[irin, :])

    # Boundary-condition rows remain unchanged because those states
    # use an identity transition.

    # Reference-state rows are scaled by kappa_r.
    FP[ir, :] = kappa_r * P_aug[ir, :]

    # Right multiplication:
    #
    #     Pf_aug = FP @ F_aug.T
    #
    Pf_aug = FP.copy()

    # Outer coefficient columns.
    Pf_aug[:, iout] = (kappa_out * FP[:, iout] + alpha_out * FP[:, irout])

    # Inner coefficient columns.
    Pf_aug[:, iin] = (kappa_in * FP[:, iin] + alpha_in * FP[:, irin])

    # Boundary-condition columns remain unchanged.

    # Reference-state columns are scaled by kappa_r.
    Pf_aug[:, ir] = kappa_r * FP[:, ir]
    # Pf_aug[:, irin] = kappa_r * FP[:, irin]

    # ------------------------------------------------------------------
    # Add forecast-noise covariance
    # ------------------------------------------------------------------
    Q_aug = np.asarray(Q_aug, dtype=dtype)

    if Q_aug.ndim == 1:
        if Q_aug.shape != (nstate,):
            raise ValueError(f"Diagonal Q_aug must have shape ({nstate},), but has shape {Q_aug.shape}.")

        Pf_aug[np.diag_indices(nstate)] += Q_aug

    elif Q_aug.ndim == 2:
        if Q_aug.shape != (nstate, nstate):
            raise ValueError(f"Full Q_aug must have shape ({nstate}, {nstate}), but has shape {Q_aug.shape}.")

        Pf_aug += Q_aug

    else:
        raise ValueError("Q_aug must be either a one-dimensional diagonal vector or a two-dimensional covariance matrix.")

    # Remove small floating-point asymmetries.
    Pf_aug = 0.5 * (Pf_aug + Pf_aug.T)

    return zf_mu, Pf_aug


def _analysis_cost_change(u_new, z_new, u_old, z_old, zf_mu, Pf_chol, G, g):
    """
    Change in the analysis cost function, J(u_new) - J(u_old).

    The analysis mean is the optimisation-space state u that minimises

        J(u) = (u - zf)' Pf^-1 (u - zf)  +  (Y - H z)' R^-1 (Y - H z),    z = z(u)

    i.e. the departure from the forecast plus the misfit to the observations,
    each weighted by its own error covariance. Both terms can be evaluated
    from nz-sized quantities alone, without the (ny, nz) observation operator:

    - Forecast term: with Pf = L L', (u - zf)' Pf^-1 (u - zf) = |L^-1 (u - zf)|^2.

    - Observation term: expanding it with G = H' R^-1 H and g = H' R^-1 Y
      gives Y' R^-1 Y - 2 g' z + z' G z. The first part is the same for every
      z, so the change in this term between two states is

          (z_new - z_old)' (G (z_new + z_old) - 2 g).

      Computing the change directly, rather than J at each point and then
      subtracting, avoids losing precision against the large Y' R^-1 Y when
      the two states are close together.

    Parameters
    ----------
    u_new, u_old : numpy.ndarray
        The two states, in optimisation space.
    z_new, z_old : numpy.ndarray
        The same two states in natural space, z(u_new) and z(u_old).
    zf_mu : numpy.ndarray
        Forecast mean, in optimisation space.
    Pf_chol : numpy.ndarray
        Lower Cholesky factor of the forecast covariance Pf.
    G, g : numpy.ndarray
        ``H' R^-1 H`` and ``H' R^-1 Y`` for this period.
    """
    forecast_term_new = np.sum(solve_triangular(Pf_chol, u_new - zf_mu, lower=True) ** 2)
    forecast_term_old = np.sum(solve_triangular(Pf_chol, u_old - zf_mu, lower=True) ** 2)

    observation_term_change = (z_new - z_old) @ (G @ (z_new + z_old) - 2.0 * g)

    return (forecast_term_new - forecast_term_old) + observation_term_change


def _anderson_step(za_mu, gn_step, previous_za_mu, previous_gn_step):
    """
    First-order Anderson acceleration of the Gauss-Newton iteration.

    Each Gauss-Newton iteration is a fixed-point map, u -> u + gn_step(u).
    Combining the last two iterates extrapolates towards the fixed point,
    which usually needs fewer iterations than plain Gauss-Newton.

    Returns the proposed step, or None if the extrapolation is ill-conditioned
    (the two Gauss-Newton steps are almost the same) or more than 10 times
    longer than the plain Gauss-Newton step. The caller still has to check
    that the step lowers the analysis cost before using it.
    """
    change_in_step = gn_step - previous_gn_step
    denominator = change_in_step @ change_in_step

    # Relative guard: when both steps are tiny the denominator is mostly
    # rounding error.
    if denominator <= 1e-14 * max(gn_step @ gn_step, 1e-30):
        return None

    gamma = (gn_step @ change_in_step) / denominator
    step = gn_step - gamma * ((za_mu - previous_za_mu) + change_in_step)

    # Trust region: reject extrapolations much longer than the Gauss-Newton step.
    if np.linalg.norm(step) > 10 * np.linalg.norm(gn_step):
        return None

    return step


def _gauss_newton_target(u, z_lin, Wb, zf_mu, G, g, Pf_chol, Pf_inv, analysis_form):
    """
    Minimiser of the analysis cost J with z linearised about u,
    z(v) ~ z_lin + diag(Wb) (v - u), where z_lin = z(u) and Wb is its
    Jacobian from build_Wb. This is an ordinary Kalman update.

    Also returns the factorisation from the gain calculation, from which
    the analysis covariance at u is formed.
    """
    # H.T @ diag(r_inv) @ d for the linearised innovation
    #   d = Y - H @ z_lin - H @ diag(Wb) @ (zf_mu - u),
    # written with the precomputed G and g so that the (ny, nz)
    # observation operator is never needed here.
    h = g - G @ (z_lin + Wb * (zf_mu - u))

    if analysis_form == "information":
        Kd, gain_factor = kalman_gain_information_from_gram(Pf_inv, G, Wb, h)
    else:
        Kd, gain_factor = kalman_gain_woodbury_from_gram(Pf_chol, G, Wb, h)

    return zf_mu + Kd, gain_factor


def _predicted_cost_decrease(gn_step, Wb, G, Pf_chol, Pf_inv):
    """
    Decrease in the linearised analysis cost from taking the full
    Gauss-Newton step, gn_step' A gn_step with A = Pf^-1 + diag(Wb) G diag(Wb)
    the linearised posterior precision.

    This is the squared length of the remaining step measured in posterior
    standard deviations: any linear combination a' u of the state is within
    sqrt(decrease) posterior standard deviations of its linearised optimum.
    Pf_inv is used when given (information form), otherwise Pf_chol.
    """
    if Pf_inv is not None:
        forecast_term = gn_step @ (Pf_inv @ gn_step)
    else:
        forecast_term = np.sum(solve_triangular(Pf_chol, gn_step, lower=True) ** 2)

    weighted_step = Wb * gn_step

    return forecast_term + weighted_step @ (G @ weighted_step)


def iterative_analysis_update(zf_mu, za_mu_current, G, g, Pf, xprior, bcprior, rprior, nbasis, nbc, nr, max_inner_iters=10, tol=None, analysis_form="information", stopping_rule="cost"):

    """
    Analysis update for one filter time step, iterated with Gauss-Newton to
    allow for the non-linear (lognormal) state transform.

    The analysis mean is the minimiser of the analysis cost function

        J(u) = (u - zf)' Pf^-1 (u - zf)  +  (Y - H z(u))' R^-1 (Y - H z(u))

    where u is the state in optimisation space, zf the forecast mean, and
    z(u) the natural-space state from state_vector_mu_transform. Lognormal
    blocks make z(u) non-linear, so J is minimised iteratively. Each
    Gauss-Newton iteration linearises z(u) about the current estimate and
    solves the resulting linear-Gaussian problem exactly (an ordinary Kalman
    update). That solution is the "Gauss-Newton target", and the move from
    the current estimate to it is the "Gauss-Newton step".

    Each iteration:

    1. Compute the Gauss-Newton target from the current estimate.
    2. Check for convergence, by ``stopping_rule``:

       - "cost" (default): stop once taking the Gauss-Newton step would
         lower the linearised J by less than ``tol``. Move to the target
         only if that does not increase J, as a long step along a direction
         the data barely constrain can still be a poor linearisation.
       - "step": stop once the Gauss-Newton step is smaller than ``tol`` in
         every component, and move to the target.

    3. Otherwise, move to a new estimate, but only if it lowers J. From the
       second iteration onwards a first-order Anderson-accelerated step is
       tried first. If that is unavailable or does not lower J, the
       Gauss-Newton step is used, halved up to 9 times until it lowers J.
       If nothing lowers J, stop without converging.

    Accepting steps on J, rather than on the observation misfit alone, makes
    the result independent of the starting estimate: a warm start that fits
    the observations better than the minimum of J still moves to it.

    For all-normal priors z(u) is linear, so the first Gauss-Newton target is
    already the exact Kalman analysis.

    Parameters
    ----------
    zf_mu : numpy.ndarray
        Forecast mean in optimisation space.
    za_mu_current : numpy.ndarray
        Starting estimate of the analysis mean in optimisation space, e.g. a
        warm start from the previous Gibbs iteration.
    G : numpy.ndarray
        State-space Gram matrix ``H.T @ diag(r_inv) @ H``, precomputed by the
        caller (see iterative_augmented_mxkf) since it depends only on the
        fixed H/r_inv for this period, not on Pf or the estimate.
    g : numpy.ndarray
        State-space vector ``H.T @ diag(r_inv) @ Y``, precomputed alongside G
        for the same reason.
    Pf : numpy.ndarray
        Forecast-error covariance matrix.
    xprior, bcprior, rprior : dict
        Prior information used by the state transformation and its
        linearisation.
    nbasis : int
        Number of basis coefficients.
    nbc : int
        Number of boundary-condition components.
    nr : int
        Number of relaxation terms. Currently either 1 or 2.
    max_inner_iters : int, optional
        Maximum number of Gauss-Newton iterations. Default is 10.
    tol : float, optional
        Convergence tolerance. For stopping_rule="cost", the predicted
        decrease in J (default ``0.1``; J is -2 log posterior, so any linear
        combination of the state is then within sqrt(0.1) ~ 0.3 posterior
        standard deviations of its optimum). For stopping_rule="step", the
        largest component of the Gauss-Newton step (default ``1e-2``).
    stopping_rule : {"cost", "step"}, optional
        Convergence test; see step 2 above. Default is "cost".
    analysis_form : {"information", "woodbury"}, optional
        How the Kalman gain and analysis covariance are computed. Both are
        algebraically identical. "information" (the default) factorises
        the posterior precision ``Pf^-1 + diag(Wb) @ G @ diag(Wb)``
        directly and is usually faster; "woodbury" uses the Woodbury
        system ``I + L.T @ diag(Wb) @ G @ diag(Wb) @ L`` and is the more
        robust choice if Pf becomes badly conditioned.

    Returns
    -------
    za_mu : numpy.ndarray
        Analysis mean in optimisation space.
    Pa : numpy.ndarray
        Analysis-error covariance, linearised at the returned mean.
    Pf_chol : numpy.ndarray
        Lower Cholesky factor of Pf (reused by the backward sampler).
    converged : bool
        True if the convergence test was met within ``max_inner_iters``
        iterations.
    n_steps : int
        Number of Gauss-Newton iterations used. When not converged, fewer
        than ``max_inner_iters`` means no step lowered J.
    final_decrease : float
        Predicted decrease in J from one more Gauss-Newton step at the
        returned mean, i.e. how far it is from the linearised optimum.
    """

    if analysis_form not in ("information", "woodbury"):
        raise ValueError(f"Unknown analysis_form: {analysis_form!r}. Expected 'information' or 'woodbury'.")

    if stopping_rule not in ("cost", "step"):
        raise ValueError(f"Unknown stopping_rule: {stopping_rule!r}. Expected 'cost' or 'step'.")

    if tol is None:
        tol = 0.1 if stopping_rule == "cost" else 1e-2

    Pf_chol, _, _ = _cholesky_with_repair(Pf)

    # Pf is fixed across the inner loop, so the information form's Pf^-1 is
    # formed once here and reused by every gain evaluation below.
    Pf_inv = precision_from_cholesky(Pf_chol) if analysis_form == "information" else None

    za_mu = za_mu_current
    converged = False
    n_steps = 0

    # The previous estimate and its Gauss-Newton step, for Anderson acceleration.
    previous_za_mu = None
    previous_gn_step = None

    for _ in range(max_inner_iters):

        n_steps += 1

        # Linearise z(u) about the current estimate and solve the resulting
        # linear-Gaussian problem.
        z = state_vector_mu_transform(za_mu, xprior, bcprior, rprior, nbasis, nbc, nr)
        Wb = build_Wb(z, xprior, bcprior, rprior, nbasis, nbc)
        gn_target, _ = _gauss_newton_target(za_mu, z, Wb, zf_mu, G, g, Pf_chol, Pf_inv, analysis_form)
        gn_step = gn_target - za_mu

        if stopping_rule == "step" and np.max(np.abs(gn_step)) < tol:
            za_mu = gn_target
            converged = True
            break

        if stopping_rule == "cost" and _predicted_cost_decrease(gn_step, Wb, G, Pf_chol, Pf_inv) < tol:
            z_target = state_vector_mu_transform(gn_target, xprior, bcprior, rprior, nbasis, nbc, nr)

            if _analysis_cost_change(gn_target, z_target, za_mu, z, zf_mu, Pf_chol, G, g) <= 0:
                za_mu = gn_target

            converged = True
            break

        # Candidate steps, in order of preference: the Anderson-accelerated
        # step (from the second iteration onwards), then the Gauss-Newton
        # step, halved up to 9 times. The first candidate that does not
        # increase J is taken.
        candidate_steps = []

        if previous_gn_step is not None:
            anderson_step = _anderson_step(za_mu, gn_step, previous_za_mu, previous_gn_step)
            if anderson_step is not None:
                candidate_steps.append(anderson_step)

        candidate_steps += [gn_step * 0.5**k for k in range(10)]

        step = None

        for candidate in candidate_steps:
            u_new = za_mu + candidate
            z_new = state_vector_mu_transform(u_new, xprior, bcprior, rprior, nbasis, nbc, nr)

            if _analysis_cost_change(u_new, z_new, za_mu, z, zf_mu, Pf_chol, G, g) <= 0:
                step = candidate
                break

        if step is None:
            # No step lowers J. Stop here rather than move to a worse
            # estimate; converged stays False.
            break

        previous_za_mu, previous_gn_step = za_mu, gn_step
        za_mu = za_mu + step

    # Analysis covariance, from the linearisation at the returned mean.
    z = state_vector_mu_transform(za_mu, xprior, bcprior, rprior, nbasis, nbc, nr)
    Wb = build_Wb(z, xprior, bcprior, rprior, nbasis, nbc)
    final_target, gain_factor = _gauss_newton_target(za_mu, z, Wb, zf_mu, G, g, Pf_chol, Pf_inv, analysis_form)
    final_decrease = _predicted_cost_decrease(final_target - za_mu, Wb, G, Pf_chol, Pf_inv)

    if analysis_form == "information":
        Pa = covariance_from_information_factor(gain_factor)
    else:
        Pa = covariance_from_woodbury_factor(Pf_chol, gain_factor)

    return za_mu, Pa, Pf_chol, converged, n_steps, final_decrease


def laplace_third_derivative_term(za_mu, P, G, g, xprior, bcprior, rprior, nbasis, nbc, nr):
    """
    Third-derivative vector c of the Laplace (third-order) mean correction for
    one period's observation term.

    The Gaussian approximations used by the filter and backward sampler are
    centred on the mode in optimisation space u. With lognormal blocks the
    observations y = H z(u) + eps, z = exp(u), make the posterior skewed
    towards low u, so its mean lies below the mode, and treating the mode as
    the mean biases lognormal states (and totals built from them) upwards.
    The standard third-order Laplace result is

        E[u] ~ u_mode + 0.5 * Sigma @ c,   c_j = sum_kl T_jkl Sigma_kl,

    where T is the third-derivative tensor of the log posterior at the mode and
    Sigma the posterior covariance. The prior and transition are Gaussian in u,
    so only the observation terms contribute to T. They are separable by
    period, so c for period t only needs that period's covariance block
    (augmented_backward_sampler passes the smoothed block S_t). For one period,
    l(u) = g' z - 0.5 z' G z. Writing w = dz/du, v = d2z/du2 = d3z/du3
    (w = v = exp(u) for lognormal states; w = 1, v = 0 for normal states) and
    r = g - G z, the contraction is

        c = v * r * diag(P) - 2 v * ((G * P) @ w) - w * (G @ (v * diag(P)))

    It needs only the per-period Gram quantities G, g and a covariance, so it
    does not depend on the number of observations. For all-normal priors
    v = 0 and c is zero.

    Parameters
    ----------
    za_mu : numpy.ndarray
        Point at which the derivatives are evaluated (the period's analysis
        mode), in optimisation space.
    P : numpy.ndarray
        Covariance block contracted with T (the smoothed covariance S_t in
        augmented_backward_sampler).
    G, g : numpy.ndarray
        ``H' R^-1 H`` and ``H' R^-1 Y`` for this period.
    xprior, bcprior, rprior : dict
        Priors, used to find which blocks are lognormal.
    nbasis, nbc, nr : int
        Block sizes; nbc may be None or 0.

    Returns
    -------
    numpy.ndarray
        The vector c (length of za_mu). The mean shift is 0.5 * Sigma @ c,
        with Sigma the covariance of the whole path (see
        augmented_backward_sampler).
    """
    nbc = 0 if nbc is None else nbc

    lognormal = np.zeros(za_mu.shape[0], dtype=bool)
    lognormal[:nbasis] = xprior["pdf"] == "lognormal"
    if nbc:
        lognormal[nbasis:nbasis + nbc] = bcprior["pdf"] == "lognormal"
    lognormal[-nr:] = rprior["pdf"] == "lognormal"

    z = state_vector_mu_transform(za_mu, xprior, bcprior, rprior, nbasis, nbc, nr)
    w = np.where(lognormal, z, 1.0)
    v = np.where(lognormal, z, 0.0)
    r = g - G @ z
    dP = np.diag(P)

    return v * r * dP - 2.0 * v * ((G * P) @ w) - w * (G @ (v * dP))


def iterative_augmented_mxkf(config: amxkf_inputs) -> abs_inputs:

    nx = config.nbasis

    kappa_xin = config.kappa_x_vector[-1]

    if config.nxout > 0 and len(config.kappa_x_vector) == 2:

        kappa_xout = config.kappa_x_vector[0]

    elif config.nxout > 0 and len(config.kappa_x_vector) == 1:
        kappa_xout = kappa_xin

    else:

        kappa_xout = -np.inf
    
    if config.nbc:
        nz = nx + config.nbc + config.nr
    else:
        nz = nx + config.nr

    zf_mu = np.zeros((config.nperiod, nz))
    Pf = np.zeros((config.nperiod, nz, nz))
    Pf_chol = np.zeros((config.nperiod, nz, nz))
    za_mu = np.zeros((config.nperiod, nz))
    Pa = np.zeros((config.nperiod, nz, nz))

    # ------------------------------------------------------------------
    # Precompute the per-period state-space Gram reduction, G_t = H_t.T @
    # diag(r_inv_t) @ H_t and g_t = H_t.T @ diag(r_inv_t) @ Y_t, before the
    # sequential filter recursion below.
    #
    # This is the dominant cost of the forward filter (O(ny_t * nz**2) per
    # period), but unlike zf_mu/Pf/za_mu/Pa it does not depend on the
    # recursion at all -- only on the fixed H_t/Y_t and this iteration's
    # (shared, scalar, unless a period-varying err_var_dic is supplied)
    # r_inv_t. Computing every period's G_t/g_t here, in one pass with no
    # cross-period dependency, rather than recomputing it once per period
    # interleaved inside the recursive loop, is a pure reordering of the
    # same arithmetic -- it changes nothing about the numbers produced.
    # ------------------------------------------------------------------
    G_list = [None] * config.nperiod
    g_list = [None] * config.nperiod

    for t in range(config.nperiod):
        H_t = config.Hz_dic[t]
        Y_t = config.Y_dic[t]

        if config.err_var_dic is not None:
            # Precomputed, e.g. by an AR(1)/OU residual-correlation whitening
            # step. Falls back to the plain i.i.d. formula below when absent,
            # so callers that don't use that feature are unaffected.
            err_var_inv = 1 / config.err_var_dic[t]
        else:
            sigma_obs = config.sigma_obs_dic[t]
            err_var_inv = 1 / (config.sigma2_exc + sigma_obs**2)

        # The products below are done in H's own precision (float32 with
        # h_precision = "float32", otherwise float64). err_var_inv is
        # converted to that precision first: multiplying a float32 H by a
        # float64 err_var_inv would make numpy silently build a float64 copy
        # of H and do the whole product in float64. G and g are converted to
        # float64 straight away, so everything after this loop is float64.
        # For a float64 H none of these conversions changes anything.
        HTrinv = H_t.T * err_var_inv.astype(H_t.dtype, copy=False)[None, :]
        G_list[t] = (HTrinv @ H_t).astype(np.float64, copy=False)

        if config.z_reference is None:
            g_list[t] = HTrinv @ Y_t
        else:
            # Here Y_t holds Y - H z_reference (see amxkf_inputs), so
            #     g = H' R^-1 Y = H' R^-1 (Y - H z_reference) + G z_reference.
            # Only the small departure from the reference state goes through
            # the float32 product; the G z_reference part is added in float64.
            g_from_departure = (HTrinv @ Y_t.astype(H_t.dtype)).astype(np.float64)
            g_list[t] = g_from_departure + G_list[t] @ config.z_reference

    za_mu_current = zf_mu.copy() if config.za_mu_warmstart is None else config.za_mu_warmstart.copy()

    gn_converged = np.zeros(config.nperiod, dtype=bool)
    gn_steps = np.zeros(config.nperiod, dtype=int)
    gn_decrease = np.zeros(config.nperiod)
    gn_seconds = 0.0

    for t in range(config.nperiod):

        if t == 0:
            zf_mu[t] = config.zprior_mus
            Pf[t] = np.diag(config.zprior_sigma2s)
        else:
            zf_mu[t], Pf[t] = augmented_forecast_model(za_mu[t-1], Pa[t-1], kappa_xout, kappa_xin, config.forecast_noise, config.nbasis, config.nbc, config.nxout,  config.nr, config.kappa_r, config.rprior["mu"])
            # zf_mu[t], Pf[t] = slow_augmented_forecast_model(za_mu[t-1], Pa[t-1], config.F_aug, Q_aug)


        # warm_start=False (default): start every period from its forecast mean.
        za_mu_start = za_mu_current[t] if config.warm_start else zf_mu[t]

        gn_start = time.perf_counter()

        (za_mu[t], Pa[t], Pf_chol[t],
         gn_converged[t], gn_steps[t], gn_decrease[t]) = iterative_analysis_update(zf_mu[t], za_mu_start, G_list[t], g_list[t], Pf[t], config.xprior, config.bcprior, config.rprior, config.nbasis, config.nbc, config.nr, max_inner_iters=config.gn_max_inner_iters, tol=config.gn_tol, analysis_form=config.analysis_form, stopping_rule=config.gn_stopping_rule)

        # The filter always propagates the analysis mode. The mean correction
        # (mean_correction=True) is applied afterwards, in
        # augmented_backward_sampler, to a copy of the sampled path, so it never
        # feeds back into the forecasts or into the hyperparameter updates.

        gn_seconds += time.perf_counter() - gn_start

    # The backward sampler computes residuals (Y_dic - Hz_dic @ z) purely as a
    # diagnostic fed to the sigma2_exc/sigma2_qx Gibbs updates. Those updates
    # assume the residual's marginal variance is sigma2_exc + sigma_obs**2, so
    # they need the *raw* (unwhitened) Y/Hz, not whatever was used internally
    # above to drive the Kalman gain. Defaults to the same dict when no
    # whitening is in use, i.e. unchanged behaviour.
    Y_dic_for_residuals = config.Y_dic_raw if config.Y_dic_raw is not None else config.Y_dic
    Hz_dic_for_residuals = config.Hz_dic_raw if config.Hz_dic_raw is not None else config.Hz_dic

    return abs_inputs(zf_mu=zf_mu,
                        #  Pf=Pf,
                         Pf_chol=Pf_chol,
                         za_mu=za_mu,
                         Pa=Pa,
                         kappa_xout=kappa_xout,
                         kappa_xin=kappa_xin,
                         nperiod=config.nperiod,
                         Y_dic=Y_dic_for_residuals,
                         Hz_dic=Hz_dic_for_residuals,
                         nbasis=config.nbasis,
                         nbc=config.nbc,
                         nxout=config.nxout,
                         xprior=config.xprior,
                         bcprior=config.bcprior,
                         rprior=config.rprior,
                         nr=config.nr,
                         kappa_r=config.kappa_r,
                         gn_converged=gn_converged,
                         gn_steps=gn_steps,
                         gn_decrease=gn_decrease,
                         gn_seconds=gn_seconds,
                         # Post-hoc mean correction: the per-period Gram
                         # quantities used above (whitened if residual
                         # whitening is on) are needed to build its c_t terms.
                         mean_correction=config.mean_correction,
                         G_list=G_list,
                         g_list=g_list,
                         z_reference=config.z_reference,
                         )


def observation_residuals(Y, H, z, z_reference=None):
    """
    Model-data residuals Y - H z for one period.

    With z_reference None (h_precision = "float64", the default) this is
    exactly Y - H @ z.

    With a z_reference (h_precision = "float32", see precision.py), Y holds
    Y - H z_reference rather than Y, and the residual is formed as

        Y - H z = (Y - H z_reference) - H (z - z_reference).

    The large background part, H z_reference, never passes through float32
    arithmetic: the float32 product H (z - z_reference) only has to resolve
    the much smaller departure from the reference state. Converting
    z - z_reference to H's dtype keeps the product in float32 (multiplying a
    float32 H by a float64 vector would make numpy build a float64 copy of
    H). The result is float64.
    """
    if z_reference is None:
        return Y - H @ z

    departure = (z - z_reference).astype(H.dtype)

    return Y - H @ departure


def augmented_backward_sampler(
    config: abs_inputs,
    rng=None,
):
    """
    Backward simulation sampler for an augmented MXKF state.

    Supported state layouts
    -----------------------
    When config.nr == 2:

        z_mu = [x_out, x_in, bc, r_out, r_in]

    When config.nr == 1:

        z_mu = [x_in, bc, r_in]

    In the one-reference-state case, config.nxout must be zero because
    there is no r_out state to drive outer basis coefficients.

    The basis-coefficient transitions are:

        x_out(t + 1) = kappa_out * x_out(t) + (1 - kappa_out) * r_out(t)

        x_in(t + 1) = kappa_in * x_in(t) + (1 - kappa_in) * r_in(t)

    The reference-state transitions are:

        r(t + 1) = kappa_r * r(t) + (1 - kappa_r) * rprior

    The additive rprior term affects the forecast mean but not the
    transition Jacobian used by the backward sampler. Therefore, the
    reference-state block of the transition Jacobian is:

        kappa_r * I

    Boundary-condition states are persistent:

        bc(t + 1) = bc(t)

    The structured transition is used to calculate:

        M1 = Pa[t] @ F.T

    without explicitly constructing the full transition matrix.

    Expected config attributes
    --------------------------
    nperiod
    nbasis
    nbc
    nxout
    nr
    kappa_xout
    kappa_xin
    za_mu
    zf_mu
    Pa
    Pf
    Y_dic
    Hz_dic
    xprior
    bcprior
    rprior

    Optional config attributes
    --------------------------
    kappa_r

        Reference-state persistence parameter. If absent, it defaults
        to zero.

    mean_correction, G_list, g_list
        If mean_correction is True, a mean-corrected copy of the sampled
        path is also returned (see below). G_list and g_list must then hold
        the per-period Gram quantities used by the forward filter.

    Post-hoc mean correction
    ------------------------
    The sampled path is a draw from the Gaussian approximation N(m, Sigma)
    to p(u_0:T | hyperparameters, y), centred on the (mode-based) smoothed
    path m. For lognormal states the true posterior mean lies below the mode.
    With mean_correction=True the third-order Laplace mean correction of the
    whole path,

        Delta = 0.5 * Sigma @ c,

    is added to the sampled path, giving a draw from N(m + Delta, Sigma):
    the same Gaussian, recentred on an estimate of the posterior mean. The
    observation terms are separable by period, so c_t (see
    laplace_third_derivative_term) needs only the smoothed covariance block

        S_t = cov_t + A_t S_{t+1} A_t',   S_T = Pa_T,

    which is accumulated in the backward loop below from quantities it
    already computes (cov_t = Pa_t - A_t Pf_{t+1} A_t' is the conditional
    covariance used for sampling). Sigma @ (0.5 c) is then obtained without
    forming Sigma, by one linear forward pass and one linear backward pass
    with the same gains (a Kalman filter/RTS smoother acting on the extra
    linear terms 0.5 c_t):

        forward:  Da_0 = 0.5 Pa_0 c_0,
                  Da_t = Pa_t Pf_t^-1 F Da_{t-1} + 0.5 Pa_t c_t
        backward: Ds_T = Da_T,
                  Ds_t = Da_t + A_t (Ds_{t+1} - F Da_t)

    The derivatives in c_t are evaluated at the filtered analysis modes.
    The uncorrected path is still returned and is the one the Gibbs
    hyperparameter updates should use: the correction changes only the
    reported fluxes, so it cannot feed back into sigma_qx, kappa, sigma_exc or
    tau. Updating sigma_qx from corrected paths biases it upwards and can run
    away.

    Parameters
    ----------
    config : abs_inputs
        Filter outputs, transition parameters, and transformation
        information.

    rng : numpy.random.Generator or None, default=None
        Random-number generator. If None, a new generator is created.

    Returns
    -------
    z_mu : ndarray
        Sampled states in transformed or Gaussian space (uncorrected).

    z : ndarray
        States after applying state_vector_mu_transform (uncorrected).

    state_residuals : ndarray
        Residuals of the uncorrected path, concatenated in chronological
        order.

    z_out : ndarray
        States to report: the mean-corrected path after applying
        state_vector_mu_transform if config.mean_correction is True,
        otherwise the same array as z.
    """
    if rng is None:
        rng = np.random.default_rng()

    # -------------------------------------------------------------
    # State dimensions and validation
    # -------------------------------------------------------------
    nperiod = int(config.nperiod)
    nbasis = int(config.nbasis)
    nxout = int(config.nxout)
    nr = int(config.nr)

    nbc = 0 if config.nbc is None else int(config.nbc)


    nxin = nbasis - nxout
    nstate = nbasis + nbc + nr

    # -------------------------------------------------------------
    # State slices
    # -------------------------------------------------------------
    ix_out = slice(0, nxout)
    ix_in = slice(nxout, nbasis)

    #  ibc not necessary as it behaves as a random walk
    # ibc = slice(nbasis, nbasis + nbc)

    r_start = nbasis + nbc
    ir = slice(r_start, r_start + nr)

    if nr == 1:
        # State layout:
        #
        #     [x_in, bc, r_in]
        #
        ir_out = None
        ir_in = r_start

    else:
        # State layout:
        #
        #     [x_out, x_in, bc, r_out, r_in]
        #
        ir_out = r_start
        ir_in = r_start + 1

    # -------------------------------------------------------------
    # Cache transition parameters
    # -------------------------------------------------------------
    kappa_out = float(config.kappa_xout)
    kappa_in = float(config.kappa_xin)

    # Preserve the previous kappa_r=0 behaviour if config.kappa_r
    # has not been supplied.
    kappa_r = float(config.kappa_r)

    one_minus_kappa_out = 1.0 - kappa_out
    one_minus_kappa_in = 1.0 - kappa_in

    # -------------------------------------------------------------
    # Cache state and covariance arrays
    # -------------------------------------------------------------
    Pa = np.asarray(config.Pa)
    Pf_chol = np.asarray(config.Pf_chol)
    za_mu = np.asarray(config.za_mu)
    zf_mu = np.asarray(config.zf_mu)

    Y_dic = config.Y_dic
    Hz_dic = config.Hz_dic

    # -------------------------------------------------------------
    # Allocate outputs
    # -------------------------------------------------------------
    z_mu = np.empty_like(za_mu)
    z = np.empty_like(z_mu)

    # Store residuals separately and concatenate once at the end.
    residuals = [None] * nperiod

    # -------------------------------------------------------------
    # Sample final state
    # -------------------------------------------------------------
    z_mu[-1] = _sample_gaussian_cholesky(mean=za_mu[-1], covariance=Pa[-1], rng=rng,)

    z[-1] = state_vector_mu_transform(z_mu[-1], config.xprior, config.bcprior, config.rprior, config.nbasis, config.nbc, config.nr)

    residuals[-1] = observation_residuals(Y_dic[nperiod - 1], Hz_dic[nperiod - 1], z[-1], config.z_reference)

    # -------------------------------------------------------------
    # Post-hoc mean correction set-up (see "Post-hoc mean correction"
    # in the docstring). c holds c_t for every period; the RTS gains are
    # kept for the linear backward pass. At the final period the smoothed
    # covariance is the analysis covariance, S_T = Pa_T.
    # -------------------------------------------------------------
    mean_correction = bool(config.mean_correction)

    if mean_correction:
        if config.G_list is None or config.g_list is None:
            raise ValueError("mean_correction=True needs G_list and g_list from the forward filter.")

        c = np.empty_like(za_mu)
        A_transpose_all = [None] * nperiod
        S_next = Pa[-1]
        c[-1] = laplace_third_derivative_term(za_mu[-1], S_next, config.G_list[-1], config.g_list[-1], config.xprior, config.bcprior, config.rprior, config.nbasis, config.nbc, config.nr)

    # -------------------------------------------------------------
    # Backward simulation
    # -------------------------------------------------------------
    for t in range(nperiod - 2, -1, -1):
        Pa_t = Pa[t]
        Pf_factor = (Pf_chol[t + 1], True)

        # ---------------------------------------------------------
        # Structured calculation:
        #
        #     M1 = Pa_t @ F.T
        #
        # Starting from Pa_t copies the persistent BC columns.
        # The basis and reference columns are then overwritten with
        # their corresponding structured transition calculations.
        # ---------------------------------------------------------
        M1 = Pa_t.copy()

        # Outer basis coefficients exist only when nxout > 0.
        #
        # The validation above guarantees that r_out also exists in
        # this case.
        if nxout > 0:
            np.multiply(Pa_t[:, ix_out], kappa_out, out=M1[:, ix_out],)

            M1[:, ix_out] += one_minus_kappa_out* Pa_t[:, ir_out, None]

        np.multiply(Pa_t[:, ix_in], kappa_in,out=M1[:, ix_in],)

        M1[:, ix_in] += one_minus_kappa_in * Pa_t[:, ir_in, None]

        # Every reference-state column is scaled by kappa_r.
        #
        # This handles both:
        #
        #     nr = 1: [r_in]
        #     nr = 2: [r_out, r_in]
        np.multiply(Pa_t[:, ir], kappa_r, out=M1[:, ir],)

        # ---------------------------------------------------------
        # RTS backward gain
        #
        #     A = M1 @ inv(Pf_tp1)
        #
        # Because Pf_tp1 is symmetric:
        #
        #     A.T = solve(Pf_tp1, M1.T)
        # ---------------------------------------------------------
        # Pf_L, _, _ = _cholesky_with_repair(Pf_tp1)
        # Pf_factor = (Pf_L, True)

        A_transpose = cho_solve(Pf_factor, M1.T, overwrite_b=False, check_finite=False,)

        # ---------------------------------------------------------
        # Conditional mean
        # ---------------------------------------------------------
        state_difference = z_mu[t + 1] - zf_mu[t + 1]

        mu_t = za_mu[t] + A_transpose.T @ state_difference

        # ---------------------------------------------------------
        # Conditional covariance
        #
        #     cov_t = Pa_t - A @ Pf_tp1 @ A.T
        #
        # Using M1 = A @ Pf_tp1 gives:
        #
        #     cov_t = Pa_t - M1 @ A.T
        # ---------------------------------------------------------
        cov_t = Pa_t - M1 @ A_transpose

        # Remove floating-point asymmetry before sampling.
        cov_t = _symmetrize_square(cov_t)

        # ---------------------------------------------------------
        # Post-hoc mean correction: smoothed covariance
        #
        #     S_t = cov_t + A_t S_{t+1} A_t'
        #
        # (equal to the RTS form Pa_t + A_t (S_{t+1} - Pf_{t+1}) A_t')
        # and this period's third-derivative vector c_t. The gain is
        # kept for the linear backward pass after this loop.
        # ---------------------------------------------------------
        if mean_correction:
            A_transpose_all[t] = A_transpose
            S_next = _symmetrize_square(cov_t + A_transpose.T @ S_next @ A_transpose)
            c[t] = laplace_third_derivative_term(za_mu[t], S_next, config.G_list[t], config.g_list[t], config.xprior, config.bcprior, config.rprior, config.nbasis, config.nbc, config.nr)

        # ---------------------------------------------------------
        # Draw conditional state
        # ---------------------------------------------------------
        z_mu[t] = _sample_gaussian_cholesky(mean=mu_t, covariance=cov_t, rng=rng,)

        z[t] = state_vector_mu_transform(z_mu[t], config.xprior, config.bcprior, config.rprior, config.nbasis, config.nbc, config.nr)

        residuals[t] = observation_residuals(Y_dic[t], Hz_dic[t], z[t], config.z_reference)

    # Preserve chronological ordering.
    state_residuals = np.concatenate(residuals)

    if not mean_correction:
        return z_mu, z, state_residuals, z

    # -------------------------------------------------------------
    # Post-hoc mean correction: Delta = 0.5 * Sigma @ c
    #
    # Linear forward pass (filter acting on the extra terms 0.5 c_t):
    #
    #     Da_0 = 0.5 Pa_0 c_0
    #     Da_t = Pa_t Pf_t^-1 F Da_{t-1} + 0.5 Pa_t c_t
    #
    # F Da_t is stored for the backward pass. It uses the same
    # structured transition as M1 above: x_out and x_in relax towards
    # r_out and r_in, BCs persist, and r is scaled by kappa_r.
    # -------------------------------------------------------------
    Da = np.empty_like(za_mu)
    F_Da = np.empty_like(za_mu)

    for t in range(nperiod):
        Da[t] = 0.5 * Pa[t] @ c[t]

        if t > 0:
            Da[t] += Pa[t] @ cho_solve((Pf_chol[t], True), F_Da[t - 1], check_finite=False)

        F_Da[t] = Da[t]

        if nxout > 0:
            F_Da[t, ix_out] = kappa_out * Da[t, ix_out] + one_minus_kappa_out * Da[t, ir_out]

        F_Da[t, ix_in] = kappa_in * Da[t, ix_in] + one_minus_kappa_in * Da[t, ir_in]
        F_Da[t, ir] = kappa_r * Da[t, ir]

    # -------------------------------------------------------------
    # Linear backward pass (RTS smoother with the gains kept above):
    #
    #     Ds_T = Da_T
    #     Ds_t = Da_t + A_t (Ds_{t+1} - F Da_t)
    #
    # Ds is the shift of the whole path. Adding it to the sampled path
    # gives a draw from the mean-corrected Gaussian N(m + Ds, Sigma).
    # -------------------------------------------------------------
    Ds = np.empty_like(za_mu)
    Ds[-1] = Da[-1]

    for t in range(nperiod - 2, -1, -1):
        Ds[t] = Da[t] + A_transpose_all[t].T @ (Ds[t + 1] - F_Da[t])

    z_out = np.empty_like(z)

    for t in range(nperiod):
        z_out[t] = state_vector_mu_transform(z_mu[t] + Ds[t], config.xprior, config.bcprior, config.rprior, config.nbasis, config.nbc, config.nr)

    return z_mu, z, state_residuals, z_out