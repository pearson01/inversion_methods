# inversion_methods

Novel inverse methods for estimating greenhouse gas emissions from atmospheric observations.
The main method here is BRISTAU, in [inversion_methods/bristau](inversion_methods/bristau). The
`kf`, `mxkf` and `amxkf` folders hold the earlier Kalman filter versions that BRISTAU was built
from.

BRISTAU reads its data through [OpenGHG](https://github.com/openghg/openghg) and uses some of
the data preparation and output code from
[openghg_inversions](https://github.com/openghg/openghg_inversions), so it fits alongside RHIME
and the ini files look much the same.

## Installation

```bash
git clone git@github.com:pearson01/inversion_methods.git
cd inversion_methods
pip install -e ".[test]"
```

You'll need Python >= 3.10 and an OpenGHG object store with your observations, footprints, fluxes
and boundary conditions in it. The tests run with `python -m pytest` from the repo root and take
under a minute.

---

## BRISTAU

BRISTAU is a "top-down" emissions estimation method. It works out how much of a gas (e.g.
methane) is likely being emitted from different regions, using measurements of its concentration
at a set of monitoring sites and a model of how emissions are carried through the atmosphere to
those sites.

### What it's for

We don't observe emissions directly - we observe concentrations in the air. BRISTAU uses Bayesian
statistics to work backwards from those concentrations to the emissions that most likely produced
them, along with an honest estimate of how uncertain that is. You get a full posterior
distribution, not just a single best guess.

The main difference from a "static" inversion like RHIME is that BRISTAU estimates a separate set
of emissions for every month, linked together by a process model. Emissions can change from month
to month, but months with few observations still borrow information from their neighbours. How
much the emissions are allowed to drift, and how quickly they relax back towards a long-term level,
are learnt from the data rather than fixed beforehand.

### How it works

1. **Gather the data.** For a chosen gas, set of sites and date range, BRISTAU pulls in the
   observed concentrations, the footprints (how sensitive each measurement is to emissions from
   each part of the map), boundary conditions (the concentration coming in from outside the
   domain) and a prior flux map, all from OpenGHG. Any of the usual `openghg_inversions` filters
   (e.g. `pblh_inlet_diff`) can be applied, and sites left with no data are dropped.
2. **Simplify the map.** Rather than solving for every grid cell, the domain is split into basis
   functions: patches of the map, plus a few large "outer" regions around the edge, each with a
   single scaling factor on the prior.
3. **Split into months.** The data are divided by calendar month, so each month gets its own
   scaling factors.
4. **Run the filter.** A Kalman-filter-style algorithm steps forward through the months, updating
   its estimate of emissions (and boundary conditions) as each month of observations comes in.
   A second pass then goes backwards and samples a full time history consistent with all of the
   data (forward filter, backward sample, or FFBS). Emissions scaling factors are lognormal, so
   they can't go negative, and the filter handles this properly rather than pretending everything
   is Gaussian.
5. **Learn the uncertainty settings too.** The model-data mismatch, how much emissions drift from
   month to month, how persistent they are and how correlated the residuals are in time are all
   estimated alongside the emissions, using a Gibbs sampler that cycles through each unknown in
   turn.
6. **Summarise the results.** The samples are turned into posterior estimates (with credible
   intervals) for each basis function, each country and the boundary conditions, and saved to a
   NetCDF file in the same layout as RHIME output.

### Running it

BRISTAU is run from the command line via
[run_bristau.py](inversion_methods/bristau/run_bristau.py) with an ini file:

```bash
python -m inversion_methods.bristau.run_bristau <start_date> <end_date> -c path/to/config.ini
```

`start_date`/`end_date` can be left out if they're in the ini file. Any other setting can be
overridden from the command line with `--kwargs '{"iterations": 5000, "nchain": 4}'`, and
`--output-path` changes where the results go. A copy of the ini file (with any overrides) is
written next to the output.

There's an example ini file in
[inversion_methods/templates/bristau_example.ini](inversion_methods/templates/bristau_example.ini)
with every option described. The required sections are the same as for RHIME (measurements,
stores, priors, basis functions, output). The BRISTAU-specific ones are summarised below.

#### Priors (`[BRISTAU.PDF]`)

| Setting | What it is |
| --- | --- |
| `xprior` | Prior on the basis-function scaling factors in the first month. Usually `{"pdf": "lognormal", "median": 1, "stdev": 1}`. |
| `bcprior` | Prior on the boundary-condition scaling factors, e.g. `{"pdf": "normal", "mu": 1, "sigma": 0.05}`. |
| `rprior` | Prior on the reference states the scaling factors relax towards (see below). |
| `sigma2_qx_prior` | Inverse-gamma prior on the month-to-month process-noise variance. |
| `kappa_x_prior` | Beta prior on the persistence parameter(s). |
| `sigma2_exc_prior` | Prior on the excess model-data mismatch variance. The `shape`/`scale` are used as the two parameters of a Beta prior on `sigma2_exc / sigma_exc_max**2`, whatever `pdf` says. |
| `tau_resid_prior` | Beta prior on `tau_resid / tau_resid_max`. Needed whenever `tau_resid = "global"`. |

#### Hyperparameters (`[BRISTAU.HYPERPARAMETER_OPTIONS]`)

Each of these can be a fixed number or a string saying how to estimate it.

| Setting | Options | Default |
| --- | --- | --- |
| `nxout` | Number of outer-region basis functions (`None` for no outer regions). | `6` |
| `sigma_qx` | `"global"`, `"inner outer"`, `"inner outer country"` or a fixed value. Log-space sd of the month-to-month process noise. | `"inner outer"` |
| `sigma_qx_max` | Upper bound on sampled `sigma_qx`, or `None` for no bound. | `0.5` |
| `min_group_size` | With `"inner outer country"`, countries with fewer basis functions than this are lumped into an "other" group. | `15` |
| `kappa_x` | `"global"`, `"inner outer"` or a fixed value in [0, 1]. `1` is a random walk, `0` means each month only depends on the reference state. | `0.0` |
| `kappa_x_minfold` | Minimum number of e-folds over the inversion, giving `kappa_max = 1 - minfold/nperiod`. `"annual"` gives one e-fold per year. `None` for no bound. | `1` |
| `joint_kappa_sigma_qx` | Draw `kappa_x` and `sigma_qx` jointly (see below). | `True` |
| `kappa_r` | Persistence of the reference states (`None` for a random walk). | `0.0` |
| `sigma_qbc`, `sigma_qr` | Fixed process-noise sds for the boundary conditions and the reference states. | required |
| `sigma_exc` | `"global additive"`, a fixed value, or `None` for no excess error. | `"global additive"` |
| `sigma_exc_max` | Upper bound on `sigma_exc` (same units as the obs). | `100` |
| `tau_resid` | `"global"` or a fixed value in hours. `0` switches off residual correlation. | `0.0` |
| `tau_resid_max` | Upper bound on `tau_resid` (hours). | `200` |

#### Sampler and numerics (`[BRISTAU.OPTIONS]`)

| Setting | What it does | Default |
| --- | --- | --- |
| `iterations` | Number of Gibbs iterations. | `2500` |
| `burn` | Iterations thrown away as burn-in. If unset, 500 when `iterations > 1000`, otherwise 20%. | `None` |
| `mean_correction` | Apply the post-hoc Laplace mean correction to the reported fluxes (see below). | `False` |
| `h_precision` | `"float64"` or `"float32"` storage for the observation operator. | `"float64"` |
| `analysis_form` | `"information"` or `"woodbury"` form of the Kalman update. | `"information"` |
| `gn_stopping_rule`, `gn_tol`, `gn_max_inner_iters` | Gauss-Newton stopping rule (`"cost"` or `"step"`), its tolerance and the max iterations per month. | `"cost"`, `0.1`, `10` |
| `warm_start` | Start each Gauss-Newton solve from the last iteration's answer rather than the forecast. | `False` |

#### Multiple chains (`[BRISTAU.CONVERGENCE]`)

| Setting | What it does | Default |
| --- | --- | --- |
| `nchain` | Number of independent chains, run in parallel in separate processes. | `1` |
| `chain_seed` | Fixes every random draw so the run can be reproduced exactly. | `None` |
| `rhat_threshold` | Chains fail the check if the worst R-hat is at or above this. | `1.01` |
| `require_convergence` | `True` stops the run (no output) if the chains disagree. `False` just warns. | `False` |
| `save_chain_traces` | Also save every chain's country-total and hyperparameter traces, so R-hat/ESS can be worked out afterwards. | `False` |

Only one chain's full output is kept. The others are used for the R-hat check on the
hyperparameters and the mean scaling factor, then thrown away. Each chain starts its
hyperparameters at a different quantile of their priors (spread over the 5th-95th percentiles), so
no chain starts with everything low or everything high.

Running `nchain` chains needs `nchain` times the CPUs to keep the same wall-clock time. Each chain
uses `OMP_NUM_THREADS` BLAS threads (and numba is capped to match), so set it to roughly your CPUs
divided by `nchain`, e.g. `nchain = 4` on 8 CPUs with `OMP_NUM_THREADS=2`.

### Output

The output NetCDF follows the RHIME layout (`flux`, `scaling`, `countrymedian`, `country68`,
`country95`, `Ymod`, `Yapriori`, ...), but with a `period` dimension for each month. It also
includes:

- `xtrace`, `bctrace`, `rtrace`: the retained samples of the scaling factors, boundary conditions
  and reference states.
- `var_exc_trace`, `sigma2_qx_trace`, `kappa_x_trace`, `tau_trace`: hyperparameter traces.
- `gn_steps_trace`, `gn_decrease_trace`: how many Gauss-Newton iterations each month took, and how
  close to converged it was.
- With `mean_correction = True`: the uncorrected `xtrace_uncorrected`, `country*_uncorrected`
  etc., so you can see how big the correction was.
- With `nchain > 1`: the convergence result as attributes (`nchain_worst_rhat`,
  `nchain_converged`, ...), and per-chain traces if `save_chain_traces = True`.

Credible intervals are highest-density intervals, not percentiles.

---

## Technical summary

The core sampler is `augmented_ffbs_mxkf_gibbs_multi_slice` in
[inversion_bristau.py](inversion_methods/bristau/inversion_bristau.py). Each iteration it runs an
FFBS sweep over the monthly states, then updates the hyperparameters conditional on the sampled
path.

### State and transformation

For each calendar month `t` the augmented state is

```
z_t = [x_out_t, x_in_t, x_bc_t, r_out_t, r_in_t]
```

where `x_out`/`x_in` are the outer/inner basis-function scaling factors (`nxout` outer,
`nbasis - nxout` inner), `x_bc` are the optional boundary-condition scaling factors, and
`r_out`/`r_in` are scalar reference states that the scaling factors relax towards. Lognormal
blocks are handled by working in log space ("optimisation space"), via `state_vector_mu_transform`
and `build_Wb` in
[lognormal_transformations.py](inversion_methods/manipulation/lognormal_transformations.py). This
is what makes it a mixed Gaussian/lognormal Kalman filter rather than a standard linear one.

### Forecast model

`augmented_forecast_model` in
[bristau_filter_sampler.py](inversion_methods/bristau/bristau_filter_sampler.py) is an AR(1)-style
relaxation in log space:

```
x_out(t+1) = kappa_out * x_out(t) + (1 - kappa_out) * r_out(t)
x_in(t+1)  = kappa_in  * x_in(t)  + (1 - kappa_in)  * r_in(t)
r(t+1)     = kappa_r   * r(t)     + (1 - kappa_r)   * rprior
```

`x_bc` is a random walk. `kappa_x` controls how strongly each month is pulled back towards the
reference state, and `kappa_r` how persistent the reference state itself is. Process noise is added
through a diagonal `Q_aug` built from `sigma2_qx` (basis functions), `sigma_qbc` (boundary
conditions) and `sigma_qr` (reference states).

### Forward filter

`iterative_augmented_mxkf` steps forward through the months. Because the lognormal transform makes
the observation operator nonlinear in optimisation space, `iterative_analysis_update` finds each
month's analysis by minimising

```
J(u) = (u - zf)' Pf^-1 (u - zf) + (Y - H z(u))' R^-1 (Y - H z(u))
```

with Gauss-Newton. A step is only accepted if it lowers `J`. From the second iteration a
first-order Anderson-accelerated step is tried first, then a backtracked Gauss-Newton step. By
default (`gn_stopping_rule = "cost"`) it stops once one more step would lower `J` by less than
`gn_tol = 0.1`, i.e. any linear combination of the state is within about 0.3 posterior sds of the
optimum. Each solve starts from the forecast, so the answer doesn't depend on the previous
iteration.

The observation operator is reduced up front to a per-month `nz x nz` Gram matrix
`G = H' R^-1 H` and vector `g = H' R^-1 Y`, so everything inside the Gauss-Newton loop scales with
the (small) state dimension rather than the number of observations. The gain and analysis
covariance are then worked out in one of two algebraically identical forms
([matrix_identities.py](inversion_methods/manipulation/matrix_identities.py)):

- `"information"` (default): factorises the posterior precision `Pf^-1 + W G W` directly. Usually
  the faster option.
- `"woodbury"`: factorises `I + L' W G W L` with `Pf = L L'`. More robust if the forecast
  covariance gets badly conditioned.

### Correlated residuals (`tau_resid`)

Transport error at a site is correlated over hours to days, so hourly observations from the same
site aren't independent. With `tau_resid > 0` (or `"global"`), same-site residuals within a month
are modelled as an AR(1)/Ornstein-Uhlenbeck process with correlation `exp(-gap / tau)`. Since this
has a tridiagonal precision matrix, it can be removed with a cheap one-off decorrelation of `Y` and
`H` each iteration ([tau_resid.py](inversion_methods/bristau/tau_resid.py)), and the rest of the
filter is unchanged. The first observation at each site in each month is conditioned on rather
than modelled, so every term in the likelihood only involves one month's state. The whitening runs
in parallel with numba.

### Backward sampling and the mean correction

`augmented_backward_sampler` draws a full trajectory of `z_t` for every month from the Gaussian
(optimisation-space) approximation, using the standard Rauch-Tung-Striebel recursion backwards from
the last filtered month.

That Gaussian is centred on the mode. For lognormal states seen through a linear observation
operator the posterior is skewed, so the mean sits below the mode and taking the mode as the mean
biases the fluxes (and country totals) high. With `mean_correction = True` each sampled path is
shifted by the third-order Laplace correction of the whole path,
`Delta = 0.5 * Sigma @ c`, worked out with one extra forward and backward linear pass rather than
by forming `Sigma`. The correction is post hoc: the hyperparameter updates still use the
uncorrected path, so it can't feed back into `sigma_qx`, `kappa_x`, `sigma_exc` or `tau_resid`
(updating `sigma_qx` from corrected paths biases it upwards and can run away). Both versions are
saved.

### Hyperparameter updates

After each FFBS sweep the hyperparameters are resampled given the new path:

- `sigma2_exc` ([sigma_exc.py](inversion_methods/bristau/sigma_exc.py)): the excess model-data
  mismatch variance on top of the stated obs uncertainty, so the likelihood variance is
  `sigma_obs**2 + sigma2_exc`. It's mostly forward-model error (transport, representation,
  aggregation, boundary conditions) but also soaks up any measurement error missing from
  `sigma_obs`. Slice sampled under a scaled Beta prior, using the same AR(1) likelihood as the
  whitening when `tau_resid` is on.
- `tau_resid` ([tau_resid.py](inversion_methods/bristau/tau_resid.py)): the residual correlation
  length, slice sampled under a scaled Beta prior.
- `kappa_x` and `sigma2_qx` ([kappa_x.py](inversion_methods/bristau/kappa_x.py),
  [siqma_qx.py](inversion_methods/bristau/siqma_qx.py)): with `joint_kappa_sigma_qx = True`,
  `kappa_x` is slice sampled from its marginal with `sigma2_qx` integrated out, then `sigma2_qx` is
  drawn from its (truncated) inverse-gamma conditional given the new `kappa_x`. Together that's a
  joint draw from `p(kappa_x, sigma2_qx | x, r)`. Set it to `False` to go back to alternating
  between the two conditionals.
  `sigma2_qx` can be one global value, separate inner/outer values, or the outer value plus one per
  inner country group (built from the country mask by `sigma_qx_groups`). `kappa_x` is bounded
  above by `kappa_max(nperiod, kappa_x_minfold)` to stop it turning into a random walk over short
  inversions.

Any of these can be fixed instead, in which case it's just skipped.

### Reduced precision (`h_precision`)

On big runs `H` is by far the largest array, and the whitening and Gram products made from it are
the most expensive steps of each iteration. `h_precision = "float32"` stores `H` and its whitened
copy in single precision ([precision.py](inversion_methods/bristau/precision.py)). This halves the
memory of every copy of `H`, makes those two steps 2-3x faster, and gives about 1.7-1.8x per
iteration overall on large runs. To avoid losing digits to the ~2000 ppb background, the filter works
with `Y - H z_ref` (the departure from the prior median state, formed in float64) and adds the
reference part back exactly. `G` and `g` go straight back to float64, so the filter, sampler and
hyperparameter updates are all double precision. In tests the samples moved by at most ~2e-4
posterior sds.

### Post-processing

`bristau_postprocessouts` turns the retained traces into posterior summaries per basis function,
per country (scaled by `country_unit_prefix`) and for the boundary conditions, and writes them out
using the `openghg_inversions` output tools.
