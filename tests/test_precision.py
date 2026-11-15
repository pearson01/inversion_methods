"""
Tests for the optional float32 observation operator (h_precision, see
inversion_methods/bristau/precision.py).

The default, h_precision = "float64", must leave every result unchanged;
the existing test suite covers that. These tests check the float32 option:

  * H really is stored, whitened and multiplied in float32, with no silent
    conversions back to float64 along the way;
  * the results stay very close to the float64 ones, including when the
    observations carry a large (~1900 ppb) background.
"""

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from inversion_methods.bristau.precision import (
    FLOAT32_FLUSH_TO_ZERO_BELOW,
    check_h_precision,
    observations_minus_reference,
    store_at_h_precision,
)
from inversion_methods.bristau.inversion_bristau import (
    MessyInput,
    augmented_ffbs_mxkf_gibbs_multi_slice,
    bristau_monthly_dictionaries,
)
from inversion_methods.bristau.tau_resid import (
    _subtract_scaled_previous_rows,
    prepare_tau_resid_indexing,
    whiten_observations,
)
from inversion_methods.bristau.bristau_filter_sampler import observation_residuals
from inversion_methods.bristau.run_bristau import convert_to_type, ini_extract_param

TEMPLATE = Path(__file__).resolve().parents[1] / "inversion_methods" / "templates" / "bristau_example.ini"


# ----------------------------------------------------------------------
# A small synthetic inversion with a realistic background
# ----------------------------------------------------------------------

NBASIS, NBC, NXOUT = 8, 4, 2


def _synthetic_messy_input(h_precision, seed=3):
    """
    Three months of 3-hourly observations at two sites. The boundary
    conditions contribute ~1900 ppb and the fluxes ~10 ppb, as for CH4, so
    the background has to cancel accurately. Residuals are AR(1) in time.
    """
    rng = np.random.default_rng(seed)

    hours = np.arange(np.datetime64("2020-01-01T00"), np.datetime64("2020-04-01T00"), np.timedelta64(3, "h"))
    nsite = 2
    Ytime = np.repeat(hours, nsite)
    siteindicator = np.tile(np.arange(nsite), hours.size)
    n = Ytime.size

    Hx = rng.gamma(0.5, 2.0, size=(NBASIS, n))
    # Each observation sees a different mix of the four boundary curtains.
    curtain_mix = rng.dirichlet(np.ones(NBC), size=n).T
    Hbc = 1900.0 * curtain_mix

    x_true = np.exp(rng.normal(0.0, 0.3, NBASIS))
    bc_true = 1.0 + rng.normal(0.0, 0.005, NBC)

    residuals = np.zeros(n)
    for site in range(nsite):
        rows = np.flatnonzero(siteindicator == site)
        noise = rng.normal(0.0, 3.0, rows.size)
        for k in range(1, rows.size):
            noise[k] += 0.5 * noise[k - 1]
        residuals[rows] = noise

    Y = Hx.T @ x_true + Hbc.T @ bc_true + residuals

    return MessyInput(
        start_date="2020-01-01", end_date="2020-04-01",
        Hx=Hx, Y=Y, Ytime=Ytime, sigma_obs=np.full(n, 2.0), siteindicator=siteindicator,
        nxout=NXOUT, Hbc=Hbc, use_bc=True, h_precision=h_precision,
    )


def _synthetic_inversion_input(h_precision, sampled_hyperparameters=False, iterations=12):
    inversion_input = bristau_monthly_dictionaries(_synthetic_messy_input(h_precision))

    if sampled_hyperparameters:
        hyperparameters = dict(sigma_exc="global additive", sigma_qx="inner outer", kappa_x="inner outer", tau_resid="global")
    else:
        # Fixed hyperparameters: the only random draws are the backward
        # sampler's, so two runs with the same seed see the same random
        # numbers and differ only through the precision of H.
        hyperparameters = dict(sigma_exc=3.0, sigma_qx=0.1, kappa_x=0.5, tau_resid=6.0)

    return dataclasses.replace(
        inversion_input,
        nbasis=NBASIS,
        xprior={"pdf": "lognormal", "mu": 0.0, "sigma": 0.5},
        bcprior={"pdf": "normal", "mu": 1.0, "sigma": 0.02},
        rprior={"pdf": "lognormal", "mu": 0.0, "sigma": 0.5},
        sigma2_exc_prior={"pdf": "beta", "shape": 2.0, "scale": 2.0},
        sigma2_qx_prior={"pdf": "inverse gamma", "shape": 2.0, "scale": 0.01},
        sigma_qbc=0.005, sigma_qr=0.1,
        kappa_x_prior={"pdf": "beta", "shape": 2.0, "scale": 2.0},
        tau_resid_prior={"pdf": "beta", "shape": 1.5, "scale": 1.5}, tau_resid_max=50.0,
        iterations=iterations, burn=0, inner_group_id=None, ningroup=None, kappa_r=0.0,
        **hyperparameters,
    )


# ----------------------------------------------------------------------
# The setting itself
# ----------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    ("float64", "float64"),
    ("float32", "float32"),
    (" Float32 ", "float32"),
])
def test_check_h_precision_accepts_both_settings(value, expected):
    assert check_h_precision(value) == expected


@pytest.mark.parametrize("value", ["float16", "single", ""])
def test_check_h_precision_rejects_unknown_settings(value):
    with pytest.raises(ValueError, match="h_precision"):
        check_h_precision(value)


def test_check_h_precision_rejects_non_strings():
    with pytest.raises(TypeError, match="h_precision"):
        check_h_precision(32)


@pytest.mark.parametrize("ini_line, expected", [
    (None, "float64"),
    ('h_precision = "float32"', "float32"),
    ("h_precision = float32", "float32"),
])
def test_h_precision_is_read_from_the_ini_file(tmp_path, ini_line, expected):
    text = TEMPLATE.read_text()
    if ini_line is not None:
        text, n = re.subn(r'(?m)^;h_precision = "float64"$', ini_line, text)
        assert n == 1
    path = tmp_path / "test.ini"
    path.write_text(text)

    params = convert_to_type(ini_extract_param(str(path), print_param=False))

    assert check_h_precision(params.h_precision) == expected


# ----------------------------------------------------------------------
# Storing H
# ----------------------------------------------------------------------

def test_float64_setting_keeps_a_float64_H_as_it_is():
    H = np.random.default_rng(0).normal(size=(5, 3))
    assert store_at_h_precision(H, "float64") is H


def test_float64_setting_converts_any_other_dtype_to_float64():
    H = np.ones((5, 3), dtype=np.float32)
    assert store_at_h_precision(H, "float64").dtype == np.float64


def test_float32_setting_stores_float32_and_flushes_negligible_values_to_zero():
    H = np.array([[1.0, 1e-35], [-1e-40, 2.5]])

    H32 = store_at_h_precision(H, "float32")

    assert H32.dtype == np.float32
    np.testing.assert_array_equal(H32, np.array([[1.0, 0.0], [0.0, 2.5]], dtype=np.float32))
    assert FLOAT32_FLUSH_TO_ZERO_BELOW > np.finfo(np.float32).tiny


@pytest.mark.parametrize("h_precision, dtype", [("float64", np.float64), ("float32", np.float32)])
def test_monthly_dictionaries_store_every_H_at_the_requested_precision(h_precision, dtype):
    inversion_input = bristau_monthly_dictionaries(_synthetic_messy_input(h_precision))

    assert inversion_input.h_precision == h_precision
    for t in range(inversion_input.nperiod):
        assert inversion_input.Hz_dic[t].dtype == dtype
        assert inversion_input.Hx_dic[t].dtype == dtype
        assert inversion_input.Hbc_dic[t].dtype == dtype
        # [Hx, Hbc, Hr] with the two reference-state columns all zero
        assert inversion_input.Hz_dic[t].shape[1] == NBASIS + NBC + 2
        np.testing.assert_array_equal(inversion_input.Hz_dic[t][:, -2:], 0.0)


def test_observations_minus_reference_is_computed_in_float64():
    H32 = np.array([[1900.1, 0.3]], dtype=np.float32)
    z_reference = np.array([1.0, 2.0])

    anomaly = observations_minus_reference({0: np.array([1901.0])}, {0: H32}, z_reference)

    assert anomaly[0].dtype == np.float64
    np.testing.assert_allclose(anomaly[0], 1901.0 - (np.float64(H32[0, 0]) + 2.0 * np.float64(H32[0, 1])), rtol=0, atol=1e-12)


# ----------------------------------------------------------------------
# Whitening
# ----------------------------------------------------------------------

def _indexing_and_whitening(inversion_input, tau=6.0):
    (prev_Y_dic, prev_H_dic, prev_sigma_obs_dic, gap_dic, has_prev_dic, _, _) = prepare_tau_resid_indexing(
        inversion_input.Y_dic, inversion_input.Hz_dic, inversion_input.Ytime_dic,
        inversion_input.siteindicator_dic, inversion_input.sigma_obs_dic, inversion_input.nperiod,
    )
    Y_out, Hz_out, err_var_out = whiten_observations(
        inversion_input.Y_dic, inversion_input.Hz_dic, inversion_input.sigma_obs_dic,
        prev_Y_dic, prev_H_dic, prev_sigma_obs_dic, gap_dic, has_prev_dic,
        sigma2_exc=9.0, tau=tau, nperiod=inversion_input.nperiod,
    )
    return prev_H_dic, Hz_out, err_var_out


def test_whitening_keeps_a_float32_H_in_float32_and_matches_float64():
    prev_H64, Hz_out64, err_var64 = _indexing_and_whitening(bristau_monthly_dictionaries(_synthetic_messy_input("float64")))
    prev_H32, Hz_out32, err_var32 = _indexing_and_whitening(bristau_monthly_dictionaries(_synthetic_messy_input("float32")))

    for t in Hz_out32:
        assert prev_H32[t].dtype == np.float32
        assert Hz_out32[t].dtype == np.float32
        np.testing.assert_allclose(Hz_out32[t], Hz_out64[t], rtol=1e-6, atol=1e-4)
        np.testing.assert_array_equal(err_var32[t], err_var64[t])


def test_subtract_scaled_previous_rows_float32_matches_numpy_bit_for_bit():
    rng = np.random.default_rng(1)
    Hz = rng.normal(size=(50, 7)).astype(np.float32)
    prev_H = rng.normal(size=(50, 7)).astype(np.float32)
    phi_mean = rng.uniform(0.0, 1.0, size=50)
    out = np.empty_like(Hz)

    _subtract_scaled_previous_rows(Hz, prev_H, phi_mean, out)

    expected = (Hz - phi_mean[:, None] * prev_H).astype(np.float32)
    np.testing.assert_array_equal(out, expected)


# ----------------------------------------------------------------------
# Residuals and the full sampler
# ----------------------------------------------------------------------

def test_observation_residuals_with_reference_state_match_float64():
    rng = np.random.default_rng(2)
    H64 = np.hstack([rng.gamma(0.5, 2.0, size=(200, 6)), 1900.0 * rng.dirichlet(np.ones(4), size=200)])
    H32 = store_at_h_precision(H64, "float32")
    z_reference = np.concatenate([np.ones(6), np.ones(4)])
    z = z_reference + rng.normal(0.0, 0.3, size=10) * np.r_[np.ones(6), 0.01 * np.ones(4)]
    Y = H64 @ z + rng.normal(0.0, 3.0, size=200)

    # float64 maths with the same float32-rounded H, so only the arithmetic differs
    expected = Y - H32.astype(np.float64) @ z

    anomaly = observations_minus_reference({0: Y}, {0: H32}, z_reference)[0]
    residuals = observation_residuals(anomaly, H32, z, z_reference)

    assert residuals.dtype == np.float64
    np.testing.assert_allclose(residuals, expected, rtol=0, atol=1e-4)
    # without a reference state it is the plain float64 expression
    np.testing.assert_array_equal(observation_residuals(Y, H64, z), Y - H64 @ z)


def test_gibbs_sampler_float32_matches_float64_closely():
    """
    With fixed hyperparameters and the same seed, both runs see the same
    random numbers, so any difference comes from the precision of H.
    On this problem the float32 samples differ from the float64 ones by
    ~5e-5 posterior sd. Without the reference-state trick (forming
    g = H' R^-1 Y directly in float32) they differ by ~1e-3 sd, which the
    3e-4 threshold below is set to catch.
    """
    outputs64 = augmented_ffbs_mxkf_gibbs_multi_slice(_synthetic_inversion_input("float64"), rng=np.random.default_rng(5), print_chain_progress=False)
    outputs32 = augmented_ffbs_mxkf_gibbs_multi_slice(_synthetic_inversion_input("float32"), rng=np.random.default_rng(5), print_chain_progress=False)

    xtrace64, bctrace64 = outputs64[0], outputs64[1]
    xtrace32, bctrace32 = outputs32[0], outputs32[1]

    assert xtrace32.dtype == np.float64 and bctrace32.dtype == np.float64

    x_difference_in_sd = np.abs(xtrace32 - xtrace64) / xtrace64.std(axis=0)
    bc_difference_in_sd = np.abs(bctrace32 - bctrace64) / bctrace64.std(axis=0)

    assert x_difference_in_sd.max() < 3e-4
    assert bc_difference_in_sd.max() < 3e-4


def test_gibbs_sampler_float32_runs_with_sampled_hyperparameters():
    config = _synthetic_inversion_input("float32", sampled_hyperparameters=True, iterations=8)

    outputs = augmented_ffbs_mxkf_gibbs_multi_slice(config, rng=np.random.default_rng(6), print_chain_progress=False)

    for trace in outputs[:6] + (outputs[8],):
        assert np.all(np.isfinite(trace))
    tau_trace = outputs[8]
    assert np.all(tau_trace > 0)
