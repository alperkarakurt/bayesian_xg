"""Checks on the Bayesian model: the xG formula, and recovery of known parameters.

The recovery test samples a real (small) model, so it takes about half a minute.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.model import build_model, player_volume, sample, xg_numpy


def test_xg_numpy_by_hand():
    # eta = -2 + 0.5 * 1 + (-1) * 0.4 = -1.9, and p = 1 / (1 + e^1.9) = 1 / 7.6859 = 0.1301
    p = xg_numpy(np.array([[1.0, 0.4]]), intercept=-2.0, beta=np.array([0.5, -1.0]))
    assert p[0] == pytest.approx(1 / (1 + math.exp(1.9)))
    assert p[0] == pytest.approx(0.1301, abs=1e-4)


def test_xg_numpy_handles_many_draws_at_once():
    # 2 shots x 3 posterior draws: column d must equal the single-draw answer for draw d.
    X = np.array([[1.0, 0.0], [0.0, 2.0]])
    intercepts = np.array([-2.0, -1.0, -3.0])
    betas = np.array([[0.5, 0.1, 0.3], [-0.2, 0.4, 0.0]])
    many = xg_numpy(X, intercepts, betas)
    for d in range(3):
        np.testing.assert_allclose(many[:, d], xg_numpy(X, intercepts[d], betas[:, d]))


def test_jensen_mean_of_p_differs_from_p_at_mean():
    # Two equally likely log-odds, -3 and -1: the average of the two probabilities
    # is not the probability at the average log-odds of -2.
    p_each = xg_numpy(np.zeros((1, 1)), np.array([-3.0, -1.0]), np.zeros((1, 2)))
    mean_of_p = p_each.mean()
    p_at_mean = xg_numpy(np.zeros((1, 1)), -2.0, np.zeros(1))[0]
    assert mean_of_p > p_at_mean  # sigmoid is convex below 0.5


def test_recovers_known_parameters():
    """Simulate shots from known values, fit, and check the truth lies inside the 99% intervals."""
    rng = np.random.default_rng(1)
    n_players, shots_each = 200, 40
    true_intercept, true_beta, true_sigma = -2.3, np.array([-0.9, 0.5, 1.0]), 0.5

    player_idx = np.repeat(np.arange(n_players), shots_each)
    X = pd.DataFrame({
        "distance": rng.normal(size=len(player_idx)),
        "angle": rng.normal(size=len(player_idx)),
        "through_ball": rng.binomial(1, 0.2, size=len(player_idx)).astype(float),
    })
    true_theta = true_sigma * rng.normal(size=n_players)
    eta = true_intercept + X.to_numpy() @ true_beta + true_theta[player_idx]
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))

    model = build_model(X, y, player_idx, player_ids=np.arange(n_players))
    idata = sample(model, draws=500, tune=500, chains=4, seed=3)
    post = idata.posterior

    def inside_99(values, truth):
        low, high = np.quantile(values, [0.005, 0.995])
        return low <= truth <= high

    assert int(idata.sample_stats["diverging"].sum()) == 0
    assert inside_99(post["intercept"].values.ravel(), true_intercept)
    for k, feature in enumerate(X.columns):
        assert inside_99(post["beta"].sel(feature=feature).values.ravel(), true_beta[k]), feature
    assert inside_99(post["sigma"].values.ravel(), true_sigma)

    # Player skills: with about 4 goals per player each estimate is noisy, but
    # the posterior means should still track the true values.
    theta_mean = post["theta"].mean(("chain", "draw")).values
    assert np.corrcoef(theta_mean, true_theta)[0, 1] > 0.4


def test_player_volume_is_standardised_log_shots():
    # log(10), log(100), log(1000) are evenly spaced, so they standardise to -1.2247, 0, +1.2247
    # (the population SD of -1, 0, 1 is sqrt(2/3)).
    v = player_volume([10, 100, 1000])
    np.testing.assert_allclose(v, [-math.sqrt(1.5), 0.0, math.sqrt(1.5)], atol=1e-12)


def test_volume_prior_recovers_known_gamma():
    """Skill rises with volume by a known gamma; the fit should find it.

    gamma is checked against the slope of the simulated skills on volume, the value
    these 200 players actually carry (as the MLS test does for sigma).
    """
    rng = np.random.default_rng(5)
    n_players, true_gamma, true_sigma, true_intercept = 200, 0.3, 0.2, -2.3
    shots_each = rng.integers(10, 70, size=n_players)
    volume = player_volume(shots_each)
    true_theta = true_gamma * volume + true_sigma * rng.normal(size=n_players)
    player_idx = np.repeat(np.arange(n_players), shots_each)
    X = pd.DataFrame({"distance": rng.normal(size=len(player_idx))})
    eta = true_intercept - 0.9 * X["distance"].to_numpy() + true_theta[player_idx]
    y = rng.binomial(1, 1 / (1 + np.exp(-eta)))

    idata = sample(build_model(X, y, player_idx, np.arange(n_players), volume), draws=500, tune=500, chains=4, seed=3)
    gamma = idata.posterior["gamma"].values.ravel()
    realised = np.polyfit(volume, true_theta, 1)[0]
    low, high = np.quantile(gamma, [0.005, 0.995])
    assert int(idata.sample_stats["diverging"].sum()) == 0
    assert low <= realised <= high
    assert low > 0  # the data are strong enough to show skill rises with volume
