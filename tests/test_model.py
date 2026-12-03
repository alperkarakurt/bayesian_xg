"""Checks on the Bayesian model: the xG formula, and recovery of known parameters.

The recovery test samples a real (small) model, so it takes about half a minute.
"""

import math

import numpy as np
import pandas as pd
import pytest

from src.model import build_model, sample, xg_numpy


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
