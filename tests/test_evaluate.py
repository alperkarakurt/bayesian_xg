"""Checks on the evaluation metrics, against hand calculations."""

import math

import numpy as np
import pytest

from src.evaluate import brier_score, calibration_bins, log_loss


def test_log_loss_by_hand():
    # A goal and a miss, both predicted at 0.2:
    # goal costs -log(0.2) = 1.6094, miss costs -log(0.8) = 0.2231; mean = 0.9163.
    expected = (-math.log(0.2) - math.log(0.8)) / 2
    assert log_loss(np.array([1, 0]), np.array([0.2, 0.2])) == pytest.approx(expected)


def test_brier_score_by_hand():
    # (0.2 - 1)^2 = 0.64 for the goal, (0.2 - 0)^2 = 0.04 for the miss; mean = 0.34.
    assert brier_score(np.array([1, 0]), np.array([0.2, 0.2])) == pytest.approx(0.34)


def test_calibration_bins_have_equal_counts():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.5, size=1000)
    y = rng.binomial(1, p)
    bins = calibration_bins(y, p, n_bins=10)
    assert bins["shots"].tolist() == [100] * 10
    assert bins["predicted"].is_monotonic_increasing
