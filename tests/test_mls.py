"""Checks on the MLS step: the season table, the calibration, the skill effect, and parameter recovery."""

import math

import arviz as az
import numpy as np
import pandas as pd
import pytest

from src.mls import (above_average, build_season_model, calibrate, chance_logit, club_players, player_seasons,
                     sample, season_volume, theta_draws)


def test_season_volume_uses_average_shots_per_season():
    # p1 averages (10 + 30) / 2 = 20 shots a season, p2 200, p3 2: logs evenly spaced, so -1.2247, 0, +1.2247.
    seasons = pd.DataFrame({"player_id": ["p1", "p1", "p2", "p3"], "shots": [10, 30, 200, 2]})
    v = season_volume(seasons, ["p3", "p1", "p2"])
    np.testing.assert_allclose(v, [-math.sqrt(1.5), 0.0, math.sqrt(1.5)], atol=1e-12)


def test_theta_draws_adds_the_volume_term_when_the_fit_has_one():
    # Two draws, two players: theta = sigma * z + gamma * volume, by hand.
    import xarray as xr
    post = xr.Dataset({
        "sigma": (("chain", "draw"), [[0.1, 0.2]]),
        "gamma": (("chain", "draw"), [[0.5, 1.0]]),
        "z": (("chain", "draw", "player"), [[[1.0, -1.0], [2.0, 0.0]]]),
    }, coords={"chain": [0], "draw": [0, 1], "player": ["a", "b"]})
    const = xr.Dataset({"volume": (("player",), [2.0, -1.0])}, coords={"player": ["a", "b"]})
    idata = az.InferenceData(posterior=post, constant_data=const)
    np.testing.assert_allclose(theta_draws(idata, ["a", "b"]),
                               [[0.1 + 1.0, 0.4 + 2.0], [-0.1 - 0.5, 0.0 - 1.0]])


def test_club_players_include_mid_season_movers_and_flag_players_new_to_mls():
    ranked = pd.DataFrame({
        "player_name": ["Veteran", "Arrival", "Mover", "Other"],
        "team": ["Chicago Fire FC", "Chicago Fire FC", "Austin FC / Chicago Fire FC", "Austin FC"],
        "shots": [60, 48, 40, 70], "shots_career": [300, 48, 120, 70]})
    club = club_players(ranked, club="Chicago Fire FC")
    assert club["player_name"].tolist() == ["Veteran", "Arrival", "Mover"]
    # New to MLS: every career shot came this season. "Other" also qualifies but is not at the club.
    assert club["new_to_mls"].tolist() == [False, True, False]


def test_player_seasons_sum_over_teams_and_order_teams_by_shots():
    xg = pd.DataFrame({
        "player_id": ["p1", "p1", "p1", "p2"], "team_id": ["A", "B", "A", "B"],
        "season_name": ["2025", "2025", "2026", "2025"], "general_position": ["ST", "ST", "ST", "W"],
        "minutes_played": [900, 1200, 2000, 300], "shots": [10, 25, 40, 0],
        "goals": [1, 4, 6, 0], "xgoals": [1.5, 3.0, 5.0, 0.0]})
    teams = pd.DataFrame({"team_id": ["A", "B"], "team_name": ["Alpha", "Beta"]})
    players = pd.DataFrame({"player_id": ["p1", "p2"], "player_name": ["One", "Two"]})
    s = player_seasons(xg, players, teams).set_index(["player_id", "season"])
    assert list(s.index) == [("p1", 2025), ("p1", 2026)]  # p2 took no shots
    row = s.loc[("p1", 2025)]
    assert (row["shots"], row["goals"], row["xgoals"], row["minutes"]) == (35, 5, 4.5, 2100)
    assert row["team"] == "Beta / Alpha"                    # most shots first
    assert row["player_name"] == "One"


def test_calibrate_by_hand():
    # Two player-seasons of 50 shots at 10% chances: 10 goals means no shift.
    # 20 goals means each chance must become 20%: alpha = logit(0.2) - logit(0.1) = 0.8109.
    shots, chance = np.array([50, 50]), np.full(2, math.log(0.1 / 0.9))
    assert calibrate(shots, chance, 10) == pytest.approx(0.0, abs=1e-9)
    assert calibrate(shots, chance, 20) == pytest.approx(math.log(0.25) - math.log(1 / 9), abs=1e-9)


def test_chance_logit_is_kept_away_from_zero_and_one():
    s = pd.DataFrame({"xgoals": [0.0, 1.0, 9.9], "shots": [10, 10, 10]})
    p = 1 / (1 + np.exp(-chance_logit(s)))
    np.testing.assert_allclose(p, [0.005, 0.1, 0.95])


def test_above_average_by_hand():
    # 20 shots at 10% chances, theta = log(2) doubles the odds: 1/9 -> 2/9, so q = 2/11.
    # Goals above average = 20 * (2/11 - 1/10) = 1.6364. Theta = 0 gives exactly 0.
    theta = np.array([[math.log(2), 0.0]])
    out = above_average(np.array([20]), np.array([math.log(1 / 9)]), theta)
    assert out[0, 0] == pytest.approx(20 * (2 / 11 - 0.1))
    assert out[0, 1] == 0.0


def test_season_model_recovers_known_values():
    """Simulate player-seasons from known values, fit, and check the truth lies inside the 99% intervals."""
    rng = np.random.default_rng(7)
    n_players, seasons = 300, [2023, 2024, 2025]
    true_alpha, true_sigma = np.array([-0.3, 0.0, 0.2]), 0.3
    true_theta = true_sigma * rng.normal(size=n_players)
    rows = []
    for k in range(n_players):
        for j, season in enumerate(seasons):
            shots = int(rng.integers(20, 80))
            p_bar = rng.uniform(0.06, 0.18)
            q = 1 / (1 + np.exp(-(math.log(p_bar / (1 - p_bar)) + true_alpha[j] + true_theta[k])))
            rows.append({"player_id": f"p{k:03d}", "season": season, "shots": shots,
                         "xgoals": p_bar * shots, "goals": int(rng.binomial(shots, q))})
    data = pd.DataFrame(rows)
    idata = sample(build_season_model(data), draws=500, tune=500, chains=4, seed=11)
    post = idata.posterior

    def inside_99(values, truth):
        low, high = np.quantile(values, [0.005, 0.995])
        return low <= truth <= high

    assert int(idata.sample_stats["diverging"].sum()) == 0
    # sigma is checked against the spread of the 300 skills actually drawn, not the 0.3
    # they were drawn with: the data only contain those players. With this seed they
    # spread 0.277, and 0.3 sat at the very edge of the 99% interval, so the check
    # passed or failed with the sampler's random stream (2 of 5 sampler seeds failed).
    assert inside_99(post["sigma"].values.ravel(), true_theta.std())
    for j, season in enumerate(seasons):
        assert inside_99(post["alpha"].sel(season=season).values.ravel(), true_alpha[j]), season
    theta_mean = theta_draws(idata, [f"p{k:03d}" for k in range(n_players)]).mean(axis=1)
    assert np.corrcoef(theta_mean, true_theta)[0, 1] > 0.4
