"""Checks on the back-test: the season split, the three forecasts and the scoring, all by hand."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.backtest import add_forecasts, carry_over, compare, forecast_bins, season_halves


def test_each_league_splits_at_the_midpoint_of_its_own_fixtures():
    con = duckdb.connect()  # in memory
    con.execute("""
        CREATE TABLE matches AS SELECT * FROM (VALUES
            (1, 'A', DATE '2015-08-01'), (2, 'A', DATE '2015-09-01'), (3, 'A', DATE '2016-02-01'),
            (4, 'A', DATE '2016-03-01'), (5, 'B', DATE '2015-08-01'), (6, 'B', DATE '2015-10-01'),
            (7, 'B', DATE '2016-04-01')
        ) AS t(match_id, league, match_date)
    """)
    halves = season_halves(con).set_index("match_id")["half"].to_dict()
    # League A: 4 matches, the first 2 by date. League B: 3 matches, so 1 (3 / 2 = 1.5, rounded down).
    assert halves == {1: "first", 2: "first", 3: "second", 4: "second",
                      5: "first", 6: "second", 7: "second"}


def test_forecasts_by_hand():
    # First half: 3 goals from 2.0 xG on 20 shots, so +5 per 100 shots.
    # Second half: 10 shots worth 1.2 xG, 2 goals; the model forecasts +1 per 100 shots.
    table = pd.DataFrame({"shots_1": [20], "goals_1": [3], "xg_1": [2.0], "raw_per100_1": [5.0],
                          "shots_2": [10], "goals_2": [2], "xg_2": [1.2], "model_per100_2": [1.0]})
    t = add_forecasts(table).iloc[0]
    assert t["actual"] == pytest.approx(0.8)   # 2 goals - 1.2 xG
    assert t["average"] == 0.0
    assert t["raw"] == pytest.approx(0.5)      # 5 per 100 shots x 10 shots
    assert t["model"] == pytest.approx(0.1)    # 1 per 100 shots x 10 shots


def test_compare_mean_squared_errors_by_hand():
    t = pd.DataFrame({"actual": [1.0, -1.0], "average": [0.0, 0.0], "raw": [3.0, 1.0], "model": [0.5, -0.5]})
    scores = compare(t, n_boot=50).set_index("method")
    assert scores.loc["average", "mse"] == pytest.approx(1.0)    # (1 + 1) / 2
    assert scores.loc["raw", "mse"] == pytest.approx(4.0)        # (4 + 4) / 2
    assert scores.loc["model", "mse"] == pytest.approx(0.25)     # (0.25 + 0.25) / 2
    assert scores.loc["raw", "vs_model"] == pytest.approx(3.75)
    assert scores.loc["model", "vs_model"] == 0.0


def test_carry_over_recovers_a_known_share():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    t = pd.DataFrame({"x": x, "y": 0.3 * x, "shots_2": rng.integers(5, 50, size=50)})
    assert carry_over(t, "x", "y") == pytest.approx(0.3)


def test_forecast_bins_pool_records_by_shots():
    # Two groups by past record. Low: records -10 and -2 on 10 and 30 past shots, pooled
    # (-100 - 60) / 40 = -4. High: +4 and +12 on 30 and 10 shots, pooled (120 + 120) / 40 = +6.
    # Forecasts are pooled per 100 future shots: low raw 100 * (-2.4) / 40 = -6, high 100 * 8 / 100 = +8.
    t = pd.DataFrame({"raw_per100_1": [-10.0, -2.0, 4.0, 12.0], "shots_1": [10, 30, 30, 10],
                      "shots_2": [20, 20, 50, 50], "raw": [-2.0, -0.4, 2.0, 6.0],
                      "model": [-0.2, -0.1, 0.3, 0.5], "actual": [1.0, -1.0, 2.0, 0.0]})
    bins = forecast_bins(t, n_bins=2, n_boot=200)
    assert bins["x"].tolist() == pytest.approx([-4.0, 6.0])
    assert bins["raw"].tolist() == pytest.approx([-6.0, 8.0])
    assert bins["model"].tolist() == pytest.approx([-0.75, 0.8])
    assert bins["actual"].tolist() == pytest.approx([0.0, 2.0])
    assert ((bins["low"] <= bins["actual"]) & (bins["actual"] <= bins["high"])).all()
