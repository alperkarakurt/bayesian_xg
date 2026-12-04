"""Checks on the scout-report pieces: the sentences, the number formats, and the per-player estimates."""

import arviz as az
import numpy as np
import pandas as pd
import pytest

from src.report import player_estimates, rank_note, sentences, signed, slug


def test_sentences_better_than_average():
    s = sentences("Ann Example", shots=80, goals=14, expected=9.24, p_better=0.87, est=1.94, low=-0.42, high=4.31)
    assert s == [
        "In 2015/16, Ann Example took 80 non-penalty shots and scored 14.",
        "An average finisher with the same chances would have scored about 9.2.",
        "We're 87% confident Ann Example finishes better than average: our best estimate is +1.9 goals "
        "per 100 shots, and the true figure is likely between -0.4 and +4.3.",
    ]


def test_sentences_flip_to_worse_below_one_half():
    # P(theta > 0) = 0.23, so we are 77% confident the player is worse.
    s = sentences("Bo Example", shots=50, goals=2, expected=6.0, p_better=0.23, est=-1.1, low=-3.6, high=1.2)
    assert s[2].startswith("We're 77% confident Bo Example finishes worse than average")
    assert "better" not in s[2]


def test_sentences_never_claim_certainty_and_use_no_pronouns():
    s = sentences("Cy Example", shots=200, goals=40, expected=20.0, p_better=0.998, est=6.0, low=2.5, high=9.9)
    assert "more than 99% confident" in s[2]
    words = " ".join(s).lower().replace(".", " ").replace(":", " ").replace(",", " ").split()
    assert not {"he", "she", "his", "her", "they", "their"} & set(words)


def test_rank_note_names_the_first_player_out_of_order():
    # Ranked by theta. Cy's per-100 (2.8) beats both players above, because Cy's chances
    # were better: 25.2 / 134 = 0.19 a shot, against 17.5 / 142 = 0.12 and 8.8 / 81 = 0.11.
    top = pd.DataFrame({"player_name": ["Ann", "Bo", "Cy"], "shots": [142, 81, 134],
                        "expected_goals_avg_finisher": [17.5, 8.8, 25.2],
                        "above_per100_mean": [2.6, 2.1, 2.8]})
    note = rank_note(top)
    assert "Cy ranks below Ann and Bo but shows more per 100 shots" in note
    assert "0.19 goals a shot from them (Ann 0.12, Bo 0.11)" in note


def test_rank_note_has_no_example_when_the_column_is_in_order():
    top = pd.DataFrame({"player_name": ["Ann", "Bo"], "shots": [100, 100],
                        "expected_goals_avg_finisher": [10.0, 10.0], "above_per100_mean": [2.0, 1.0]})
    assert "ranks below" not in rank_note(top)


def test_signed_never_prints_minus_zero():
    assert signed(-0.04) == "0.0"
    assert signed(0.04) == "0.0"
    assert signed(-1.26) == "-1.3"
    assert signed(2.0) == "+2.0"


def test_slug_is_plain_ascii():
    assert slug("Edin Džeko") == "edin-dzeko"
    assert slug("Sergio Leonel Agüero del Castillo") == "sergio-leonel-aguero-del-castillo"


def fake_posterior(theta_by_player, intercept, beta, draws=4):
    """A posterior where every draw has the same values, so expected answers can be worked by hand."""
    players = list(theta_by_player)
    return az.from_dict(
        posterior={
            "intercept": np.full((1, draws), intercept),
            "beta": np.tile(np.asarray(beta, float), (1, draws, 1)),
            "theta": np.tile(np.array([theta_by_player[p] for p in players], float), (1, draws, 1)),
        },
        coords={"feature": ["distance"], "player": players},
        dims={"beta": ["feature"], "theta": ["player"]},
    )


def test_player_estimates_by_hand():
    # Player 7: two shots with log-odds -2 and -1 for an average finisher, theta = 0.5.
    # Player 8: theta = 0, so they are exactly average. Player 9 has one shot only.
    shots = pd.DataFrame({
        "player_id": [7, 7, 8, 8, 9],
        "player_name": ["Seven", "Seven", "Eight", "Eight", "Nine"],
        "is_goal": [1, 0, 0, 0, 1],
    })
    X = pd.DataFrame({"distance": [0.0, 1.0, 0.0, 1.0, 0.0]})
    idata = fake_posterior({7: 0.5, 8: 0.0, 9: 1.0}, intercept=-2.0, beta=[1.0])

    est = player_estimates(shots, X, idata, min_shots=2).set_index("player_id")
    assert list(est.index) == [7, 8]  # player 9 is below min_shots; ranked by theta

    sig = lambda e: 1 / (1 + np.exp(-e))  # noqa: E731
    expected_7 = sig(-2.0) + sig(-1.0)                                   # 0.1192 + 0.2689 = 0.3881
    above_7 = 100 * ((sig(-1.5) - sig(-2.0)) + (sig(-0.5) - sig(-1.0))) / 2
    assert est.loc[7, "expected_goals_avg_finisher"] == pytest.approx(expected_7)
    assert est.loc[7, "raw_above_per100"] == pytest.approx(100 * (1 - expected_7) / 2)
    assert est.loc[7, "above_per100_mean"] == pytest.approx(above_7)
    assert est.loc[7, "p_better"] == 1.0
    assert est.loc[8, "above_per100_mean"] == pytest.approx(0.0)
    assert est.loc[8, "p_better"] == 0.0
    assert est.loc[7, "rank"] == 1
