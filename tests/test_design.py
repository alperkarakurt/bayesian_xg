"""Checks on the train/test split and the design matrix."""

import numpy as np
import pandas as pd
import pytest

from src.common import DB_PATH, connect, table_exists
from src.design import design_matrix, split_matches


# ---------- split ----------

def test_no_match_in_both_sets_and_every_match_once():
    split = split_matches(range(1, 381))
    assert split["match_id"].is_unique
    assert set(split["match_id"]) == set(range(1, 381))


def test_train_share_is_80_percent_of_matches():
    split = split_matches(range(1, 381))
    assert (split["split"] == "train").sum() == 304  # 0.8 * 380


def test_split_depends_only_on_ids_and_seed():
    a = split_matches([5, 3, 9, 1, 7, 2, 8, 4, 6, 10]).sort_values("match_id").reset_index(drop=True)
    b = split_matches([10, 9, 8, 7, 6, 5, 4, 3, 2, 1]).sort_values("match_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_a_different_seed_gives_a_different_split():
    a = split_matches(range(100), seed=42).set_index("match_id")["split"].sort_index()
    b = split_matches(range(100), seed=7).set_index("match_id")["split"].sort_index()
    assert not a.equals(b)


def test_split_table_has_no_match_in_both_sets():
    if not DB_PATH.exists():
        pytest.skip("data/xg.duckdb is not built yet: run `python -m src.ingest` first")
    con = connect(read_only=True)
    try:
        if not table_exists(con, "split"):
            pytest.skip("split table not built yet: run `python -m src.features` first")
        in_both = con.sql("""
            SELECT count(*) FROM (
                SELECT match_id FROM split GROUP BY match_id HAVING count(DISTINCT split) > 1
            )""").fetchall()[0][0]
        missing = con.sql("SELECT count(*) FROM matches WHERE match_id NOT IN (SELECT match_id FROM split)").fetchall()[0][0]
    finally:
        con.close()
    assert in_both == 0
    assert missing == 0


# ---------- design matrix ----------

def tiny_shots():
    return pd.DataFrame({
        "distance": [10.0, 20.0, 30.0],
        "angle": [40.0, 20.0, 10.0],
        "first_time": [1, 0, 0],
        "under_pressure": [0, 1, 0],
        "is_free_kick": [0, 0, 1],
        "body_part": ["foot", "head", "other"],
        "play_pattern": ["Regular Play", "From Corner", "Regular Play"],
        "assist_type": ["other pass", "cross", "unassisted"],
    })


def test_reference_levels_get_no_column():
    X = design_matrix(tiny_shots(), {"distance": (20.0, 10.0), "angle": (20.0, 10.0)})
    assert "body_part=foot" not in X.columns
    assert "play_pattern=Regular Play" not in X.columns
    assert "assist_type=other pass" not in X.columns
    assert {"body_part=head", "body_part=other", "play_pattern=From Corner",
            "assist_type=cross", "assist_type=unassisted"} <= set(X.columns)


def test_continuous_features_use_the_given_scaling():
    X = design_matrix(tiny_shots(), {"distance": (20.0, 10.0), "angle": (20.0, 10.0)})
    assert X["distance"].tolist() == [-1.0, 0.0, 1.0]
    assert X["angle"].tolist() == [2.0, 0.0, -1.0]


def test_flags_and_one_hot_columns_are_zero_or_one():
    X = design_matrix(tiny_shots(), {"distance": (20.0, 10.0), "angle": (20.0, 10.0)})
    assert X["first_time"].tolist() == [1.0, 0.0, 0.0]
    assert X["body_part=head"].tolist() == [0.0, 1.0, 0.0]
    binary = X.drop(columns=["distance", "angle"])
    assert np.isin(binary.to_numpy(), [0.0, 1.0]).all()
