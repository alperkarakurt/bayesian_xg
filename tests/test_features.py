"""Checks on the feature step. Hand calculations are in NOTES.md (M2)."""

import math

import pandas as pd
import pytest

from src.common import DB_PATH, connect
from src.features import assist_type, body_part_group, merge_rare, shot_angle, shot_distance


# ---------- geometry: three hand-checked locations ----------

def test_angle_central_12_units_out():
    # Posts are 4 units either side of the centre line, so each half-angle is atan(4/12).
    expected = 2 * math.degrees(math.atan(4 / 12))
    assert shot_angle(108, 40) == pytest.approx(expected)
    assert shot_angle(108, 40) == pytest.approx(36.87, abs=0.01)


def test_angle_off_to_one_side():
    # From (114, 30) the far post (y = 44) is 14 across and 6 forward, the near
    # post (y = 36) is 6 across and 6 forward. The angle is the difference.
    expected = math.degrees(math.atan(14 / 6) - math.atan(6 / 6))
    assert shot_angle(114, 30) == pytest.approx(expected)
    assert shot_angle(114, 30) == pytest.approx(21.80, abs=0.01)


def test_angle_on_goal_line_wide_of_post_is_zero():
    # Both posts lie straight ahead along the goal line: no goal mouth visible.
    assert shot_angle(120, 30) == pytest.approx(0.0)


def test_angle_is_symmetric_about_the_centre_line():
    assert shot_angle(110, 33) == pytest.approx(shot_angle(110, 47))


def test_distance_to_goal_centre():
    # A 3-4-5 triangle: 6 forward and 8 across from (120, 40).
    assert shot_distance(114, 32) == pytest.approx(10.0)


# ---------- categories ----------

def test_body_part_groups():
    assert body_part_group("Left Foot") == "foot"
    assert body_part_group("Right Foot") == "foot"
    assert body_part_group("Head") == "head"
    assert body_part_group("Other") == "other"


def test_assist_type_unassisted_when_no_key_pass():
    assert assist_type(False, False, False, False) == "unassisted"


def test_assist_type_other_pass_when_no_flag_is_set():
    assert assist_type(True, False, False, False) == "other pass"


def test_assist_type_single_flags():
    assert assist_type(True, True, False, False) == "cross"
    assert assist_type(True, False, True, False) == "through ball"
    assert assist_type(True, False, False, True) == "cutback"


def test_assist_type_precedence_when_a_pass_has_two_flags():
    # Real combinations in the data: cross + cutback, and cross + through ball.
    assert assist_type(True, True, False, True) == "cutback"
    assert assist_type(True, True, True, False) == "through ball"


# ---------- the built features table ----------

def test_features_hold_every_non_penalty_shot_once():
    if not DB_PATH.exists():
        pytest.skip("data/xg.duckdb is not built yet: run `python -m src.ingest` first")
    con = connect(read_only=True)
    try:
        tables = {t for (t,) in con.sql("SHOW TABLES").fetchall()}
        if "features" not in tables:
            pytest.skip("features table not built yet: run `python -m src.features` first")
        n_features, n_distinct = con.sql("SELECT count(*), count(DISTINCT shot_id) FROM features").fetchall()[0]
        n_non_penalty = con.sql("SELECT count(*) FROM shots WHERE shot_type <> 'Penalty'").fetchall()[0][0]
    finally:
        con.close()
    assert n_features == n_distinct == n_non_penalty


def test_every_shot_team_is_one_of_its_match_teams():
    # Catches clubs named differently in the event data and the match list.
    if not DB_PATH.exists():
        pytest.skip("data/xg.duckdb is not built yet: run `python -m src.ingest` first")
    con = connect(read_only=True)
    try:
        tables = {t for (t,) in con.sql("SHOW TABLES").fetchall()}
        if "features" not in tables:
            pytest.skip("features table not built yet: run `python -m src.features` first")
        mismatched = con.sql("""
            SELECT DISTINCT f.team FROM features f JOIN matches m USING (match_id)
            WHERE f.team NOT IN (m.home_team, m.away_team)
        """).fetchall()
    finally:
        con.close()
    assert mismatched == []


def test_rare_labels_are_folded_into_the_given_label():
    labels = pd.Series(["Regular Play"] * 5 + ["From Corner"] * 3 + ["Other"])
    merged = merge_rare(labels, min_count=3, into="Regular Play")
    assert merged.value_counts().to_dict() == {"Regular Play": 6, "From Corner": 3}
