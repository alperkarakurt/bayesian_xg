"""Checks on the feature step. Hand calculations are in NOTES.md (M2)."""

import json
import math

import pandas as pd
import pytest

from src.common import DB_PATH, connect
from src.features import (assist_type, body_part_group, freeze_frame_features, in_shot_cone, merge_rare,
                          shot_angle, shot_distance)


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


# ---------- freeze frame: the shot cone, checked by hand ----------
# Ball at (108, 40), 12 units straight out. The cone narrows from the goal mouth
# (y 36 to 44 at x = 120) to the ball, so at x = 114, halfway, it spans y 38 to 42.

def test_cone_contains_points_on_the_line_to_goal():
    assert in_shot_cone(114, 40, 108, 40)
    assert in_shot_cone(119, 40, 108, 40)


def test_cone_edge_at_halfway_is_two_units_either_side():
    assert in_shot_cone(114, 41.9, 108, 40)
    assert not in_shot_cone(114, 42.1, 108, 40)
    assert in_shot_cone(114, 38.1, 108, 40)
    assert not in_shot_cone(114, 37.9, 108, 40)


def test_cone_excludes_players_behind_the_ball():
    assert not in_shot_cone(106, 40, 108, 40)


def test_cone_from_a_wide_angle():
    # Ball at (114, 30). The line from the ball to the near post (120, 36) passes (117, 33):
    # just inside that line is in the cone, and a point beside the ball is not.
    assert in_shot_cone(117, 33.5, 114, 30)
    assert not in_shot_cone(117, 32.5, 114, 30)
    assert not in_shot_cone(114, 32, 114, 30)


def frame_player(x, y, teammate=False, position="Center Back"):
    return {"location": [x, y], "teammate": teammate, "position": {"name": position}}


def test_freeze_frame_counts_opponents_in_the_cone_and_measures_the_keeper():
    frame = json.dumps([
        frame_player(114, 40),                            # opponent in the cone: counted
        frame_player(112, 40.5),                          # opponent in the cone: counted
        frame_player(114, 45),                            # opponent outside the cone
        frame_player(115, 40, teammate=True),             # teammate in the cone: not a defender
        frame_player(118.5, 40, position="Goalkeeper"),   # keeper: measured, not counted
    ])
    defenders, keeper = freeze_frame_features(frame, 108, 40)
    assert defenders == 2
    assert keeper == pytest.approx(1.5)


def test_freeze_frame_without_a_keeper_gives_nan():
    defenders, keeper = freeze_frame_features(json.dumps([frame_player(114, 40)]), 108, 40)
    assert defenders == 1
    assert math.isnan(keeper)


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
