"""Checks on the ingest step.

The first tests run on hand-made events and need no data. The rest check the
built DuckDB file and are skipped until `python -m src.ingest` has run.
"""

import pytest

from src.common import DB_PATH, EXPECTED_MATCHES, connect
from src.ingest import key_pass_row, player_rows, shot_row


def make_shot_event(**shot_fields):
    """The smallest Shot event shot_row() accepts, with optional shot fields."""
    shot = {
        "statsbomb_xg": 0.1,
        "end_location": [118.0, 38.0],
        "body_part": {"name": "Right Foot"},
        "type": {"name": "Open Play"},
        "technique": {"name": "Normal"},
        "outcome": {"name": "Off T"},
        **shot_fields,
    }
    return {
        "id": "s1", "period": 1, "minute": 10, "second": 5,
        "team": {"name": "Team A"}, "player": {"id": 7, "name": "Player A"},
        "location": [108.0, 40.0], "play_pattern": {"name": "Regular Play"},
        "shot": shot,
    }


# ---------- no data needed ----------

def test_missing_flags_mean_false():
    row = shot_row(make_shot_event(), match_id=1, league="Premier League")
    assert row["first_time"] is False
    assert row["under_pressure"] is False
    assert row["key_pass_id"] is None


def test_end_z_is_none_when_end_location_has_two_values():
    row = shot_row(make_shot_event(), match_id=1, league="Premier League")
    assert (row["end_x"], row["end_y"], row["end_z"]) == (118.0, 38.0, None)


def test_goal_outcome_sets_is_goal():
    event = make_shot_event(outcome={"name": "Goal"}, end_location=[120.0, 39.0, 1.2])
    row = shot_row(event, match_id=1, league="Premier League")
    assert row["is_goal"] is True
    assert row["end_z"] == 1.2


def test_through_ball_found_from_technique_alone():
    event = {"id": "p1", "pass": {"height": {"name": "Ground Pass"},
                                  "technique": {"name": "Through Ball"}}}
    row = key_pass_row(event)
    assert row["is_through_ball"] is True
    assert row["is_cross"] is False and row["is_cutback"] is False


def test_player_rows_keep_the_nickname_or_none():
    lineups = {"1": {"team_name": "A", "lineup": [
        {"player_id": 7, "player_name": "Gareth Frank Bale", "player_nickname": "Gareth Bale"},
        {"player_id": 8, "player_name": "Adil Rami", "player_nickname": None}]}}
    assert player_rows(lineups) == [{"player_id": 7, "player_nickname": "Gareth Bale"},
                                    {"player_id": 8, "player_nickname": None}]


# ---------- checks on the built database ----------

@pytest.fixture(scope="module")
def con():
    if not DB_PATH.exists():
        pytest.skip("data/xg.duckdb is not built yet: run `python -m src.ingest` first")
    con = connect(read_only=True)
    yield con
    con.close()


def test_no_duplicate_shot_ids(con):
    total, distinct = con.sql("SELECT count(*), count(DISTINCT shot_id) FROM shots").fetchall()[0]
    assert total == distinct


def test_every_shot_has_a_location(con):
    missing = con.sql("SELECT count(*) FROM shots WHERE x IS NULL OR y IS NULL").fetchall()[0][0]
    assert missing == 0


def test_every_key_pass_id_has_a_key_pass_row(con):
    orphans = con.sql("""
        SELECT count(*) FROM shots s
        LEFT JOIN key_passes k ON s.key_pass_id = k.pass_id
        WHERE s.key_pass_id IS NOT NULL AND k.pass_id IS NULL
    """).fetchall()[0][0]
    assert orphans == 0


def test_match_count_per_league(con):
    counts = dict(con.sql("SELECT league, count(*) FROM matches GROUP BY league").fetchall())
    for league, n in counts.items():
        assert n == EXPECTED_MATCHES[league], f"{league}: {n} matches, expected {EXPECTED_MATCHES[league]}"


def test_every_shooter_has_exactly_one_players_row(con):
    # One row per player means no player has two different nicknames across matches
    # (a second row would duplicate that player's shots in the features join); no
    # shooter missing means every shot gets a display name.
    total, distinct = con.sql("SELECT count(*), count(DISTINCT player_id) FROM players").fetchall()[0]
    missing = con.sql("""
        SELECT count(DISTINCT s.player_id) FROM shots s
        LEFT JOIN players p USING (player_id) WHERE p.player_id IS NULL
    """).fetchall()[0][0]
    assert total == distinct
    assert missing == 0
