"""Download StatsBomb 2015/16 matches, events and lineups, cache them, and load DuckDB.

Usage:
    python -m src.ingest                  download and load the Premier League
    python -m src.ingest --leagues all    download and load all four leagues
    python -m src.ingest --summary        only print shots and goals per league

The tables always hold exactly the leagues named in the last load. Files
already in data/raw/ are not downloaded again, so an interrupted run resumes.
Lineups are cached in data/raw/lineups/; they are only used for players'
common names (the event data gives full legal names).
"""

import argparse
import gzip
import json
import os
import warnings

import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

from src.common import DB_PATH, LEAGUES, RAW_DIR, connect

# statsbombpy warns on every call that no API key is set. Open data needs none.
warnings.filterwarnings("ignore", category=NoAuthWarning)


# ---------- download and cache ----------

def fetch_matches(league_key):
    """The StatsBomb match list for one league, with the columns we keep."""
    league, competition_id, season_id = LEAGUES[league_key]
    m = sb.matches(competition_id=competition_id, season_id=season_id)
    m = m[["match_id", "match_date", "home_team", "away_team", "home_score", "away_score"]]
    return m.assign(league=league)


def cache_path(match_id):
    return RAW_DIR / f"{match_id}.json.gz"


def download_events(match_id):
    """Cache one match's events as gzipped JSON. Returns False if already cached."""
    path = cache_path(match_id)
    if path.exists():
        return False
    events = sb.events(match_id=match_id, fmt="dict")
    # Write to a temp name, then rename. A crash mid-write leaves only the
    # .tmp file behind, so a half-written file can never pass as cached.
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(events, f)
    os.replace(tmp, path)
    return True


def load_events(match_id):
    """A cached match as a dict of event id -> event."""
    with gzip.open(cache_path(match_id), "rt", encoding="utf-8") as f:
        return json.load(f)


def lineup_cache_path(match_id):
    return RAW_DIR / "lineups" / f"{match_id}.json.gz"


def download_lineups(match_id):
    """Cache one match's lineups as gzipped JSON. Returns False if already cached."""
    path = lineup_cache_path(match_id)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    lineups = sb.lineups(match_id=match_id, fmt="dict")
    tmp = path.with_suffix(".tmp")  # same temp-then-rename guard as the events
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(lineups, f)
    os.replace(tmp, path)
    return True


def load_lineups(match_id):
    """A cached match's lineups: team id -> {team_name, lineup: [players]}."""
    with gzip.open(lineup_cache_path(match_id), "rt", encoding="utf-8") as f:
        return json.load(f)


# ---------- flatten events into rows ----------

def shot_row(event, match_id, league):
    """Flatten one Shot event into a row of the shots table."""
    shot = event["shot"]
    # Missing location is kept as NULL so the tests can catch it.
    x, y = event.get("location") or (None, None)
    # end_location is [x, y, z] when the shot reached the goal line, else [x, y].
    end_x, end_y, end_z = (shot["end_location"] + [None])[:3]
    return {
        "shot_id": event["id"],
        "match_id": match_id,
        "league": league,
        "team": event["team"]["name"],
        "player_id": event["player"]["id"],
        "player_name": event["player"]["name"],
        "period": event["period"],
        "minute": event["minute"],
        "second": event["second"],
        "x": x,
        "y": y,
        "end_x": end_x,
        "end_y": end_y,
        "end_z": end_z,
        "statsbomb_xg": shot["statsbomb_xg"],
        "body_part": shot["body_part"]["name"],
        "shot_type": shot["type"]["name"],
        "technique": shot["technique"]["name"],
        # StatsBomb writes these two flags only when they are true.
        "first_time": shot.get("first_time", False),
        "under_pressure": event.get("under_pressure", False),
        "outcome": shot["outcome"]["name"],
        "is_goal": shot["outcome"]["name"] == "Goal",
        "key_pass_id": shot.get("key_pass_id"),
        "play_pattern": event["play_pattern"]["name"],
        # Kept as JSON text for the freeze-frame stretch milestone (M7).
        "freeze_frame": json.dumps(shot["freeze_frame"]) if "freeze_frame" in shot else None,
    }


def key_pass_row(event):
    """Flatten the pass that set up a shot into a row of the key_passes table."""
    p = event["pass"]
    # Column names carry an is_ prefix because CROSS is a reserved word in SQL.
    return {
        "pass_id": event["id"],
        "is_cross": p.get("cross", False),
        # StatsBomb records a through ball in two places, a flag and a pass
        # technique. Checking both means neither can be missed.
        "is_through_ball": p.get("through_ball", False)
        or p.get("technique", {}).get("name") == "Through Ball",
        "is_cutback": p.get("cut_back", False),
        "height": p["height"]["name"],
    }


def player_rows(lineups):
    """One row per player in a match's lineups: id and common name (None if there is none).

    StatsBomb's events name players in full ("Sergio Leonel Agüero del Castillo"). The
    lineups add player_nickname, the name fans use ("Sergio Agüero"), or null when the
    full name is the one fans use. The lineups' full names are not kept: for some
    players they differ from match to match ("N'Golo Kanté" and "N''Golo Kanté"), and
    the shots table already has the event data's full name.
    """
    return [{"player_id": p["player_id"], "player_nickname": p.get("player_nickname")}
            for team in lineups.values() for p in team["lineup"]]


def match_rows(match_id, league):
    """Shot rows and key-pass rows for one cached match."""
    events = load_events(match_id)
    shots, key_passes = [], []
    for event in events.values():
        if event["type"]["name"] != "Shot":
            continue
        shots.append(shot_row(event, match_id, league))
        key_pass_id = event["shot"].get("key_pass_id")
        if key_pass_id is not None:
            key_passes.append(key_pass_row(events[key_pass_id]))
    return shots, key_passes


# ---------- load DuckDB ----------

def load_tables(matches):
    """Rebuild the matches, shots, key_passes and players tables from the cache."""
    shots, key_passes, players = [], [], []
    for match_id, league in zip(matches["match_id"], matches["league"]):
        s, k = match_rows(match_id, league)
        shots += s
        key_passes += k
        players += player_rows(load_lineups(match_id))

    con = connect()
    con.register("matches_df", matches)
    con.register("shots_df", pd.DataFrame(shots))
    con.register("key_passes_df", pd.DataFrame(key_passes))
    con.register("players_df", pd.DataFrame(players))
    con.execute("""
        CREATE OR REPLACE TABLE matches AS
        SELECT match_id, league, CAST(match_date AS DATE) AS match_date,
               home_team, away_team, home_score, away_score
        FROM matches_df
        ORDER BY match_date, match_id
    """)
    con.execute("""
        CREATE OR REPLACE TABLE shots AS
        SELECT * FROM shots_df
        ORDER BY match_id, period, minute, second
    """)
    # DISTINCT guards against one pass being listed as the key pass of two shots.
    con.execute("CREATE OR REPLACE TABLE key_passes AS SELECT DISTINCT * FROM key_passes_df")
    # A player appears once per match played. tests/test_ingest.py checks that
    # DISTINCT leaves one row per player, i.e. no player has two different nicknames.
    con.execute("CREATE OR REPLACE TABLE players AS SELECT DISTINCT * FROM players_df ORDER BY player_id")
    con.close()


def print_summary():
    if not DB_PATH.exists():
        print("No database yet. Run: python -m src.ingest")
        return
    con = connect(read_only=True)
    # ROLLUP adds a total row, where league is NULL. Printed through pandas
    # because DuckDB's own table uses box-drawing characters that the Windows
    # console encoding cannot print when output is redirected to a file.
    summary = con.sql("""
        SELECT coalesce(m.league, 'All leagues') AS league,
               count(DISTINCT m.match_id)::INT AS matches,
               count(s.shot_id)::INT AS shots,
               count_if(s.is_goal)::INT AS goals,
               count_if(s.shot_type = 'Penalty')::INT AS penalties,
               count_if(s.shot_type = 'Penalty' AND s.is_goal)::INT AS penalty_goals
        FROM matches m
        LEFT JOIN shots s USING (match_id)
        GROUP BY ROLLUP (m.league)
        ORDER BY m.league NULLS LAST
    """).df()
    print(summary.to_string(index=False))
    con.close()


def ingest(league_keys):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    matches = pd.concat([fetch_matches(k) for k in league_keys], ignore_index=True)

    new = 0
    for i, match_id in enumerate(matches["match_id"], start=1):
        new += download_events(match_id)
        new += download_lineups(match_id)
        if i % 20 == 0 or i == len(matches):
            print(f"events and lineups cached: {i}/{len(matches)} matches ({new} files downloaded this run)",
                  flush=True)

    sizes = [cache_path(m).stat().st_size for m in matches["match_id"]]
    print(f"raw cache for these matches: {sum(sizes) / 1e6:.0f} MB, "
          f"{sum(sizes) / len(sizes) / 1e6:.2f} MB per match (gzipped)")

    load_tables(matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--leagues", default="pl",
                        help="'all', or comma-separated keys from: " + ", ".join(LEAGUES) + " (default: pl)")
    parser.add_argument("--summary", action="store_true",
                        help="only print the per-league summary of the existing database")
    args = parser.parse_args()

    if not args.summary:
        keys = list(LEAGUES) if args.leagues == "all" else args.leagues.split(",")
        unknown = [k for k in keys if k not in LEAGUES]
        if unknown:
            parser.error(f"unknown league key(s): {unknown}")
        ingest(keys)
    print_summary()


if __name__ == "__main__":
    main()
