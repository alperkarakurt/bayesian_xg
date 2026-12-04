"""Turn the shots table into one model-ready row per non-penalty shot.

SQL does the join and the filter; pandas does the geometry and the labels.
The result goes to the DuckDB `features` table, which every later step reads.
This step also writes the `split` table (train/test by match, see src/design.py).

Usage:
    python -m src.features
"""

import json

import numpy as np

from src.common import connect
from src.design import write_split

# StatsBomb pitch: 120 x 80, and the shooting team always attacks x = 120.
GOAL_X, GOAL_Y = 120.0, 40.0  # centre of the goal mouth
HALF_GOAL_WIDTH = 4.0         # posts at y = 36 and y = 44

# Play patterns with fewer shots than this are folded into Regular Play, the
# reference category. At a goal rate near 9.5%, 200 shots hold only about 19
# goals, too few to estimate a coefficient of their own. The counts behind
# this are in NOTES.md (M2).
MIN_PLAY_PATTERN_SHOTS = 200
COMMON_PLAY_PATTERN = "Regular Play"

# In some 2015/16 Ligue 1 matches the event data names two clubs differently
# from the match list. Map them to the match-list name, so each club has one
# name. tests/test_features.py checks every shot's team against its match.
TEAM_ALIASES = {"Caen": "Stade Malherbe Caen", "Marseille": "Olympique de Marseille"}


# ---------- geometry ----------

def shot_distance(x, y):
    """Straight-line distance from the shot to the centre of the goal, in pitch units."""
    return np.hypot(GOAL_X - x, y - GOAL_Y)


def shot_angle(x, y):
    """Angle in degrees between the lines from the shot to the two posts.

    With dx = 120 - x and dy = y - 40, the vectors to the posts are
    (dx, -4 - dy) and (dx, 4 - dy). Their cross product is 8*dx and their
    dot product is dx^2 + dy^2 - 16. atan2(cross, dot) is the angle between them.

    atan2 rather than atan(cross / dot): the dot product is negative inside a
    radius-4 semicircle around the goal centre, where the angle exceeds 90
    degrees, and zero on the goal line itself. atan would be wrong or divide by
    zero there.
    """
    dx = GOAL_X - x
    dy = y - GOAL_Y
    cross = 2 * HALF_GOAL_WIDTH * dx
    dot = dx**2 + dy**2 - HALF_GOAL_WIDTH**2
    return np.degrees(np.arctan2(cross, dot))


# ---------- freeze frame (M7) ----------

LEFT_POST = (GOAL_X, GOAL_Y - HALF_GOAL_WIDTH)
RIGHT_POST = (GOAL_X, GOAL_Y + HALF_GOAL_WIDTH)


def in_shot_cone(px, py, x, y):
    """True if (px, py) is inside, or on an edge of, the triangle from the ball at (x, y) to the two posts.

    Walk round the triangle's three edges. For each edge from A to B, the cross product
    (B - A) x (P - A) is positive if P is to the left of the edge and negative if to the
    right. P is inside when it is on the same side of all three edges.
    """
    corners = [(x, y), LEFT_POST, RIGHT_POST]
    sides = [(bx - ax) * (py - ay) - (by - ay) * (px - ax)
             for (ax, ay), (bx, by) in zip(corners, corners[1:] + corners[:1])]
    return all(v >= 0 for v in sides) or all(v <= 0 for v in sides)


def freeze_frame_features(frame_json, x, y):
    """(defenders in the shot cone, goalkeeper's distance from the goal line) for one shot.

    Defenders are the shooting team's opponents other than the goalkeeper. The keeper's
    distance is NaN when no opposing keeper is in the frame (32 shots, mostly open goals).
    """
    defenders, keeper = 0, np.nan
    for p in json.loads(frame_json) if frame_json else []:
        if p["teammate"]:
            continue
        px, py = p["location"][:2]
        if p["position"]["name"] == "Goalkeeper":
            keeper = GOAL_X - px
        elif in_shot_cone(px, py, x, y):
            defenders += 1
    return defenders, keeper


# ---------- labels ----------

def body_part_group(body_part):
    if body_part in ("Left Foot", "Right Foot"):
        return "foot"
    if body_part == "Head":
        return "head"
    return "other"


def assist_type(assisted, is_cross, is_through_ball, is_cutback):
    """One label per shot.

    A pass can carry more than one flag: most cutbacks are also flagged as
    crosses, and a few lofted through balls are too. The order of the checks
    below is the precedence rule: the most specific flag wins. The counts
    behind this choice are in NOTES.md (M2).
    """
    if not assisted:
        return "unassisted"
    if is_cutback:
        return "cutback"
    if is_through_ball:
        return "through ball"
    if is_cross:
        return "cross"
    return "other pass"


def merge_rare(labels, min_count, into):
    """Replace labels seen fewer than min_count times with `into`."""
    counts = labels.value_counts()
    rare = counts[counts < min_count].index
    return labels.where(~labels.isin(rare), into)


# ---------- build the table ----------

def load_shots(con):
    """Non-penalty shots joined to the pass that set them up (if any).

    player_name is the name fans use: the lineups' nickname where StatsBomb gives
    one ("Gareth Bale"), otherwise the event data's full name. The shots table
    keeps StatsBomb's full name unchanged.
    """
    return con.sql("""
        SELECT s.shot_id, s.match_id, s.league, s.team, s.player_id,
               coalesce(p.player_nickname, s.player_name) AS player_name,
               s.x, s.y, s.is_goal, s.statsbomb_xg,
               s.body_part, s.shot_type, s.play_pattern,
               s.first_time, s.under_pressure,
               s.key_pass_id IS NOT NULL AS assisted,
               coalesce(k.is_cross, false) AS is_cross,
               coalesce(k.is_through_ball, false) AS is_through_ball,
               coalesce(k.is_cutback, false) AS is_cutback,
               k.height AS pass_height,
               s.freeze_frame
        FROM shots s
        LEFT JOIN key_passes k ON s.key_pass_id = k.pass_id
        LEFT JOIN players p USING (player_id)
        WHERE s.shot_type <> 'Penalty'
        ORDER BY s.match_id, s.shot_id
    """).df()


def build_features(shots):
    """One row per shot with the model inputs, the outcome and ids for reports."""
    f = shots[["shot_id", "match_id", "league", "team", "player_id", "player_name", "x", "y"]].copy()
    f["team"] = f["team"].replace(TEAM_ALIASES)
    # Some StatsBomb names carry a doubled apostrophe ("Mamadou N''Diaye"), left over
    # from escaping quotes in SQL. The nicknames fix most of them; this fixes the rest.
    f["player_name"] = f["player_name"].str.replace("''", "'", regex=False)
    f["is_goal"] = shots["is_goal"].astype(int)
    f["statsbomb_xg"] = shots["statsbomb_xg"]
    # One shot, a goal straight from a corner kick, is logged at x = 120.2 on
    # the corner arc, just past the goal line. The angle formula assumes
    # x <= 120, so geometry uses x capped at 120. The raw x is kept as it is.
    x_on_pitch = shots["x"].clip(upper=GOAL_X)
    f["distance"] = shot_distance(x_on_pitch, shots["y"])
    # The log lets each extra metre matter less the further out the shot is. Kept
    # alongside distance, not instead of it: cross-validation on the training
    # matches preferred both (NOTES.md, M7).
    f["log_distance"] = np.log(f["distance"])
    f["angle"] = shot_angle(x_on_pitch, shots["y"])
    f["body_part"] = shots["body_part"].map(body_part_group)
    f["first_time"] = shots["first_time"].astype(int)
    f["under_pressure"] = shots["under_pressure"].astype(int)
    f["is_free_kick"] = (shots["shot_type"] == "Free Kick").astype(int)
    f["play_pattern"] = merge_rare(shots["play_pattern"], MIN_PLAY_PATTERN_SHOTS, into=COMMON_PLAY_PATTERN)
    f["assist_type"] = [
        assist_type(*flags)
        for flags in zip(shots["assisted"], shots["is_cross"], shots["is_through_ball"], shots["is_cutback"])
    ]
    # Pass height of the assist. Ground passes and unassisted shots get 0 on both
    # flags; assist_type already separates the unassisted shots.
    f["pass_high"] = (shots["pass_height"] == "High Pass").astype(int)
    f["pass_low"] = (shots["pass_height"] == "Low Pass").astype(int)
    frames = [freeze_frame_features(ff, x, y) for ff, x, y in zip(shots["freeze_frame"], x_on_pitch, shots["y"])]
    f["defenders_in_cone"] = [d for d, _ in frames]
    # Most of the drop in goal rate comes with the first defender (13.8% with an empty
    # cone, 5.8% with one), so the model gets a flag for it as well as the count.
    f["any_defender_in_cone"] = (f["defenders_in_cone"] > 0).astype(int)
    f["keeper_distance"] = [k for _, k in frames]
    f["keeper_missing"] = f["keeper_distance"].isna().astype(int)
    return f


def print_counts(shots, features):
    """The counts behind the two judgement calls in this step."""
    print(f"Shots per raw play pattern (under {MIN_PLAY_PATTERN_SHOTS} shots are folded into {COMMON_PLAY_PATTERN}):")
    print(shots["play_pattern"].value_counts().to_string(), "\n")

    flags = shots.loc[shots["assisted"], ["is_cross", "is_through_ball", "is_cutback"]]
    print("Assisted shots by key-pass flag combination (cross, through ball, cutback):")
    print(flags.value_counts().to_string(), "\n")

    print("Final labels:")
    for col in ["body_part", "play_pattern", "assist_type"]:
        print(features.groupby(col)["is_goal"].agg(shots="size", goals="sum").to_string(), "\n")


def main():
    con = connect()
    shots = load_shots(con)
    features = build_features(shots)
    print_counts(shots, features)

    con.register("features_df", features)
    con.execute("CREATE OR REPLACE TABLE features AS SELECT * FROM features_df")
    con.unregister("features_df")
    n, goals = con.sql("SELECT count(*), sum(is_goal)::INT FROM features").fetchall()[0]
    print(f"features table: {n} non-penalty shots, {goals} goals")

    write_split(con)
    print("split table (train/test by match):")
    print(con.sql("""
        SELECT s.split,
               count(DISTINCT s.match_id) AS matches,
               count(f.shot_id) AS shots,
               sum(f.is_goal)::INT AS goals,
               round(100 * count(DISTINCT s.match_id) / sum(count(DISTINCT s.match_id)) OVER (), 1) AS pct_matches,
               round(100 * count(f.shot_id) / sum(count(f.shot_id)) OVER (), 1) AS pct_shots
        FROM split s
        LEFT JOIN features f USING (match_id)
        GROUP BY s.split
        ORDER BY s.split DESC
    """).df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
