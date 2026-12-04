"""Paths, the league list and a DuckDB connect helper shared by every step."""

from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "xg.duckdb"
REPORTS_DIR = ROOT / "reports"
README_PATH = ROOT / "README.md"

# The four complete 2015/16 league seasons in StatsBomb Open Data.
# key -> (league name, competition_id, season_id)
LEAGUES = {
    "pl": ("Premier League", 2, 27),
    "laliga": ("La Liga", 11, 27),
    "seriea": ("Serie A", 12, 27),
    "ligue1": ("Ligue 1", 7, 27),
}

# Match counts read from the StatsBomb match lists on 2026-12-03 (1,517 in
# total). The Ligue 1 release has 377 matches, not a full 380.
EXPECTED_MATCHES = {
    "Premier League": 380,
    "La Liga": 380,
    "Serie A": 380,
    "Ligue 1": 377,
}


def connect(read_only=False):
    """Open the project's DuckDB file."""
    DATA_DIR.mkdir(exist_ok=True)
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def table_exists(con, name):
    return name in {t for (t,) in con.sql("SHOW TABLES").fetchall()}


def save_test_predictions(con, shot_ids, model, p):
    """Replace one model's rows in test_predictions(shot_id, model, p).

    Every model writes its test-set probabilities here, and src/evaluate.py
    scores them all from this one table.
    """
    con.execute("CREATE TABLE IF NOT EXISTS test_predictions (shot_id VARCHAR, model VARCHAR, p DOUBLE)")
    con.execute("DELETE FROM test_predictions WHERE model = ?", [model])
    con.register("rows_df", pd.DataFrame({"shot_id": list(shot_ids), "model": model, "p": p}))
    con.execute("INSERT INTO test_predictions SELECT * FROM rows_df")
    con.unregister("rows_df")


def write_readme_block(name, text, path=README_PATH):
    """Replace what sits between <!-- NAME:START --> and <!-- NAME:END --> in the README.

    Every number in the README lives in one of these blocks and is written by the
    script that computed it, so the README cannot drift from the code's results.
    """
    start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    readme = path.read_text(encoding="utf-8")
    if readme.count(start) != 1 or readme.count(end) != 1:
        raise ValueError(f"{path.name} needs exactly one {start} ... {end} pair")
    before, rest = readme.split(start)
    _, after = rest.split(end)
    path.write_text(f"{before}{start}\n{text.strip()}\n{end}{after}", encoding="utf-8")
