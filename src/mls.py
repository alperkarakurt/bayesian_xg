"""MLS finishing skill from American Soccer Analysis season totals: model, back-test, next-season watch list.

StatsBomb's open data has no full MLS seasons, so this step uses the free
American Soccer Analysis (ASA) API: for each player and season, non-penalty
shots, goals and ASA's own xG, from 2013 on. The data is licensed CC BY-SA 4.0,
so ASA is credited and the derived tables carry the same licence.

The model is the shot-level model of src/model.py rebuilt for season totals:

    goals[player, season] ~ Binomial(shots, q)
    logit(q) = logit(ASA xG per shot) + alpha[season] + theta[player]

    alpha[season] ~ Normal(0, 0.5)     corrects ASA's xG to each season's scoring level
    theta = sigma * z, z ~ Normal(0, 1), sigma ~ HalfNormal(0.5)     finishing skill

ASA does not publish single shots, so each player-season enters as one average
chance (ASA xG / shots). That is an approximation: a binomial with the average
chance assumes slightly more luck than shots of mixed quality have, so sigma is
probably understated a little.

The optional shot-volume prior centres each player's skill on volume, the log of the
player's average shots per season in the fitted seasons (standardised):
theta = gamma * volume + sigma * z, with gamma ~ Normal(0, 0.5). The back-test
fits both versions; VOLUME_PRIOR in src/model.py picks the watch list's.

Steps, with TEST_SEASON = 2026 (every year below follows from it):
    1. back-test: fit 2013-2025, forecast each returning player's 2026 goals above
       xG four ways (everyone average, last season's record, career record, model)
    2. watch list for 2027: fit 2013-2026 and rank 2026 players by theta

Writes data/raw/asa/*.json (the download cache), the mls_player_seasons table,
data/posterior_mls_*.nc, reports/mls.md, reports/mls_finishing_<TEST_SEASON>.csv,
reports/mls_backtest.png, reports/mls_top15.png, and the MLS, FIRE (Chicago Fire)
and SUMMARY (top of the README) blocks of README.md.

Usage:
    python -m src.mls              download on the first run, then fit, back-test and rank
    python -m src.mls --no-fit     reuse the saved posteriors, fitting only any not saved yet
    python -m src.mls --refresh    download the ASA data again, e.g. after MLS Cup
"""

import argparse
import json
import os

# src.model first: it sets the JAX and PyTensor environment before they load.
from src.model import VOLUME_PRIOR, diagnostics, posterior_path, sample

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
import requests

from src.backtest import N_BINS, carry_over, compare, draw_forecast_bins, forecast_bins
from src.common import RAW_DIR, REPORTS_DIR, connect, write_readme_block
from src.report import AXIS, BLUE, GRID, INK, INK_2, MIN_SHOTS, signed

ASA_URL = "https://app.americansocceranalysis.com/api/v1/mls"
NON_PENALTY = "Regular,Fastbreak,Set piece,Corner,Free kick"  # every ASA shot pattern except Penalty
ASA_DIR = RAW_DIR / "asa"
TEST_SEASON = 2026  # the latest season: back-tested, then ranked for the season after
CSV_PATH = REPORTS_DIR / f"mls_finishing_{TEST_SEASON}.csv"
TOP_N, WATCH_N = 15, 5
CLUB = "Chicago Fire FC"  # the club the README's Chicago Fire section and summary are about
SEED, N_BOOT = 42, 2000
SAMPLED = ("alpha", "sigma", "z")
# MLS finishing skill varies little (sigma near 0.07), and sigma's posterior reaches
# almost to zero, where NUTS moves slowly. With 1,000 draws the 2013-2026 fit had
# R-hat 1.017 and a tail ESS of 212 for sigma, so the MLS fits take more draws.
MLS_TUNE, MLS_DRAWS = 1500, 2500
MUTED_BLUE = "#9fc3ee"

METHODS = {
    "average": "Everyone finishes like an average finisher",
    "raw_last": f"Last season's record carries over ({TEST_SEASON - 1})",
    "raw_career": f"Career record carries over (2013-{TEST_SEASON - 1})",
    "model": "Model's shrunk finishing estimate",
    "model_volume": "Model with the shot-volume prior",
}


# ---------- data ----------

def fetch(path, params, name, refresh=False):
    """One ASA API call, cached as JSON in data/raw/asa/ so reruns are offline and identical."""
    cache = ASA_DIR / f"{name}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text(encoding="utf-8"))
    response = requests.get(f"{ASA_URL}/{path}", params=params,
                            headers={"User-Agent": "bayesian-xg-portfolio"}, timeout=120)
    response.raise_for_status()
    ASA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(response.text, encoding="utf-8")
    os.replace(tmp, cache)  # a half-written file never looks like a finished download
    return response.json()


def download(refresh=False):
    xg = fetch("players/xgoals", {"split_by_seasons": "true", "split_by_teams": "true",
                                  "shot_pattern": NON_PENALTY}, "player_team_seasons", refresh)
    players = fetch("players", {}, "players", refresh)
    teams = fetch("teams", {}, "teams", refresh)
    games = fetch("games", {"season_name": str(TEST_SEASON)}, f"games_{TEST_SEASON}", refresh)
    return pd.DataFrame(xg), pd.DataFrame(players), pd.DataFrame(teams), pd.DataFrame(games)


def player_seasons(xg, players, teams):
    """One row per player and season: non-penalty shots, goals and ASA xG summed over teams.

    Teams are listed most shots first, then by name, so a player who moved
    mid-season gets the same team string on every run.
    """
    rows = xg[xg["shots"] > 0].merge(teams[["team_id", "team_name"]], on="team_id", how="left")
    rows["team_name"] = rows["team_name"].fillna(rows["team_id"])  # clubs no longer in ASA's team list
    rows["season"] = rows["season_name"].astype(int)
    rows = rows.sort_values(["player_id", "season", "shots", "team_name"], ascending=[True, True, False, True])
    seasons = rows.groupby(["player_id", "season"], sort=True).agg(
        team=("team_name", " / ".join), position=("general_position", "first"),
        minutes=("minutes_played", "sum"), shots=("shots", "sum"), goals=("goals", "sum"),
        xgoals=("xgoals", "sum")).reset_index()
    names = players.drop_duplicates("player_id")[["player_id", "player_name"]]
    seasons = seasons.merge(names, on="player_id", how="left")
    seasons["player_name"] = seasons["player_name"].fillna(seasons["player_id"])
    return seasons


def save_table(seasons):
    con = connect()
    con.register("seasons_df", seasons)
    con.execute("CREATE OR REPLACE TABLE mls_player_seasons AS SELECT * FROM seasons_df")
    con.unregister("seasons_df")
    con.close()


# ---------- model ----------

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def chance_logit(seasons):
    """Each player-season's average chance in log-odds: ASA xG per shot, kept away from 0 and 1."""
    p = np.clip(seasons["xgoals"].to_numpy() / seasons["shots"].to_numpy(), 0.005, 0.95)
    return np.log(p / (1 - p))


def season_volume(seasons, player_ids):
    """Shot volume per player: log of average shots per season in these seasons, standardised across players."""
    per_season = seasons.groupby("player_id")["shots"].mean().reindex(player_ids).to_numpy()
    v = np.log(per_season)
    return (v - v.mean()) / v.std()


def build_season_model(seasons, volume_prior=False):
    season_idx, season_ids = pd.factorize(seasons["season"], sort=True)
    player_idx, player_ids = pd.factorize(seasons["player_id"], sort=True)
    coords = {"season": [int(s) for s in season_ids], "player": list(player_ids)}
    with pm.Model(coords=coords) as model:
        alpha = pm.Normal("alpha", mu=0.0, sigma=0.5, dims="season")
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        z = pm.Normal("z", mu=0.0, sigma=1.0, dims="player")  # non-centred, as in src/model.py
        # theta = sigma * z (+ gamma * volume) is not stored (it would double the posterior
        # file); theta_draws() rebuilds it.
        skill = sigma * z
        if volume_prior:
            # Stored with the posterior (constant_data), so theta_draws() can rebuild theta.
            v = pm.Data("volume", season_volume(seasons, player_ids), dims="player")
            gamma = pm.Normal("gamma", mu=0.0, sigma=0.5)
            skill = gamma * v + skill
        eta = chance_logit(seasons) + alpha[season_idx] + skill[player_idx]
        pm.Binomial("goals", n=seasons["shots"].to_numpy(), logit_p=eta, observed=seasons["goals"].to_numpy())
    return model


def fit(seasons, name, volume_prior=False):
    model = build_season_model(seasons, volume_prior)
    print(f"[{name}] sampling: {len(seasons)} player-seasons, {seasons['player_id'].nunique()} players, "
          f"seasons {seasons['season'].min()}-{seasons['season'].max()}", flush=True)
    idata = sample(model, draws=MLS_DRAWS, tune=MLS_TUNE)
    idata.to_netcdf(posterior_path(name))
    return idata


def alpha_means(idata):
    alpha = idata.posterior["alpha"].mean(("chain", "draw"))
    return dict(zip(alpha["season"].values.tolist(), alpha.values.tolist()))


def theta_draws(idata, player_ids):
    """Finishing skill theta = sigma * z (+ gamma * volume) for the given players, one column per posterior draw."""
    post = idata.posterior.stack(sample=("chain", "draw"))
    theta = post["sigma"].values * post["z"].sel(player=list(player_ids)).values  # (players, draws)
    if "gamma" in post:
        volume = idata.constant_data["volume"].sel(player=list(player_ids)).values
        theta = theta + volume[:, None] * post["gamma"].values
    return theta


def expected_goals(seasons, alpha_by_season):
    """Goals an average finisher would score: ASA's xG corrected to each season's scoring level."""
    shift = seasons["season"].map(alpha_by_season).to_numpy()
    return seasons["shots"].to_numpy() * sigmoid(chance_logit(seasons) + shift)


def above_average(shots, chance, theta, alpha=0.0):
    """Goals above an average finisher on the given chances, per posterior draw: shots · (q(θ) − q(0)).

    shots and chance have one value per player, theta is (players, draws), alpha a number or (draws,).
    """
    base = np.asarray(chance)[:, None] + alpha
    return np.asarray(shots)[:, None] * (sigmoid(base + theta) - sigmoid(base))


def calibrate(shots, chance, goals):
    """The shift alpha with sum(shots · sigmoid(chance + alpha)) = goals, by bisection (the sum rises with alpha)."""
    low, high = -3.0, 3.0
    for _ in range(60):
        mid = (low + high) / 2
        if np.sum(shots * sigmoid(chance + mid)) < goals:
            low = mid
        else:
            high = mid
    return (low + high) / 2


# ---------- back-test ----------

def backtest_table(seasons, idata, test_season=TEST_SEASON):
    """Every player with shots in both the last past season and the test season, with four forecasts.

    The test season's league-wide scoring level is set from its own total goals, the
    same for every player and every method: the test is about who finishes better
    than whom, given the chances each player actually got.
    """
    past = seasons[seasons["season"] < test_season].copy()
    test = seasons[seasons["season"] == test_season].copy()
    past["expected"] = expected_goals(past, alpha_means(idata))
    career = past.groupby("player_id")[["shots", "goals", "expected"]].sum()
    last = past[past["season"] == test_season - 1].set_index("player_id")[["shots", "goals", "expected"]]
    alpha_test = calibrate(test["shots"].to_numpy(), chance_logit(test), test["goals"].sum())
    test["expected"] = test["shots"].to_numpy() * sigmoid(chance_logit(test) + alpha_test)

    t = test[test["player_id"].isin(last.index)].copy()
    t = t.join(last.add_suffix("_last"), on="player_id").join(career.add_suffix("_career"), on="player_id")
    t["raw_last_per100"] = 100 * (t["goals_last"] - t["expected_last"]) / t["shots_last"]
    t["raw_career_per100"] = 100 * (t["goals_career"] - t["expected_career"]) / t["shots_career"]
    t["actual"] = t["goals"] - t["expected"]
    t["average"] = 0.0
    t["raw_last"] = t["raw_last_per100"] / 100 * t["shots"]
    t["raw_career"] = t["raw_career_per100"] / 100 * t["shots"]
    t["model"] = above_average(t["shots"], chance_logit(t), theta_draws(idata, t["player_id"]), alpha_test).mean(axis=1)
    t["actual_per100"] = 100 * t["actual"] / t["shots"]
    t["model_per100"] = 100 * t["model"] / t["shots"]
    return t, alpha_test


def slope_interval(t, x, y, n_boot=N_BOOT, seed=SEED):
    """Carry-over slope of y on x (weighted by test-season shots), with a 90% bootstrap interval over players."""
    rng = np.random.default_rng(seed)
    boots = [carry_over(t.iloc[rng.integers(0, len(t), len(t))], x, y, weight="shots") for _ in range(n_boot)]
    return carry_over(t, x, y, weight="shots"), np.quantile(boots, 0.05), np.quantile(boots, 0.95)


def plot_backtest(regulars, path):
    """The back-test as a chart, with the players grouped by last season's record (left) and career record (right)."""
    panels = [
        ("raw_last_per100", "shots_last", "raw_last", "last season",
         f"Grouped by last season's record ({TEST_SEASON - 1})", f"{TEST_SEASON - 1} record"),
        ("raw_career_per100", "shots_career", "raw_career", "career",
         f"Grouped by career record (2013-{TEST_SEASON - 1})", f"career record, 2013-{TEST_SEASON - 1}"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for ax, (x, past_shots, raw, end_label, title, xlabel) in zip(axes, panels):
        bins = forecast_bins(regulars, x=x, past_shots=past_shots, raw=raw, future_shots="shots")
        draw_forecast_bins(ax, bins, "Forecast: the record carries over", raw_end_label=end_label)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(f"{xlabel}: (goals − xG) per 100 shots, {N_BINS} equal groups")
        ax.tick_params(axis="y", labelleft=True)
    axes[0].set_ylabel(f"{TEST_SEASON}: goals above xG per 100 shots")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.suptitle(f"Does MLS finishing carry over to the next season?\n{len(regulars)} returning players with "
                 f"at least {MIN_SHOTS} shots in {TEST_SEASON}; forecasts from the 2013-{TEST_SEASON - 1} fit",
                 x=0.06, ha="left", fontsize=11, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------- watch list ----------

def watch_list(seasons, idata, season=TEST_SEASON, min_shots=MIN_SHOTS):
    """Players with at least min_shots non-penalty shots in the season, ranked by finishing skill θ.

    θ uses the player's whole MLS career up to the season. "Per 100 shots" applies θ
    to the player's own chances in the season, at that season's scoring level.
    """
    alpha_draws = idata.posterior.stack(sample=("chain", "draw"))["alpha"].sel(season=season).values
    s = seasons.assign(expected=expected_goals(seasons, alpha_means(idata)))
    career = s[s["season"] <= season].groupby("player_id")[["shots", "goals", "expected"]].sum().add_suffix("_career")
    cur = s[(s["season"] == season) & (s["shots"] >= min_shots)].join(career, on="player_id")
    th = theta_draws(idata, cur["player_id"])
    per100 = 100 * above_average(np.ones(len(cur)), chance_logit(cur), th, alpha_draws)
    cur = cur.assign(
        theta_mean=th.mean(axis=1), theta_5=np.quantile(th, 0.05, axis=1), theta_95=np.quantile(th, 0.95, axis=1),
        p_better=(th > 0).mean(axis=1),
        per100_mean=per100.mean(axis=1), per100_5=np.quantile(per100, 0.05, axis=1),
        per100_95=np.quantile(per100, 0.95, axis=1),
        raw_career_per100=100 * (cur["goals_career"] - cur["expected_career"]) / cur["shots_career"])
    cur["odds_x"], cur["odds_5"], cur["odds_95"] = np.exp(cur["theta_mean"]), np.exp(cur["theta_5"]), np.exp(cur["theta_95"])
    cur = cur.sort_values("theta_mean", ascending=False).reset_index(drop=True)
    cur.insert(0, "rank", np.arange(1, len(cur) + 1))
    return cur


# ---------- outputs ----------

def plot_watch_list(ranked, path, n=TOP_N):
    top = ranked.head(n).iloc[::-1]  # best at the top
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * n + 1.6))
    y = np.arange(len(top))
    colors = [BLUE if r <= WATCH_N else MUTED_BLUE for r in top["rank"]]
    ax.axvline(1, color=INK_2, lw=1, zorder=1)
    ax.hlines(y, top["odds_5"], top["odds_95"], color=colors, lw=5, alpha=0.45, zorder=2)
    ax.scatter(top["odds_x"], y, color=colors, s=55, edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_yticks(y, [f"{r.rank}. {r.player_name} ({r.team})" for r in top.itertuples()], fontsize=8.5)
    for yi, r in zip(y, top.itertuples()):
        ax.text(1.02, yi, f"{100 * r.p_better:.0f}%", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8, color=INK_2)
    ax.text(1.02, len(top) - 0.2, "chance\nbetter", transform=ax.get_yaxis_transform(), va="bottom",
            fontsize=7.5, color=INK_2)
    ax.text(1, len(top) - 0.35, "average finisher", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.set_ylim(-0.7, len(top) + 0.4)
    ax.set_xlabel("odds of scoring a chance, compared with an average finisher (× , 90% range)")
    ax.set_title(f"MLS finishers to watch in {TEST_SEASON + 1}: top {n} by the model\n"
                 f"players with at least {MIN_SHOTS} non-penalty shots in {TEST_SEASON}; whole MLS careers, 2013-{TEST_SEASON}",
                 loc="left", fontsize=10.5, fontweight="bold", color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="y", length=0)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def comparison_markdown(scores, n_players, label):
    rows = "\n".join(
        f"| {METHODS[r.method]} | {r.rmse:.2f} | "
        + ("— | — |" if r.method == "model" else f"{r.vs_model:+.3f} | {r.vs_model_5:+.3f} to {r.vs_model_95:+.3f} |")
        for r in scores.itertuples())
    return f"""| Forecast of {TEST_SEASON} goals above xG ({n_players} {label}) | RMSE (goals) | MSE minus model's | 90% interval |
|---|---|---|---|
{rows}"""


def ranking_markdown(ranked, n):
    rows = "\n".join(
        f"| {r.rank} | {r.player_name} | {r.team} | {r.shots_career} | {r.goals_career} | {r.expected_career:.1f} "
        f"| {signed(r.raw_career_per100)} | ×{r.odds_x:.2f} (×{r.odds_5:.2f} to ×{r.odds_95:.2f}) "
        f"| {signed(r.per100_mean)} | {100 * r.p_better:.0f}% | {r.shots} |"
        for r in ranked.head(n).itertuples())
    return f"""| Rank | Player | {TEST_SEASON} team | Career shots | Goals | Average finisher | Raw per 100 | Odds vs average (90% range) | Model per 100 | Chance better | {TEST_SEASON} shots |
|---|---|---|---|---|---|---|---|---|---|---|
{rows}"""


def club_players(ranked, club=CLUB):
    """The club's players in the ranking (by their latest-season team), flagging players new to MLS.

    "New to MLS" means every MLS shot the model has for the player came in the latest
    season: the model knows nothing of the player's record before MLS.
    """
    c = ranked[ranked["team"].str.contains(club, regex=False)].copy()
    c["new_to_mls"] = c["shots_career"] == c["shots"]
    return c


def confident(r):
    """Whether a player's 90% interval for θ excludes average, in either direction."""
    return r.theta_5 > 0 or r.theta_95 < 0


def club_markdown(club, n_ranked):
    """The club section: every club player in the ranking, then the players new to MLS."""
    rows = "\n".join(
        f"| {r.rank} | {r.player_name} | {r.position} | {r.shots} | {r.goals} | {r.shots_career} | {r.expected_career:.1f} "
        f"| ×{r.odds_x:.2f} (×{r.odds_5:.2f} to ×{r.odds_95:.2f}) | {100 * r.p_better:.0f}% |"
        + (" new to MLS |" if r.new_to_mls else "  |")
        for r in club.itertuples())
    n_confident = sum(confident(r) for r in club.itertuples())
    verdict = ("None of them has a 90% interval that rules out an average finisher." if n_confident == 0 else
               f"{n_confident} of them have a 90% interval that rules out an average finisher.")
    new = club[club["new_to_mls"]]
    new_text = ""
    if len(new):
        who = "; ".join(f"{r.player_name}: {r.shots} shots, {r.goals} goals against {r.expected_career:.1f} for an "
                        f"average finisher, {100 * r.p_better:.0f}% chance better" for r in new.itertuples())
        new_text = (f"\n\n**New to MLS in {TEST_SEASON}** ({who}). Every MLS shot the model has for "
                    f"{'this player' if len(new) == 1 else 'these players'} came in {TEST_SEASON}, and the model sees "
                    f"only MLS shots, so it keeps {'the estimate' if len(new) == 1 else 'their estimates'} close to "
                    f"average.")
    return f"""{CLUB} has {len(club)} players with at least {MIN_SHOTS} non-penalty shots in {TEST_SEASON}. Their rank among all
{n_ranked} such players, by the same model as the watch list (whole MLS careers, 2013-{TEST_SEASON}):

| Rank (of {n_ranked}) | Player | Position | {TEST_SEASON} shots | {TEST_SEASON} goals | Career shots | Average finisher | Odds vs average (90% range) | Chance better | Note |
|---|---|---|---|---|---|---|---|---|---|
{rows}

{verdict}{new_text}"""


def summary_markdown(scores_reg, n_regulars, carry_career, carry_last, ranked, club):
    """Three lines for the top of the README: the back-test, the watch list, and the club."""
    rmse = scores_reg.set_index("method")["rmse"]
    vs_avg = scores_reg.set_index("method").loc["average"]
    no_carry = carry_career[1] <= 0 <= carry_career[2] and carry_last[1] <= 0 <= carry_last[2]
    lead = ("Past finishing did not predict the next MLS season." if no_carry
            else "Only part of a player's past finishing carried into the next MLS season.")
    model_vs_avg = ("about as well as treating everyone as average" if vs_avg.vs_model_5 <= 0 <= vs_avg.vs_model_95
                    else "better than treating everyone as average" if vs_avg.vs_model > 0
                    else "worse than treating everyone as average")
    back = (f"- **{lead}** Tested on {n_regulars} returning regulars in {TEST_SEASON}, carrying over last season's or the "
            f"whole career's record forecast worse (RMSE {rmse['raw_last']:.2f} and {rmse['raw_career']:.2f} goals) than "
            f"treating everyone as average ({rmse['average']:.2f}). The model, which pulls records toward average, did "
            f"{model_vs_avg} ({rmse['model']:.2f}). See [MLS](#mls-who-converts-best-next-season).")
    n_conf = int((ranked["theta_5"] > 0).sum())
    a, b = ranked.iloc[0], ranked.iloc[1]
    if n_conf == 0:
        watch = (f"- **No MLS player is a proven finisher.** None of the {len(ranked)} players with {MIN_SHOTS}+ shots in "
                 f"{TEST_SEASON} has a 90% interval above average.")
    else:
        watch = (f"- **{n_conf} of {len(ranked)} MLS players are confidently better finishers than average** (90% "
                 f"interval above average, among players with {MIN_SHOTS}+ shots in {TEST_SEASON}).")
    watch += (f" The model's top two for {TEST_SEASON + 1} are {a.player_name} and {b.player_name} "
              f"({100 * a.p_better:.0f}% and {100 * b.p_better:.0f}% likely to be better than average).")
    best = club.iloc[0]
    fire = (f"- **{CLUB}:** {len(club)} players qualify. The highest ranked is {best.player_name}, {best['rank']} of "
            f"{len(ranked)} ({100 * best.p_better:.0f}% likely better than average)"
            + ("; none is confidently above or below average." if not any(confident(r) for r in club.itertuples()) else ".")
            )
    new = club[club["new_to_mls"]].sort_values("shots", ascending=False)
    if len(new):
        r = new.iloc[0]
        fire += (f" {r.player_name} rates as average ({100 * r.p_better:.0f}% likely better): the model has only "
                 f"the {r.shots} MLS shots from {TEST_SEASON}, and nothing from before MLS.")
    fire += " See [Chicago Fire](#chicago-fire)."
    return "\n".join([back, watch, fire])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-fit", action="store_true", help="reuse the saved posteriors; fit only missing ones")
    parser.add_argument("--refresh", action="store_true", help="download the ASA data again")
    args = parser.parse_args()

    xg, players, teams, games = download(args.refresh)
    seasons = player_seasons(xg, players, teams)
    save_table(seasons)
    past = seasons[seasons["season"] < TEST_SEASON]
    def get(data, name, volume_prior):
        if args.no_fit and posterior_path(name).exists():
            return az.from_netcdf(posterior_path(name))
        return fit(data, name, volume_prior)

    # The back-test fits both priors; the watch list uses the one VOLUME_PRIOR picks.
    name_bt, name_bt_v = f"mls_to{TEST_SEASON - 1}", f"mls_to{TEST_SEASON - 1}_volume"
    name_all = f"mls_to{TEST_SEASON}" + ("_volume" if VOLUME_PRIOR else "")
    idata_bt, idata_bt_v = get(past, name_bt, False), get(past, name_bt_v, True)
    idata_all = get(seasons, name_all, VOLUME_PRIOR)
    d_bt, d_bt_v, d_all = (diagnostics(i, SAMPLED) for i in (idata_bt, idata_bt_v, idata_all))
    for name, d in [(name_bt, d_bt), (name_bt_v, d_bt_v), (name_all, d_all)]:
        print(f"[{name}] max R-hat {d['max_rhat']:.4f}, min ESS bulk {d['min_ess_bulk']:.0f} / tail "
              f"{d['min_ess_tail']:.0f}, divergences {d['divergences']}", flush=True)

    # Back-test. Records and outcomes come from the common-average fit; the volume
    # fit supplies only its own forecast.
    t, alpha_test = backtest_table(seasons, idata_bt)
    t_v, _ = backtest_table(seasons, idata_bt_v)
    t = t.merge(t_v[["player_id", "model"]].rename(columns={"model": "model_volume"}), on="player_id")
    t["model_volume_per100"] = 100 * t["model_volume"] / t["shots"]
    regulars = t[t["shots"] >= MIN_SHOTS]
    scores_all, scores_reg = compare(t, methods=tuple(METHODS)), compare(regulars, methods=tuple(METHODS))
    carry_career = slope_interval(regulars, "raw_career_per100", "actual_per100")
    carry_last = slope_interval(regulars, "raw_last_per100", "actual_per100")
    model_carry = carry_over(regulars, "raw_career_per100", "model_per100", weight="shots")
    group_actual = 100 * regulars["actual"].sum() / regulars["shots"].sum()
    group_model = 100 * regulars["model"].sum() / regulars["shots"].sum()
    volume_carry = carry_over(regulars, "raw_career_per100", "model_volume_per100", weight="shots")
    group_volume = 100 * regulars["model_volume"].sum() / regulars["shots"].sum()
    gamma_bt = idata_bt_v.posterior["gamma"].values.ravel()
    REPORTS_DIR.mkdir(exist_ok=True)
    plot_backtest(regulars, REPORTS_DIR / "mls_backtest.png")

    # Watch list
    ranked = watch_list(seasons, idata_all)
    plot_watch_list(ranked, REPORTS_DIR / "mls_top15.png")
    cols = ["rank", "player_id", "player_name", "team", "position", "shots", "goals", "xgoals", "shots_career",
            "goals_career", "expected_career", "raw_career_per100", "theta_mean", "theta_5", "theta_95", "odds_x",
            "odds_5", "odds_95", "per100_mean", "per100_5", "per100_95", "p_better"]
    ranked[cols].to_csv(CSV_PATH, index=False, float_format="%.4f")
    club = club_players(ranked)

    # Summary numbers, all computed here
    sig_bt, sig_bt_v, sig_all = (i.posterior["sigma"].values.ravel() for i in (idata_bt, idata_bt_v, idata_all))
    by_season = seasons.groupby("season")[["shots", "goals", "xgoals"]].sum()
    alpha_all = alpha_means(idata_all)
    season_rows = "\n".join(f"| {s} | {int(r.shots):,} | {int(r.goals):,} | {r.xgoals:.1f} | {r.goals / r.xgoals:.3f} "
                            f"| {alpha_all[s]:+.3f} |" for s, r in by_season.iterrows())
    played = games[games["status"] == "FullTime"]
    top5 = ranked.head(WATCH_N)
    excludes_zero = int((ranked["theta_5"] > 0).sum())

    headline = f"""Data: American Soccer Analysis, {seasons['season'].min()}-{TEST_SEASON}: {len(seasons):,} player-seasons,
{seasons['player_id'].nunique():,} players, {int(seasons['shots'].sum()):,} non-penalty shots. {TEST_SEASON} so far:
{len(played)} games ({int(played['knockout_game'].sum())} play-off games), the last on {played['date_time_utc'].max()[:10]}.
Spread of finishing skill in MLS (σ, log-odds): {sig_all.mean():.3f}, 90% interval {np.quantile(sig_all, 0.05):.3f}
to {np.quantile(sig_all, 0.95):.3f}.

**Back-test** (fitted on 2013-{TEST_SEASON - 1}, forecasting {TEST_SEASON}):

{comparison_markdown(scores_reg, len(regulars), f"returning players with {MIN_SHOTS}+ shots in {TEST_SEASON}")}

Of a returning regular's career record above xG, a share of **{carry_career[0]:.2f}** showed up in {TEST_SEASON}
(90% interval {carry_career[1]:.2f} to {carry_career[2]:.2f}); of last season's record alone, {carry_last[0]:.2f}
({carry_last[1]:.2f} to {carry_last[2]:.2f}). The model's forecasts assumed {model_carry:.2f}, and the model with the
shot-volume prior {volume_carry:.2f}. As a group, these regulars scored {group_actual:+.1f} goals per 100 shots more than
an average {TEST_SEASON} finisher would have from the same chances; the model forecast {group_model:+.1f}, and the model
with the shot-volume prior {group_volume:+.1f}.

**Shot-volume prior:** in the 2013-{TEST_SEASON - 1} fit, finishing skill rises by γ = {gamma_bt.mean():+.3f}
log-odds per SD of shots per season (90% interval {np.quantile(gamma_bt, 0.05):+.3f} to
{np.quantile(gamma_bt, 0.95):+.3f}). The watch list below uses the {"shot-volume prior" if VOLUME_PRIOR else "common average"}.

**Watch list for {TEST_SEASON + 1}** (fitted on 2013-{TEST_SEASON}; {len(ranked)} players with at least {MIN_SHOTS} non-penalty shots
in {TEST_SEASON}; {excludes_zero} of them have a 90% interval for θ above zero):

{ranking_markdown(ranked, WATCH_N)}"""

    text = f"""# MLS: who converts best going into {TEST_SEASON + 1}?

Generated by `python -m src.mls`. Do not edit by hand.
Data: [American Soccer Analysis](https://app.americansocceranalysis.com) (CC BY-SA 4.0). This report and
`reports/{CSV_PATH.name}` are derived from it and shared under the same licence.

{headline}

## Back-test chart

![Back-test](mls_backtest.png)

The returning regulars are cut into {N_BINS} equal groups by their past record: last season's on the left, the whole
career's on the right. Orange is the forecast if that record carries over, blue is the model's forecast, and black is
what happened in {TEST_SEASON}, with a 90% range from resampling players. If finishing carried over, the black
diamonds would climb with the orange line.

## Top {TOP_N}

{ranking_markdown(ranked, TOP_N)}

"Average finisher" is the goals an average finisher would score from the player's career chances, using ASA's xG
corrected to each season's scoring level. "Raw per 100" is (goals − that) per 100 shots, the unshrunk record.
"Odds vs average" is e^θ: how much the model multiplies the odds of scoring any chance. "Model per 100" applies θ
to the player's own {TEST_SEASON} chances. "Chance better" is P(θ > 0).

## {CLUB}

{club_markdown(club, len(ranked))}

## Back-test: every returning player

{comparison_markdown(scores_all, len(t), f"players with shots in {TEST_SEASON - 1} and {TEST_SEASON}")}

The {TEST_SEASON} scoring level (α = {alpha_test:+.3f}) is set from that season's total goals, the same for every
method, so the test compares only how well each method predicts which players finish above or below the league.

## Fits

| Fit | Player-seasons | Max R-hat | Min bulk ESS | Min tail ESS | Divergences | σ (90% interval) |
|---|---|---|---|---|---|---|
| 2013-{TEST_SEASON - 1}, shot-volume prior | {len(past):,} | {d_bt_v['max_rhat']:.4f} | {d_bt_v['min_ess_bulk']:.0f} | {d_bt_v['min_ess_tail']:.0f} | {d_bt_v['divergences']} | {sig_bt_v.mean():.3f} ({np.quantile(sig_bt_v, 0.05):.3f} to {np.quantile(sig_bt_v, 0.95):.3f}) |
| 2013-{TEST_SEASON - 1} | {len(past):,} | {d_bt['max_rhat']:.4f} | {d_bt['min_ess_bulk']:.0f} | {d_bt['min_ess_tail']:.0f} | {d_bt['divergences']} | {sig_bt.mean():.3f} ({np.quantile(sig_bt, 0.05):.3f} to {np.quantile(sig_bt, 0.95):.3f}) |
| 2013-{TEST_SEASON} | {len(seasons):,} | {d_all['max_rhat']:.4f} | {d_all['min_ess_bulk']:.0f} | {d_all['min_ess_tail']:.0f} | {d_all['divergences']} | {sig_all.mean():.3f} ({np.quantile(sig_all, 0.05):.3f} to {np.quantile(sig_all, 0.95):.3f}) |

## ASA's xG against goals, by season

| Season | Shots | Goals | ASA xG | Goals / xG | α (2013-{TEST_SEASON} fit) |
|---|---|---|---|---|---|
{season_rows}
"""
    (REPORTS_DIR / "mls.md").write_text(text, encoding="utf-8")
    write_readme_block("MLS", headline)
    write_readme_block("FIRE", club_markdown(club, len(ranked)))
    write_readme_block("SUMMARY", summary_markdown(scores_reg, len(regulars), carry_career, carry_last, ranked, club))
    print(scores_all.round(4).to_string(index=False))
    print(scores_reg.round(4).to_string(index=False))
    print(f"carry-over career {carry_career}, last {carry_last}, model {model_carry:.3f}")
    print(ranked.head(TOP_N)[["rank", "player_name", "team", "shots_career", "odds_x", "odds_5", "odds_95", "p_better", "per100_mean"]]
          .round(3).to_string(index=False))
    print(f"wrote reports/mls.md, reports/{CSV_PATH.name}, reports/mls_backtest.png, reports/mls_top15.png "
          "and the MLS, FIRE and SUMMARY blocks of README.md")


if __name__ == "__main__":
    main()
