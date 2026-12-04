"""Back-test: do the finishing estimates predict the future better than the raw record?

2015/16 is split in time. In each league, the first half of the matches in date
order is "the past" and the second half is "the future". The Bayesian model is
fitted to the first half only (coefficients, standardisation and finishing
skill). Then each player's second-half goals above xG are predicted three ways:

    average       every player finishes like an average finisher: 0
    raw           the first-half record carries over, Sofascore-style:
                  first-half (goals - xG) per shot, times second-half shots
    model         the model's shrunk finishing estimate, applied to the second-half shots
    model_volume  the same with the M10 shot-volume prior: each player's skill is
                  centred on first-half shot volume instead of one common average

Second-half chances (the shots and their xG) are taken as known, so this tests
the finishing forecast, not a forecast of how many chances a player will get.

Writes data/posterior_first_half.nc, data/posterior_first_half_volume.nc,
reports/backtest.md, reports/backtest.png and the BACKTEST block of README.md.

Usage:
    python -m src.backtest            fit the first half twice (both priors) and evaluate
    python -m src.backtest --no-fit   evaluate the saved first-half posteriors, fitting only any not saved yet
"""

import argparse

# src.model first: it sets the JAX and PyTensor environment before they load.
from src.model import build_model, diagnostics, player_volume, posterior_path, sample

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import REPORTS_DIR, connect, write_readme_block
from src.design import design_matrix, fit_scaling
from src.report import BLUE, INK, INK_2, GRID, AXIS, MIN_SHOTS, player_estimates, signed

FIT_NAME = "first_half"
VOLUME_FIT_NAME = "first_half_volume"
GREEN = "#00b894"
SEED = 42
N_BOOT = 2000   # bootstrap resamples of players, for the intervals
N_BINS = 5      # bins in the figure
ORANGE = "#f47230"

METHODS = {
    "average": "Everyone finishes like an average finisher",
    "raw": "First-half record carries over (goals − xG per shot)",
    "model": "Model's shrunk finishing estimate",
    "model_volume": "Model with the shot-volume prior (M10)",
}


# ---------- data ----------

def season_halves(con):
    """'first' or 'second' for every match: the first half of each league's matches in date order."""
    return con.sql("""
        SELECT match_id,
               CASE WHEN row_number() OVER (PARTITION BY league ORDER BY match_date, match_id)
                         <= count(*) OVER (PARTITION BY league) / 2
                    THEN 'first' ELSE 'second' END AS half
        FROM matches
    """).df()


def load_shots(con):
    """The features table with each shot's half of the season."""
    con.register("halves_df", season_halves(con))
    shots = con.sql("""
        SELECT f.*, h.half FROM features f JOIN halves_df h USING (match_id)
        ORDER BY f.match_id, f.shot_id
    """).df()
    con.unregister("halves_df")
    return shots


def first_half_inputs(shots):
    """Design matrix standardised with first-half shots only, so nothing from the future leaks in."""
    first = shots["half"] == "first"
    return design_matrix(shots, fit_scaling(shots[first]))


# ---------- fit ----------

def fit_first_half(shots, X, volume_prior=False):
    """Fit the first half. With volume_prior, skill is centred on first-half shot volume: past shots only."""
    first = (shots["half"] == "first").to_numpy()
    player_idx, player_ids = pd.factorize(shots.loc[first, "player_id"], sort=True)
    volume = player_volume(np.bincount(player_idx)) if volume_prior else None
    model = build_model(X[first], shots.loc[first, "is_goal"], player_idx, player_ids, volume)
    name = VOLUME_FIT_NAME if volume_prior else FIT_NAME
    print(f"[{name}] sampling: {first.sum()} shots, {len(player_ids)} players", flush=True)
    idata = sample(model)
    idata.posterior.attrs["n_shots"] = int(first.sum())
    idata.to_netcdf(posterior_path(name))
    return idata


# ---------- predictions ----------

def player_table(shots, X, idata, idata_volume=None):
    """One row per player with shots in both halves: first-half record, and the forecasts.

    Everything is measured against the common-average fit's xG. The volume fit only
    supplies its own finishing forecast, model_volume_per100_2.
    """
    first = shots["half"] == "first"
    past = player_estimates(shots[first], X[first], idata, min_shots=1)
    future_rows = ~first & shots["player_id"].isin(past["player_id"])
    future = player_estimates(shots[future_rows], X[future_rows], idata, min_shots=1)
    table = past[["player_id", "player_name", "shots", "goals", "expected_goals_avg_finisher",
                  "raw_above_per100"]].merge(
        future[["player_id", "shots", "goals", "expected_goals_avg_finisher", "above_per100_mean"]],
        on="player_id", suffixes=("_1", "_2"))
    table = table.rename(columns={"expected_goals_avg_finisher_1": "xg_1", "expected_goals_avg_finisher_2": "xg_2",
                                  "raw_above_per100": "raw_per100_1", "above_per100_mean": "model_per100_2"})
    if idata_volume is not None:
        future_v = player_estimates(shots[future_rows], X[future_rows], idata_volume, min_shots=1)
        table = table.merge(future_v[["player_id", "above_per100_mean"]].rename(
            columns={"above_per100_mean": "model_volume_per100_2"}), on="player_id")
    return add_forecasts(table)


def add_forecasts(table):
    """Second-half goals above xG: what happened, and what each method predicted."""
    t = table.copy()
    t["actual"] = t["goals_2"] - t["xg_2"]
    t["average"] = 0.0
    t["raw"] = t["raw_per100_1"] / 100 * t["shots_2"]
    t["model"] = t["model_per100_2"] / 100 * t["shots_2"]
    if "model_volume_per100_2" in t:
        t["model_volume"] = t["model_volume_per100_2"] / 100 * t["shots_2"]
    return t


# ---------- scoring ----------

def compare(t, methods=("average", "raw", "model"), n_boot=N_BOOT, seed=SEED):
    """Mean squared error of each method's second-half forecast, in goals².

    The interval is for (method's MSE − model's MSE), from resampling players:
    above zero means the method predicted worse than the model.
    """
    rng = np.random.default_rng(seed)
    errors = {m: ((t[m] - t["actual"]) ** 2).to_numpy() for m in methods}
    resample = rng.integers(0, len(t), size=(n_boot, len(t)))
    rows = []
    for m in methods:
        diff = errors[m][resample].mean(axis=1) - errors["model"][resample].mean(axis=1)
        rows.append({"method": m, "mse": errors[m].mean(), "rmse": np.sqrt(errors[m].mean()),
                     "vs_model": errors[m].mean() - errors["model"].mean(),
                     "vs_model_5": np.quantile(diff, 0.05), "vs_model_95": np.quantile(diff, 0.95)})
    return pd.DataFrame(rows)


def carry_over(t, x, y, weight="shots_2"):
    """Slope of y on x, weighted by the forecast period's shots: the share of x that shows up in y."""
    w = t[weight].to_numpy()
    xs, ys = t[x].to_numpy(), t[y].to_numpy()
    xm, ym = np.average(xs, weights=w), np.average(ys, weights=w)
    return float(np.sum(w * (xs - xm) * (ys - ym)) / np.sum(w * (xs - xm) ** 2))


def carry_over_interval(t, n_boot=N_BOOT, seed=SEED):
    """Observed carry-over of first-half over-performance into the second half, with a 90% interval."""
    t = t.assign(actual_per100_2=100 * t["actual"] / t["shots_2"])
    rng = np.random.default_rng(seed)
    boots = [carry_over(t.iloc[rng.integers(0, len(t), len(t))], "raw_per100_1", "actual_per100_2")
             for _ in range(n_boot)]
    return (carry_over(t, "raw_per100_1", "actual_per100_2"), np.quantile(boots, 0.05), np.quantile(boots, 0.95),
            carry_over(t, "raw_per100_1", "model_per100_2"))


def group_level(t, shots="shots_2"):
    """Pooled over the players: goals above an average finisher per 100 forecast-period shots, actual and forecast."""
    cols = [c for c in ["actual", "model", "model_volume"] if c in t]
    return {c: pooled_per100(t, c, shots) for c in cols}


# ---------- figure ----------

def pooled_per100(df, column, shots="shots_2"):
    """Goals per 100 forecast-period shots, pooled over a group of players."""
    return 100 * df[column].sum() / df[shots].sum()


def forecast_bins(t, x="raw_per100_1", past_shots="shots_1", raw="raw", future_shots="shots_2",
                  n_bins=N_BINS, n_boot=N_BOOT, seed=SEED):
    """Players cut into equal groups by their past record x: each group's pooled forecasts and outcome.

    x is the group's past record pooled over its past shots; raw, model and actual are per 100
    forecast-period shots; low and high are a 90% bootstrap range for actual, resampling players.
    """
    rng = np.random.default_rng(seed)
    t = t.assign(bin=pd.qcut(t[x].rank(method="first"), n_bins, labels=False))
    rows = []
    for _, b in t.groupby("bin"):
        boots = [pooled_per100(b.iloc[rng.integers(0, len(b), len(b))], "actual", future_shots)
                 for _ in range(n_boot)]
        row = {"x": (b[x] * b[past_shots]).sum() / b[past_shots].sum(),  # pooled past record
               "raw": pooled_per100(b, raw, future_shots), "model": pooled_per100(b, "model", future_shots),
               "actual": pooled_per100(b, "actual", future_shots),
               "low": np.quantile(boots, 0.05), "high": np.quantile(boots, 0.95)}
        if "model_volume" in b:
            row["model_volume"] = pooled_per100(b, "model_volume", future_shots)
        rows.append(row)
    return pd.DataFrame(rows)


def draw_forecast_bins(ax, bins, raw_label, raw_end_label="raw record"):
    """Orange: the past record carried over. Blue: the model. Black: what happened, with its 90% range."""
    ax.axhline(0, color=AXIS, lw=0.8, zorder=0)
    ax.plot(bins["x"], bins["raw"], color=ORANGE, lw=2, marker="s", ms=7, mec="white", mew=1.5, zorder=3,
            label=raw_label)
    ax.plot(bins["x"], bins["model"], color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=4,
            label="Forecast: model's shrunk estimate")
    if "model_volume" in bins:
        ax.plot(bins["x"], bins["model_volume"], color=GREEN, lw=2, ls="--", marker="^", ms=7, mec="white", mew=1.5,
                zorder=4, label="Forecast: model with the shot-volume prior")
    ax.errorbar(bins["x"], bins["actual"], yerr=[bins["actual"] - bins["low"], bins["high"] - bins["actual"]],
                fmt="D", color=INK, ms=6, mec="white", mew=1.2, elinewidth=1.2, capsize=3, zorder=5,
                label="What happened (90% range)")
    ends = [(raw_end_label, "raw", 10), ("model", "model", -12)]
    if "model_volume" in bins:
        ends.append(("volume prior", "model_volume", 10))
    for label, col, dy in ends:
        last = bins.iloc[-1]
        ax.annotate(label, (last["x"], last[col]), xytext=(8, dy), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)


def plot_backtest(t, path, n_bins=N_BINS, n_boot=N_BOOT, seed=SEED):
    """Players binned by first-half record: what each method predicted for the second half, and what happened."""
    bins = forecast_bins(t, n_bins=n_bins, n_boot=n_boot, seed=seed)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    draw_forecast_bins(ax, bins, "Forecast: first-half record carries over")
    ax.set_xlabel(f"first-half record: (goals − xG) per 100 shots, players binned into {n_bins} equal groups")
    ax.set_ylabel("second half: goals above xG per 100 shots")
    ax.set_title(f"Does first-half finishing carry into the second half?\n"
                 f"{len(t)} players with at least {MIN_SHOTS} first-half shots, 2015/16",
                 loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=INK_2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return bins


# ---------- report ----------

def comparison_markdown(scores, n_players):
    rows = "\n".join(
        f"| {METHODS[r.method]} | {r.rmse:.2f} | "
        + ("— | — |" if r.method == "model" else f"{r.vs_model:+.3f} | {r.vs_model_5:+.3f} to {r.vs_model_95:+.3f} |")
        for r in scores.itertuples())
    return f"""| Forecast of second-half goals above xG ({n_players} players) | RMSE (goals) | MSE minus model's | 90% interval |
|---|---|---|---|
{rows}"""


def demo_markdown(t, n=10):
    top = t.sort_values("raw_per100_1", ascending=False).head(n)
    rows = "\n".join(
        f"| {r.player_name} | {r.shots_1} | {r.goals_1} | {r.xg_1:.1f} | {signed(r.raw_per100_1)} | "
        f"{signed(r.model_per100_2)} | {r.shots_2} | {r.goals_2} | {r.xg_2:.1f} | {signed(100 * r.actual / r.shots_2)} |"
        for r in top.itertuples())
    return f"""| Player | 1st-half shots | Goals | xG | Raw per 100 | Model forecast per 100 | 2nd-half shots | Goals | xG | Actual per 100 |
|---|---|---|---|---|---|---|---|---|---|
{rows}"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-fit", action="store_true", help="use the saved first-half posteriors; fit only missing ones")
    args = parser.parse_args()

    con = connect(read_only=True)
    shots = load_shots(con)
    con.close()
    X = first_half_inputs(shots)
    def get(name, volume_prior):
        if args.no_fit and posterior_path(name).exists():
            return az.from_netcdf(posterior_path(name))
        return fit_first_half(shots, X, volume_prior)

    idata, idata_v = get(FIT_NAME, False), get(VOLUME_FIT_NAME, True)
    d, d_v = diagnostics(idata), diagnostics(idata_v)
    for name, dd in [(FIT_NAME, d), (VOLUME_FIT_NAME, d_v)]:
        print(f"[{name}] max R-hat {dd['max_rhat']:.4f}, min ESS bulk {dd['min_ess_bulk']:.0f} / tail "
              f"{dd['min_ess_tail']:.0f}, divergences {dd['divergences']}", flush=True)
    sigma = idata.posterior["sigma"].values.ravel()
    gamma = idata_v.posterior["gamma"].values.ravel()

    table = player_table(shots, X, idata, idata_v)
    established = table[table["shots_1"] >= MIN_SHOTS]
    methods = tuple(METHODS)
    scores_all, scores_est = compare(table, methods), compare(established, methods)
    slope, slope_low, slope_high, model_slope = carry_over_interval(established)
    volume_slope = carry_over(established, "raw_per100_1", "model_volume_per100_2")
    group = group_level(established)
    REPORTS_DIR.mkdir(exist_ok=True)
    plot_backtest(established, REPORTS_DIR / "backtest.png")

    halves = shots.groupby("half").agg(matches=("match_id", "nunique"), shots=("shot_id", "size"),
                                       goals=("is_goal", "sum"))
    headline = f"""Fitted on the first half of 2015/16 only ({int(halves.loc['first', 'matches']):,} matches,
{int(halves.loc['first', 'shots']):,} shots) and tested on the second half ({int(halves.loc['second', 'matches']):,} matches,
{int(halves.loc['second', 'shots']):,} shots). First-half fit: max R-hat {d['max_rhat']:.4f}, {d['divergences']} divergences;
σ {sigma.mean():.3f} (90% interval {np.quantile(sigma, 0.05):.3f} to {np.quantile(sigma, 0.95):.3f}).

{comparison_markdown(scores_est, len(established))}

Players with at least {MIN_SHOTS} first-half shots. **Carry-over:** of a player's first-half over-performance
(goals − xG per shot), a share of **{slope:.2f}** showed up in the second half (90% interval {slope_low:.2f} to
{slope_high:.2f}). The raw record assumes 1; the model's forecasts assumed {model_slope:.2f}, and the model with the
shot-volume prior {volume_slope:.2f}. As a group, these players scored {signed(group['actual'])} goals per 100
second-half shots above an average finisher; the model forecast {signed(group['model'])}, and the model with the
shot-volume prior {signed(group['model_volume'])}.

**Shot-volume prior (M10):** finishing skill rises by γ = {gamma.mean():+.3f} log-odds per SD of first-half shot
volume (90% interval {np.quantile(gamma, 0.05):+.3f} to {np.quantile(gamma, 0.95):+.3f}). Fit: max R-hat
{d_v['max_rhat']:.4f}, {d_v['divergences']} divergences."""

    text = f"""# Back-test: does the finishing estimate predict the future?

Generated by `python -m src.backtest`. Do not edit by hand.

{headline}

## Every player with shots in both halves

{comparison_markdown(scores_all, len(table))}

## The ten best first-half records, and what happened next

{demo_markdown(established)}

## How to read this

Each method forecasts a player's second-half goals above xG, given the shots he actually took.
RMSE is the typical forecast error in goals. "MSE minus model's" above zero means the method forecast
worse than the model; its interval comes from resampling players, and an interval that includes zero
means the data can't tell the two apart.
"""
    (REPORTS_DIR / "backtest.md").write_text(text, encoding="utf-8")
    write_readme_block("BACKTEST", headline)
    print(scores_all.round(4).to_string(index=False))
    print(scores_est.round(4).to_string(index=False))
    print(f"carry-over {slope:.3f} [{slope_low:.3f}, {slope_high:.3f}], model assumed {model_slope:.3f}, "
          f"volume model {volume_slope:.3f}; group per 100: {group}; gamma {gamma.mean():+.3f}")
    print("wrote reports/backtest.md, reports/backtest.png and the BACKTEST block of README.md")


if __name__ == "__main__":
    main()
