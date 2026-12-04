"""Score every model on the same test shots.

Writes reports/metrics.md (log loss, Brier score, predicted vs actual goals),
reports/calibration.png (a 10-bin calibration curve per model), and the DATA
and METRICS blocks of README.md.

Usage:
    python -m src.evaluate
"""

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import REPORTS_DIR, connect, table_exists, write_readme_block

# Table rows, in order. "Constant rate" predicts the training goal rate for
# every shot: the score a model gets by knowing nothing about the shot.
MODELS = ["Constant rate", "Baseline, M3 features", "Baseline", "StatsBomb", "Bayesian"]
MODEL_LABELS = {
    "Constant rate": "Constant rate (training goal rate for every shot)",
    "Baseline, M3 features": "Baseline, without the M7 features (logistic regression)",
    "Baseline": "Baseline (logistic regression)",
    "StatsBomb": "StatsBomb xG",
    "Bayesian": "Bayesian, population xG (θ = 0)",
}

# Each model keeps its colour and marker on every chart, whichever models are present.
STYLE = {
    "Baseline": {"color": "#257de0", "marker": "o"},
    "StatsBomb": {"color": "#f47230", "marker": "s"},
    "Bayesian": {"color": "#00b894", "marker": "^"},
}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
N_BINS = 10


# ---------- metrics ----------

def log_loss(y, p):
    """Average of -log(probability the model gave to what actually happened).

    A goal predicted at 0.2 costs -log(0.2) = 1.61; a miss predicted at 0.2
    costs -log(0.8) = 0.22. Lower is better. Confident mistakes cost the most.
    """
    p = np.clip(p, 1e-15, 1 - 1e-15)  # log(0) is -infinity
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_score(y, p):
    """Mean squared gap between the predicted probability and the outcome (0 or 1). Lower is better."""
    return float(np.mean((p - y) ** 2))


def calibration_bins(y, p, n_bins=N_BINS):
    """Split shots into n_bins equal-count bins by predicted probability.

    Returns the mean prediction and the actual goal rate in each bin. Equal-count
    bins, because most shots have xG below 0.1: equal-width bins would put most
    shots in the first bin and leave the others nearly empty.
    """
    bins = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
    table = pd.DataFrame({"bin": bins, "p": p, "goal": y})
    return table.groupby("bin").agg(predicted=("p", "mean"), actual=("goal", "mean"), shots=("p", "size"))


# ---------- data ----------

def load_predictions(con):
    """One row per (test shot, model): the outcome and that model's probability."""
    model_rows = ""
    if table_exists(con, "test_predictions"):
        model_rows = """
        UNION ALL
        SELECT t.shot_id, t.is_goal, tp.model, tp.p
        FROM test t JOIN test_predictions tp USING (shot_id)"""
    return con.sql(f"""
        WITH test AS (
            SELECT f.shot_id, f.is_goal, f.statsbomb_xg
            FROM features f JOIN split s USING (match_id)
            WHERE s.split = 'test'
        ),
        train_rate AS (
            SELECT avg(f.is_goal) AS rate
            FROM features f JOIN split s USING (match_id)
            WHERE s.split = 'train'
        )
        SELECT t.shot_id, t.is_goal, 'Constant rate' AS model, r.rate AS p
        FROM test t CROSS JOIN train_rate r
        UNION ALL
        SELECT t.shot_id, t.is_goal, 'StatsBomb', t.statsbomb_xg
        FROM test t
        {model_rows}
    """).df()


def split_summary(con):
    return con.sql("""
        SELECT s.split,
               count(DISTINCT s.match_id) AS matches,
               count(f.shot_id) AS shots,
               sum(f.is_goal)::INT AS goals
        FROM split s JOIN features f USING (match_id)
        GROUP BY s.split
    """).df().set_index("split")


# ---------- outputs ----------

def metrics_table(predictions):
    rows = []
    for model in MODELS:
        m = predictions[predictions["model"] == model]
        if m.empty:
            rows.append({"Model": model, "Log loss": "pending", "Brier score": "pending",
                         "Predicted goals": "pending", "Actual goals": "pending"})
            continue
        y, p = m["is_goal"].to_numpy(), m["p"].to_numpy()
        rows.append({
            "Model": model,
            "Log loss": f"{log_loss(y, p):.4f}",
            "Brier score": f"{brier_score(y, p):.4f}",
            # If the model is right, the actual total varies around the prediction
            # with this SD (each shot is its own coin flip with probability p).
            "Predicted goals": f"{p.sum():.1f} ± {np.sqrt(np.sum(p * (1 - p))):.1f}",
            "Actual goals": f"{int(y.sum())}",
        })
    return pd.DataFrame(rows)


def to_markdown(table):
    """A pandas table as a Markdown table (no extra dependency needed)."""
    lines = ["| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in table.itertuples(index=False)]
    return "\n".join(lines)


def metrics_body(table, splits, leagues):
    """The metrics table and how to read it: the body of reports/metrics.md and of the README block."""
    train, test = splits.loc["train"], splits.loc["test"]
    pct_shots = 100 * test["shots"] / splits["shots"].sum()
    return f"""Leagues: {", ".join(leagues)} (2015/16), non-penalty shots.
The split is by match: {int(train["matches"]):,} training matches ({int(train["shots"]):,} shots) and
{int(test["matches"]):,} test matches ({int(test["shots"]):,} shots, {int(test["goals"]):,} goals, {pct_shots:.1f}% of all shots).
No match has shots in both sets.

{to_markdown(table.assign(Model=table["Model"].map(MODEL_LABELS)))}

Lower log loss and Brier score are better. Predicted goals is the sum of a model's
probabilities over the test shots, ± one standard deviation of the actual total if the
model were exactly right: sqrt(sum of p(1 - p)). A gap of one or two SDs between predicted
and actual goals is ordinary chance; a much larger gap means the model is miscalibrated.
"""


def write_metrics(table, splits, leagues):
    text = ("# Test-set metrics\n\nGenerated by `python -m src.evaluate`. Do not edit by hand.\n\n"
            + metrics_body(table, splits, leagues))
    path = REPORTS_DIR / "metrics.md"
    path.write_text(text, encoding="utf-8")
    return path


def data_summary(con):
    """Matches, non-penalty shots and goals, and penalties, per league."""
    return con.sql("""
        WITH m AS (SELECT league, count(*) AS matches FROM matches GROUP BY league),
             f AS (SELECT league, count(*) AS shots, sum(is_goal)::INT AS goals FROM features GROUP BY league),
             pen AS (SELECT league, count(*) AS penalties, count_if(is_goal)::INT AS penalty_goals
                     FROM shots WHERE shot_type = 'Penalty' GROUP BY league)
        SELECT league, matches::INT AS matches, shots::INT AS shots, goals, penalties::INT AS penalties, penalty_goals
        FROM m JOIN f USING (league) JOIN pen USING (league)
        ORDER BY league
    """).df()


def data_block(summary):
    """README block: what the models are fitted to, and the penalty conversion rate."""
    total = summary.drop(columns="league").sum()
    rows = [f"| {r.league} | {r.matches:,} | {r.shots:,} | {r.goals:,} | {100 * r.goals / r.shots:.1f}% |"
            for r in summary.itertuples()]
    rows.append(f"| **All four** | **{total['matches']:,}** | **{total['shots']:,}** | **{total['goals']:,}** "
                f"| **{100 * total['goals'] / total['shots']:.1f}%** |")
    return f"""| League | Matches | Non-penalty shots | Goals | Goal rate |
|---|---|---|---|---|
{chr(10).join(rows)}

Penalties are handled separately and are not in any model: there were {total['penalties']:,} in these
matches, and {total['penalty_goals']:,} were scored ({100 * total['penalty_goals'] / total['penalties']:.1f}%).
Own goals are not shots, so they are not counted either."""


def plot_calibration(predictions):
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    top = 0
    ends = []  # (label, x, y) of each line's last point, labelled after the loop
    for model in ["Baseline", "StatsBomb", "Bayesian"]:
        m = predictions[predictions["model"] == model]
        if m.empty:
            continue
        bins = calibration_bins(m["is_goal"].to_numpy(), m["p"].to_numpy())
        style = STYLE[model]
        ax.plot(bins["predicted"], bins["actual"], color=style["color"], marker=style["marker"],
                lw=2, ms=7, mec="white", mew=1.5, label=MODEL_LABELS[model], zorder=3)
        last = bins.iloc[-1]
        ends.append((model if model != "StatsBomb" else "StatsBomb xG", last["predicted"], last["actual"]))
        top = max(top, bins["predicted"].max(), bins["actual"].max())

    lim = top * 1.12
    # Direct labels at the line ends. Lines that end close together would get
    # overlapping labels, so labels are stacked at least `gap` apart vertically.
    gap = 0.035 * lim
    label_y = None
    for label, x, y in sorted(ends, key=lambda e: e[2]):
        label_y = y if label_y is None else max(y, label_y + gap)
        ax.annotate(label, (x, y), xytext=(x + 0.03 * lim, label_y), textcoords="data",
                    va="center", fontsize=9, color=INK)
    ax.plot([0, lim], [0, lim], color=INK_2, lw=0.8, zorder=1)
    # Label the diagonal halfway along, just below the line, clear of the model lines' ends.
    ax.text(lim * 0.6, lim * 0.58, "perfect calibration", rotation=45, ha="center", va="top",
            fontsize=8, color=INK_2, rotation_mode="anchor")

    # Even a perfectly calibrated model's bins scatter around the diagonal,
    # because each bin holds a limited number of shots. For a bin of n shots
    # with true probability x, the goal rate has standard error sqrt(x(1-x)/n);
    # the band is +/- 1.96 of those, where 95% of bins would land.
    shots_per_bin = predictions["shot_id"].nunique() / N_BINS
    x = np.linspace(0, lim, 200)
    half_width = 1.96 * np.sqrt(x * (1 - x) / shots_per_bin)
    ax.fill_between(x, x - half_width, x + half_width, color="#efefef", lw=0, zorder=0,
                    label=f"95% range for a perfectly calibrated model ({shots_per_bin:.0f} shots per bin)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted goal probability (mean of the bin)", color=INK_2)
    ax.set_ylabel("actual goal rate in the bin", color=INK_2)
    ax.set_title(f"Calibration on the test set ({N_BINS} equal-count bins)", loc="left",
                 fontsize=12, fontweight="bold", color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2)
    ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    path = REPORTS_DIR / "calibration.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    con = connect(read_only=True)
    predictions = load_predictions(con)
    splits = split_summary(con)
    leagues = [lg for (lg,) in con.sql("SELECT DISTINCT league FROM matches ORDER BY league").fetchall()]
    summary = data_summary(con)
    con.close()

    table = metrics_table(predictions)
    print(table.to_string(index=False))
    print("wrote", write_metrics(table, splits, leagues).relative_to(REPORTS_DIR.parent))
    print("wrote", plot_calibration(predictions).relative_to(REPORTS_DIR.parent))
    write_readme_block("DATA", data_block(summary))
    write_readme_block("METRICS", metrics_body(table, splits, leagues))
    print("updated the DATA and METRICS blocks in README.md")


if __name__ == "__main__":
    main()
