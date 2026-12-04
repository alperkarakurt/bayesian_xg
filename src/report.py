"""Finishing-skill estimates per player, the shrinkage plot, and scout reports.

Reads the full-fit posterior (data/posterior_full.nc) and writes:
    reports/finishing_skill.csv     every player with at least 30 non-penalty shots
    reports/shrinkage.png           raw over-performance against the model's estimate
    reports/players/*.html          one page each for the top 10 and bottom 10 finishers
    reports/players/index.html      the list of those 20, with links
    README.md                       the FINISHERS block (sigma, shrinkage, top 10)

Usage:
    python -m src.report
"""

import base64
import html
import io
import re
import unicodedata

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window
import arviz as az  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import REPORTS_DIR, connect, write_readme_block  # noqa: E402
from src.design import model_inputs  # noqa: E402
from src.model import posterior_path, xg_numpy  # noqa: E402
from src.pitch import draw_half_pitch  # noqa: E402

MIN_SHOTS = 30
N_PAGES = 10  # top and bottom
PLAYERS_DIR = REPORTS_DIR / "players"

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
                     "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2,
                     "ytick.color": INK_2, "axes.edgecolor": AXIS})


# ---------- estimates ----------

def player_estimates(shots, X, idata, min_shots=MIN_SHOTS):
    """One row per player with at least min_shots shots, every number from the posterior.

    For each posterior draw d and each of the player's shots i:
        average finisher   p0 = sigmoid(intercept_d + X_i·beta_d)
        this player        p1 = sigmoid(intercept_d + X_i·beta_d + theta_d)
    Goals above an average finisher per 100 shots, for draw d, is 100 · mean_i(p1 - p0).
    It is measured on the player's own shots, so it accounts for the chances they get.
    """
    post = idata.posterior.stack(sample=("chain", "draw"))
    intercepts = post["intercept"].values
    betas = post["beta"].sel(feature=list(X.columns)).values
    rows = []
    for player_id, idx in shots.groupby("player_id").groups.items():
        n = len(idx)
        if n < min_shots:
            continue
        theta = post["theta"].sel(player=player_id).values          # (draws,)
        p0 = xg_numpy(X.loc[idx], intercepts, betas)                  # (shots, draws)
        p1 = xg_numpy(X.loc[idx], intercepts + theta, betas)          # theta shifts the log-odds
        per100 = 100 * (p1 - p0).mean(axis=0)                         # (draws,)
        goals = int(shots.loc[idx, "is_goal"].sum())
        expected = float(p0.sum(axis=0).mean())                       # avg finisher's goals, posterior mean
        rows.append({
            "player_id": player_id,
            "player_name": shots.loc[idx[0], "player_name"],
            "shots": n,
            "goals": goals,
            "expected_goals_avg_finisher": expected,
            "raw_above_per100": 100 * (goals - expected) / n,
            "theta_mean": theta.mean(),
            "theta_5": np.quantile(theta, 0.05),
            "theta_95": np.quantile(theta, 0.95),
            "above_per100_mean": per100.mean(),
            "above_per100_5": np.quantile(per100, 0.05),
            "above_per100_95": np.quantile(per100, 0.95),
            "p_better": float((theta > 0).mean()),
        })
    est = pd.DataFrame(rows).sort_values("theta_mean", ascending=False).reset_index(drop=True)
    est.insert(0, "rank", np.arange(1, len(est) + 1))
    return est


def player_teams(con):
    """Each player's team(s) and league(s), most shots first (some moved in January).

    Both lists are sorted the same way, by shots and then by name, so a player who
    moved between leagues gets the leagues in the same order as the teams, every run.
    """
    teams = con.sql("""
        SELECT player_id, string_agg(team, ' / ' ORDER BY n DESC, team) AS team
        FROM (SELECT player_id, team, count(*) AS n FROM features GROUP BY ALL)
        GROUP BY player_id
    """).df()
    leagues = con.sql("""
        SELECT player_id, string_agg(league, ' / ' ORDER BY n DESC, league) AS league
        FROM (SELECT player_id, league, count(*) AS n FROM features GROUP BY ALL)
        GROUP BY player_id
    """).df()
    return teams.merge(leagues, on="player_id")


# ---------- words ----------

def signed(v):
    """A number with its sign and one decimal; never shows "-0.0" for a value that rounds to zero."""
    text = f"{v:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text


def confidence_percent(p):
    """A probability as a whole percentage, never claiming certainty."""
    if p > 0.99:
        return "more than 99"
    return str(round(100 * p))


def sentences(name, shots, goals, expected, p_better, est, low, high):
    """Three plain-English sentences a scout can read in 30 seconds. Name, never pronouns."""
    first = f"In 2015/16, {name} took {shots} non-penalty shots and scored {goals}."
    second = f"An average finisher with the same chances would have scored about {expected:.1f}."
    if p_better >= 0.5:
        direction, confidence = "better", confidence_percent(p_better)
    else:
        direction, confidence = "worse", confidence_percent(1 - p_better)
    third = (f"We're {confidence}% confident {name} finishes {direction} than average: our best estimate is "
             f"{signed(est)} goals per 100 shots, and the true figure is likely between {signed(low)} and {signed(high)}.")
    return [first, second, third]


def row_sentences(row):
    return sentences(row.player_name, row.shots, row.goals, row.expected_goals_avg_finisher, row.p_better,
                     row.above_per100_mean, row.above_per100_5, row.above_per100_95)


# ---------- figures ----------

def png_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def shrinkage_plot(est, path):
    """Raw over-performance (x) against the model's estimate (y), same units on both axes."""
    fig, ax = plt.subplots(figsize=(7.4, 6.6))
    x, y = est["raw_above_per100"], est["above_per100_mean"]
    lim = np.ceil(max(x.abs().max(), y.abs().max())) + 2
    ax.plot([-lim, lim], [-lim, lim], color=INK_2, lw=0.8, zorder=1)
    ax.text(lim * 0.62, lim * 0.62, "no shrinkage (y = x)", rotation=45, rotation_mode="anchor",
            ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.axhline(0, color=AXIS, lw=0.8, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=0)
    ax.scatter(x, y, s=dot_size(est["shots"]), color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.6, zorder=3)
    for n in [30, 100, 175]:  # size key
        ax.scatter([], [], s=dot_size(n), color=BLUE, alpha=0.55, edgecolor="white", label=f"{n} shots")
    ax.legend(loc="lower right", frameon=False, fontsize=8, labelcolor=INK_2, labelspacing=1.2, borderpad=1.2)

    # Four players: the model's best and worst, and the best and worst raw records.
    # Offsets (points) are set by hand so the labels sit in empty parts of the plot.
    labelled = [(est.iloc[0], (0, 40), "center"), (est.loc[x.idxmax()], (-5, -48), "right"),
                (est.iloc[-1], (0, -34), "center"), (est.loc[x.idxmin()], (0, 34), "center")]
    for row, offset, ha in labelled:
        ax.annotate(f"{row.player_name}, {row.shots} shots", (row.raw_above_per100, row.above_per100_mean),
                    xytext=offset, textcoords="offset points", ha=ha, va="center", fontsize=8, color=INK,
                    bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85},
                    arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.6, "shrinkA": 0, "shrinkB": 3})

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("raw: (goals − xG) per 100 shots")
    ax.set_ylabel("model estimate: goals above an average finisher per 100 shots")
    ax.set_title("Partial pooling: raw finishing records shrink toward average\n"
                 f"{len(est)} players with at least {MIN_SHOTS} non-penalty shots, 2015/16",
                 loc="left", fontsize=11, fontweight="bold", color=INK)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def dot_size(shots):
    return np.asarray(shots) * 0.9


def shot_map(player_shots):
    """Every non-penalty shot: goals in blue, misses as grey rings, size = xG."""
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    draw_half_pitch(ax)
    size = 20 + 500 * player_shots["xg"]
    misses, goals = player_shots[player_shots["is_goal"] == 0], player_shots[player_shots["is_goal"] == 1]
    ax.scatter(misses["y"], misses["x"].clip(upper=120), s=size[misses.index], facecolor="none",
               edgecolor=MUTED, linewidth=1.0, zorder=3)
    ax.scatter(goals["y"], goals["x"].clip(upper=120), s=size[goals.index], facecolor=BLUE,
               edgecolor="white", linewidth=1.0, zorder=4)
    # Legend entries are empty scatters, so the key has fixed sizes and draws nothing on the pitch.
    ax.scatter([], [], s=60, facecolor=BLUE, edgecolor="white", label="Goal")
    ax.scatter([], [], s=60, facecolor="none", edgecolor=MUTED, label="Miss")
    for xg in [0.05, 0.2, 0.5]:
        ax.scatter([], [], s=20 + 500 * xg, facecolor="none", edgecolor=MUTED, label=f"xG {xg:g}")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=8,
              labelcolor=INK_2, handletextpad=0.3, columnspacing=1.2)
    return png_base64(fig)


def interval_bar(row, axis_range):
    """The estimate as a dot and its 90% range as one bar, on the same axis for every player."""
    fig, ax = plt.subplots(figsize=(6.4, 1.5))
    low, high, mean = row.above_per100_5, row.above_per100_95, row.above_per100_mean
    ax.axvline(0, color=INK_2, lw=1)
    ax.text(0, 0.62, "average finisher", ha="center", va="bottom", fontsize=8, color=INK_2)
    ax.plot([low, high], [0, 0], color=BLUE, lw=8, solid_capstyle="round", alpha=0.35)
    ax.plot([mean], [0], "o", color=BLUE, ms=10, mec="white", mew=1.5)
    ax.annotate(signed(mean), (mean, 0), xytext=(0, -14), textcoords="offset points",
                ha="center", va="top", fontsize=9, color=INK, fontweight="bold")
    for v, ha in [(low, "right"), (high, "left")]:
        ax.annotate(signed(v), (v, 0), xytext=(-8 if ha == "right" else 8, 0), textcoords="offset points",
                    ha=ha, va="center", fontsize=8, color=INK_2)
    ax.set_xlim(*axis_range)
    ax.set_ylim(-1, 1)
    ax.set_yticks([])
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.set_xlabel("← worse        goals above an average finisher, per 100 shots        better →")
    return png_base64(fig)


# ---------- pages ----------

CSS = """
body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: #191919; background: #f9f9f9;
       margin: 0; padding: 32px 16px; }
main { max-width: 760px; margin: 0 auto; background: #ffffff; padding: 28px 32px; border-radius: 8px;
       border: 1px solid rgba(11,11,11,0.10); }
h1 { font-size: 26px; margin: 0 0 4px; }
h2 { font-size: 15px; margin: 28px 0 8px; }
.sub { color: #666666; margin: 0 0 20px; }
.summary p { font-size: 17px; line-height: 1.55; margin: 0 0 10px; }
img { max-width: 100%; display: block; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #e7e7e7; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.note { color: #666666; font-size: 13px; line-height: 1.5; margin-top: 24px; }
a { color: #1b64be; }
"""


def page(title, body):
    return (f"<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{html.escape(title)}</title>\n<style>{CSS}</style>\n</head>\n"
            f"<body>\n<main>\n{body}\n</main>\n</body>\n</html>\n")


NOTE = (f"How to read this: xG is the chance an average finisher scores a shot, from a model fitted to "
        f"every non-penalty shot in the 2015/16 Premier League, La Liga, Serie A and Ligue 1 "
        f"(StatsBomb open data). The finishing estimate compares this player with an average finisher "
        f"on the same shots, and is pulled toward average when the evidence is thin. "
        f"Ranges are 90%: the true figure falls inside nine times out of ten.")


def player_page(row, player_shots, axis_range, n_players):
    name = html.escape(row.player_name)
    summary = "".join(f"<p>{html.escape(s)}</p>" for s in row_sentences(row))
    estimate = f"{signed(row.above_per100_mean)} (90% range {signed(row.above_per100_5)} to {signed(row.above_per100_95)})"
    table = f"""<table>
<tr><th>Non-penalty shots</th><td class="num">{row.shots}</td></tr>
<tr><th>Goals</th><td class="num">{row.goals}</td></tr>
<tr><th>Goals an average finisher would score from these shots</th><td class="num">{row.expected_goals_avg_finisher:.1f}</td></tr>
<tr><th>Raw record: goals above an average finisher, per 100 shots</th><td class="num">{signed(row.raw_above_per100)}</td></tr>
<tr><th>Model estimate, allowing for luck: per 100 shots</th><td class="num">{estimate}</td></tr>
<tr><th>Chance of finishing better than average</th><td class="num">{100 * row.p_better:.0f}%</td></tr>
<tr><th>Rank by finishing skill</th><td class="num">{row.rank} of {n_players}</td></tr>
</table>"""
    body = f"""<p><a href="index.html">← All reports</a></p>
<h1>{name}</h1>
<p class="sub">{html.escape(row.team)} · {html.escape(row.league)} · 2015/16</p>
<div class="summary">{summary}</div>
<h2>Finishing: goals above an average finisher, per 100 shots</h2>
<img alt="Estimate {estimate}" src="data:image/png;base64,{interval_bar(row, axis_range)}">
<h2>Shot map</h2>
<img alt="Shot map of {name}'s non-penalty shots" src="data:image/png;base64,{shot_map(player_shots)}">
<h2>The numbers</h2>
{table}
<p class="note">The raw record treats every goal above expectation as skill. The model estimate is
pulled toward average, more so when there are fewer shots, because over one season a lot of the
raw record is luck. {html.escape(NOTE)}</p>"""
    return page(f"{row.player_name}: finishing report", body)


def index_page(top, bottom, files, n_players):
    def rows(df):
        return "\n".join(
            f"<tr><td class=\"num\">{r.rank}</td><td><a href=\"{files[r.player_id]}\">{html.escape(r.player_name)}</a></td>"
            f"<td>{html.escape(r.team)}</td><td class=\"num\">{r.shots}</td><td class=\"num\">{r.goals}</td>"
            f"<td class=\"num\">{r.expected_goals_avg_finisher:.1f}</td><td class=\"num\">{signed(r.above_per100_mean)}</td>"
            f"<td class=\"num\">{signed(r.above_per100_5)} to {signed(r.above_per100_95)}</td>"
            f"<td class=\"num\">{100 * r.p_better:.0f}%</td></tr>" for r in df.itertuples())
    header = ("<tr><th class=\"num\">Rank</th><th>Player</th><th>Team</th><th class=\"num\">Shots</th>"
              "<th class=\"num\">Goals</th><th class=\"num\">Average finisher</th>"
              "<th class=\"num\">Per 100 shots</th><th class=\"num\">90% range</th>"
              "<th class=\"num\">Chance better</th></tr>")
    body = f"""<h1>Finishing reports, 2015/16</h1>
<p class="sub">The 10 best and 10 worst finishers among the {n_players} players with at least {MIN_SHOTS} non-penalty shots,
ranked by the model's estimate of finishing skill.</p>
<h2>Best finishers</h2>
<table>{header}
{rows(top)}</table>
<h2>Worst finishers</h2>
<table>{header}
{rows(bottom)}</table>
<p class="note">"Average finisher": the goals an average finisher would score from the same shots.
"Per 100 shots": the model's estimate of goals above an average finisher, per 100 shots.
The rank is by finishing skill itself (the model's θ, a shift in the log-odds of scoring), which does
not depend on how good a player's chances are. Goals per 100 shots does: the same skill adds more
goals to good chances than to poor ones. That is why the per-100 column is not always in rank order.
{html.escape(NOTE)} Every player with at least {MIN_SHOTS} shots is in
<a href="../finishing_skill.csv">finishing_skill.csv</a>.</p>"""
    return page("Finishing reports, 2015/16", body)


def rank_note(top):
    """Why "per 100 shots" is not in rank order, with the first real case in the table.

    The rank is by θ, a shift in log-odds. Goals per 100 shots applies θ to the player's own
    chances, and the same shift in log-odds adds more goals to better chances, so a player
    with better chances can show more per 100 shots despite a lower θ.
    """
    note = ("The rank is by finishing skill θ, which does not depend on how good a player's chances are. "
            "Goals per 100 shots does: the same skill adds more goals to good chances than to poor ones.")
    rows = list(top.itertuples())
    for i, lower in enumerate(rows):
        above = [r for r in rows[:i] if r.above_per100_mean < lower.above_per100_mean]
        if above:
            names = " and ".join(r.player_name for r in above)
            chances = ", ".join(f"{r.player_name} {r.expected_goals_avg_finisher / r.shots:.2f}" for r in above)
            return (f"{note} {lower.player_name} ranks below {names} but shows more per 100 shots, because "
                    f"{lower.player_name}'s chances were better: an average finisher would score "
                    f"{lower.expected_goals_avg_finisher / lower.shots:.2f} goals a shot from them ({chances}).")
    return note


def readme_block(est, sigma, files):
    """README block: the spread of finishing skill, how much the data can say, and the top 10."""
    s_mean, s_low, s_high = sigma.mean(), np.quantile(sigma, 0.05), np.quantile(sigma, 0.95)
    ten_percent = 1 / (1 + np.exp(-(np.log(0.1 / 0.9) + s_mean)))  # a 10% chance, one SD better finisher
    excludes_zero = int(((est["above_per100_5"] > 0) | (est["above_per100_95"] < 0)).sum())
    rows = "\n".join(
        f"| {r.rank} | [{r.player_name}](reports/players/{files[r.player_id]}) | {r.team} | {r.shots} | {r.goals} "
        f"| {r.expected_goals_avg_finisher:.1f} | {signed(r.above_per100_mean)} ({signed(r.above_per100_5)} to "
        f"{signed(r.above_per100_95)}) | {100 * r.p_better:.0f}% |"
        for r in est.head(N_PAGES).itertuples())
    return f"""- **Spread of finishing skill between players (σ, log-odds):** {s_mean:.3f}, 90% interval
  {s_low:.3f} to {s_high:.3f}. A finisher one SD better than average turns a 10% chance into {100 * ten_percent:.1f}%.
- **{len(est)} players** have at least {MIN_SHOTS} non-penalty shots. Their raw records (goals minus xG per
  100 shots) have an SD of {est["raw_above_per100"].std():.2f}; the model's estimates, {est["above_per100_mean"].std():.2f}.
- **Players whose 90% range for goals above average excludes zero:** {excludes_zero} of {len(est)}.
- **At least 90% likely to be better than average:** {int((est["p_better"] >= 0.9).sum())}.
  **At least 90% likely to be worse:** {int((est["p_better"] <= 0.1).sum())}.

Top {N_PAGES} by the model's estimate of finishing skill. "Average finisher" is the goals an average
finisher would score from the same shots; "per 100 shots" is the estimated goals above that, with its
90% range.

| Rank | Player | Team | Shots | Goals | Average finisher | Per 100 shots | Chance better |
|---|---|---|---|---|---|---|---|
{rows}

{rank_note(est.head(N_PAGES))}"""


# ---------- helpers ----------

def slug(name):
    """A file name from a player name: ASCII letters and digits joined by hyphens."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]+", "-", ascii_name.lower()).strip("-")


def main():
    con = connect(read_only=True)
    shots, X, _ = model_inputs(con)
    teams = player_teams(con)
    con.close()
    idata = az.from_netcdf(posterior_path("full"))

    est = player_estimates(shots, X, idata).merge(teams, on="player_id", how="left")
    REPORTS_DIR.mkdir(exist_ok=True)
    est.to_csv(REPORTS_DIR / "finishing_skill.csv", index=False, float_format="%.4f")
    shrinkage_plot(est, REPORTS_DIR / "shrinkage.png")
    print(f"{len(est)} players with at least {MIN_SHOTS} shots -> reports/finishing_skill.csv, reports/shrinkage.png")

    # Each shot's xG (theta = 0), averaged over the posterior, sizes the shot-map markers.
    post = idata.posterior.stack(sample=("chain", "draw"))
    shots["xg"] = 0.0
    top, bottom = est.head(N_PAGES), est.tail(N_PAGES).iloc[::-1]
    chosen = pd.concat([top, bottom])
    in_chosen = shots["player_id"].isin(chosen["player_id"])
    shots.loc[in_chosen, "xg"] = xg_numpy(X[in_chosen], post["intercept"].values,
                                          post["beta"].sel(feature=list(X.columns)).values).mean(axis=1)

    # One axis range for every interval bar, so pages can be compared by eye.
    edge = max(chosen["above_per100_5"].abs().max(), chosen["above_per100_95"].abs().max())
    axis_range = (-np.ceil(edge + 1), np.ceil(edge + 1))

    PLAYERS_DIR.mkdir(exist_ok=True)
    for old in PLAYERS_DIR.glob("*.html"):
        old.unlink()  # the top and bottom 10 can change between runs
    files = {}
    for row in chosen.itertuples():
        name = slug(row.player_name)
        if f"{name}.html" in files.values():
            name = f"{name}-{row.player_id}"  # two players with the same name
        files[row.player_id] = f"{name}.html"
        player_shots = shots[shots["player_id"] == row.player_id]
        (PLAYERS_DIR / files[row.player_id]).write_text(player_page(row, player_shots, axis_range, len(est)), encoding="utf-8")
    (PLAYERS_DIR / "index.html").write_text(index_page(top, bottom, files, len(est)), encoding="utf-8")
    print(f"wrote {len(files)} player pages and reports/players/index.html")
    write_readme_block("FINISHERS", readme_block(est, idata.posterior["sigma"].values.ravel(), files))
    print("updated the FINISHERS block in README.md")


if __name__ == "__main__":
    main()
