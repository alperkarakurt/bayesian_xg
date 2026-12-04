# Bayesian xG and finishing skill

Which players finish better than their chances suggest, and how sure can we be? This project
builds an expected-goals (xG) model from StatsBomb's open event data for the 2015/16 Premier League,
La Liga, Serie A and Ligue 1 seasons. It then adds a finishing-skill term for every player in a
Bayesian hierarchical model. Partial pooling keeps a player with a short hot streak from being
crowned the best finisher: each estimate is pulled toward average, harder the less evidence there
is, and every estimate comes with an interval. The outputs are a ranked table, a
shrinkage plot, and one-page scout reports written in plain English.

## Findings for MLS and Chicago Fire

<!-- SUMMARY:START -->
- **Past finishing did not predict the next MLS season.** Tested on 112 returning regulars in 2026, carrying over last season's or the whole career's record forecast worse (RMSE 5.75 and 5.22 goals) than treating everyone as average (2.35). The model, which pulls records toward average, did about as well as treating everyone as average (2.33). See [MLS](#mls-who-converts-best-next-season).
- **No MLS player is a proven finisher.** None of the 142 players with 30+ shots in 2026 has a 90% interval above average. The model's top two for 2027 are Evander and Lionel Messi (88% and 88% likely to be better than average).
- **Chicago Fire FC:** 6 players qualify. The highest ranked is Maren Haile-Selassie, 20 of 142 (66% likely better than average); none is confidently above or below average. Robert Lewandowski rates as average (50% likely better): the model has only the 48 MLS shots from 2026, and nothing from before MLS. See [Chicago Fire](#chicago-fire).
<!-- SUMMARY:END -->

The model is built and tested on four European leagues first, where StatsBomb's open data has every
shot, and then rebuilt for MLS season totals.

Every result in this README sits between `<!-- ...:START -->` and `<!-- ...:END -->` markers. The
script that computed it writes it there, so no result below is typed by hand.

## Data

<!-- DATA:START -->
| League | Matches | Non-penalty shots | Goals | Goal rate |
|---|---|---|---|---|
| La Liga | 380 | 9,071 | 945 | 10.4% |
| Ligue 1 | 377 | 8,723 | 852 | 9.8% |
| Premier League | 380 | 9,817 | 914 | 9.3% |
| Serie A | 380 | 9,877 | 858 | 8.7% |
| **All four** | **1,517** | **37,488** | **3,569** | **9.5%** |

Penalties are handled separately and are not in any model: there were 400 in these
matches, and 300 were scored (75.0%).
Own goals are not shots, so they are not counted either.
<!-- DATA:END -->

Data: [StatsBomb Open Data](https://github.com/statsbomb/open-data), read with `statsbombpy` and
stored in a local DuckDB file.

## Method

1. **Features** for every non-penalty shot:
   - distance to the centre of the goal (and its log), and the angle the goal mouth makes from the shot
     location
   - body part (foot, head, other), and a header × distance term
   - first-time, under pressure, direct free kick
   - play pattern (regular play, corner, counter and so on)
   - the type of the assisting pass (cross, through ball, cutback, other pass, or none) and its height
   - from StatsBomb's freeze frame, the snapshot of player positions at the moment of the shot: how
     many defenders stand inside the triangle between the ball and the posts, and how far the
     goalkeeper is off the goal line (with a flag for the few shots with no keeper in the picture).
2. **Split by match**, not by shot, so no match has shots in both the training and the test set.
   Continuous features are standardised with training-set means and SDs only.
3. **Baseline:** an unpenalised logistic regression on the same features.
4. **Bayesian model (PyMC, sampled with NumPyro's NUTS):**

   ```
   goal ~ Bernoulli(p),   logit(p) = intercept + X·β + θ[player]

   intercept ~ Normal(−2, 1)     β ~ Normal(0, 1)     σ ~ HalfNormal(0.5)
   z[player] ~ Normal(0, 1)      θ[player] = σ · z[player]    (non-centred)
   ```

   - **xG** is p with θ = 0: the chance that an *average finisher* scores the shot.
   - **Finishing skill** is θ, a player's shift in the log-odds of scoring.
   - The model is fitted twice:
     - on the training shots only, which gives the test-set metrics;
     - on every shot, which gives the finishing estimates.
   - A test checks that the model recovers known parameters from simulated shots.
5. **Evaluation on the test shots:**
   - log loss and Brier score, against a constant-rate model and against StatsBomb's own xG
   - predicted against actual goal totals
   - a calibration curve.

## Results

### How good is the xG model?

<!-- METRICS:START -->
Leagues: La Liga, Ligue 1, Premier League, Serie A (2015/16), non-penalty shots.
The split is by match: 1,214 training matches (29,979 shots) and
303 test matches (7,509 shots, 673 goals, 20.0% of all shots).
No match has shots in both sets.

| Model | Log loss | Brier score | Predicted goals | Actual goals |
|---|---|---|---|---|
| Constant rate (training goal rate for every shot) | 0.3020 | 0.0816 | 725.4 ± 25.6 | 673 |
| Baseline, without the M7 features (logistic regression) | 0.2516 | 0.0708 | 709.8 ± 23.4 | 673 |
| Baseline (logistic regression) | 0.2445 | 0.0689 | 708.6 ± 23.2 | 673 |
| StatsBomb xG | 0.2386 | 0.0669 | 673.0 ± 22.5 | 673 |
| Bayesian, population xG (θ = 0) | 0.2442 | 0.0689 | 701.3 ± 23.0 | 673 |

Lower log loss and Brier score are better. Predicted goals is the sum of a model's
probabilities over the test shots, ± one standard deviation of the actual total if the
model were exactly right: sqrt(sum of p(1 - p)). A gap of one or two SDs between predicted
and actual goals is ordinary chance; a much larger gap means the model is miscalibrated.
<!-- METRICS:END -->

![Calibration curves on the test set](reports/calibration.png)

<!-- DIAGNOSTICS:START -->
Sampler check (NUTS, 4 chains × 2000 draws, target_accept 0.95): train fit: max R-hat 1.0055, min bulk/tail ESS 863/709, 0 divergences; full fit: max R-hat 1.0037, min bulk/tail ESS 903/1139, 0 divergences.
<!-- DIAGNOSTICS:END -->
Details are in [reports/diagnostics.md](reports/diagnostics.md).

The two baseline rows show what the freeze-frame features, pass height and the distance terms add:
the same logistic regression without them scores clearly worse. The Bayesian model and the baseline
score almost the same as xG models: they share their features, and the priors are weak next to this
much data. The Bayesian model's value is the player term and the intervals around every estimate.
StatsBomb's xG still scores best. It uses more of the freeze frame than these two summaries, and it
may have been trained on these seasons (see Limitations).

### Who finishes better than their chances?

<!-- FINISHERS:START -->
- **Spread of finishing skill between players (σ, log-odds):** 0.119, 90% interval
  0.019 to 0.201. A finisher one SD better than average turns a 10% chance into 11.1%.
- **428 players** have at least 30 non-penalty shots. Their raw records (goals minus xG per
  100 shots) have an SD of 3.91; the model's estimates, 0.28.
- **Players whose 90% range for goals above average excludes zero:** 0 of 428.
- **At least 90% likely to be better than average:** 0.
  **At least 90% likely to be worse:** 0.

Top 10 by the model's estimate of finishing skill. "Average finisher" is the goals an average
finisher would score from the same shots; "per 100 shots" is the estimated goals above that, with its
90% range.

| Rank | Player | Team | Shots | Goals | Average finisher | Per 100 shots | Chance better |
|---|---|---|---|---|---|---|---|
| 1 | [Zlatan Ibrahimović](reports/players/zlatan-ibrahimovic.html) | Paris Saint-Germain | 142 | 31 | 19.4 | +1.6 (-0.4 to +4.6) | 85% |
| 2 | [Luis Suárez](reports/players/luis-suarez.html) | Barcelona | 134 | 37 | 25.3 | +1.8 (-0.4 to +5.3) | 86% |
| 3 | [Gareth Bale](reports/players/gareth-bale.html) | Real Madrid | 81 | 19 | 9.5 | +1.3 (-0.4 to +4.1) | 83% |
| 4 | [Gonzalo Higuaín](reports/players/gonzalo-higuain.html) | Napoli | 179 | 33 | 23.6 | +1.2 (-0.5 to +3.8) | 82% |
| 5 | [Hatem Ben Arfa](reports/players/hatem-ben-arfa.html) | OGC Nice | 87 | 12 | 5.9 | +0.6 (-0.5 to +2.2) | 75% |
| 6 | [Antoine Griezmann](reports/players/antoine-griezmann.html) | Atlético Madrid | 90 | 21 | 15.0 | +1.0 (-1.1 to +3.9) | 73% |
| 7 | [Riyad Mahrez](reports/players/riyad-mahrez.html) | Leicester City | 81 | 13 | 7.4 | +0.7 (-0.7 to +2.7) | 73% |
| 8 | [Mohamed Salah](reports/players/mohamed-salah.html) | AS Roma | 73 | 14 | 8.5 | +0.7 (-0.8 to +2.9) | 73% |
| 9 | [Sofiane Boufal](reports/players/sofiane-boufal.html) | Lille | 51 | 9 | 3.9 | +0.6 (-0.7 to +2.5) | 71% |
| 10 | [Mohamed Larbi](reports/players/mohamed-larbi.html) | Gazélec Ajaccio | 40 | 7 | 2.3 | +0.5 (-0.6 to +2.0) | 70% |

The rank is by finishing skill θ, which does not depend on how good a player's chances are. Goals per 100 shots does: the same skill adds more goals to good chances than to poor ones. Luis Suárez ranks below Zlatan Ibrahimović but shows more per 100 shots, because Luis Suárez's chances were better: an average finisher would score 0.19 goals a shot from them (Zlatan Ibrahimović 0.14).
<!-- FINISHERS:END -->

![Raw finishing records against the model's estimates](reports/shrinkage.png)

Each dot is a player. The horizontal axis is the raw record, which treats every goal above
expectation as skill. The vertical axis is the model's estimate. If the model believed every raw
record, the dots would lie on the diagonal. Instead the cloud is nearly flat: partial pooling pulls
every record toward average, and records built on few shots are pulled hardest.

### Does the finishing estimate predict the future?

The finishing estimate is a forecast: it says how much of a player's record above xG should last. The
back-test checks that claim. The season is split in time, with the first half of each league's matches
as the past and the second half as the future. The model is fitted to the past only, and each player's
goals above xG in the future are forecast three ways: every player as an average finisher, the raw
record carried over (the Sofascore reading), and the model's shrunk estimate. Each player's future
shots are taken as known, so this tests the finishing forecast, not a forecast of how many chances a
player will get.

<!-- BACKTEST:START -->
Fitted on the first half of 2015/16 only (758 matches,
18,817 shots) and tested on the second half (759 matches,
18,671 shots). First-half fit: max R-hat 1.0046, 0 divergences;
σ 0.137 (90% interval 0.016 to 0.265).

| Forecast of second-half goals above xG (132 players) | RMSE (goals) | MSE minus model's | 90% interval |
|---|---|---|---|
| Everyone finishes like an average finisher | 2.23 | +0.125 | -0.099 to +0.374 |
| First-half record carries over (goals − xG per shot) | 2.51 | +1.443 | +0.271 to +2.669 |
| Model's shrunk finishing estimate | 2.20 | — | — |
| Model with the shot-volume prior (M10) | 2.11 | -0.362 | -1.252 to +0.368 |

Players with at least 30 first-half shots. **Carry-over:** of a player's first-half over-performance
(goals − xG per shot), a share of **0.20** showed up in the second half (90% interval -0.02 to
0.39). The raw record assumes 1; the model's forecasts assumed 0.09, and the model with the
shot-volume prior 0.09. As a group, these players scored +0.7 goals per 100
second-half shots above an average finisher; the model forecast +0.2, and the model with the
shot-volume prior +1.7.

**Shot-volume prior (M10):** finishing skill rises by γ = +0.117 log-odds per SD of first-half shot
volume (90% interval +0.055 to +0.181). Fit: max R-hat
1.0047, 0 divergences.
<!-- BACKTEST:END -->

![First-half records against second-half results](reports/backtest.png)

The raw record is the clear loser: carrying a hot or cold first half forward over-forecasts both ends,
and much less of a first-half streak lasts than it assumes. The model's forecasts beat it, but over one
season their edge over treating everyone as an average finisher is within the noise, and slightly more
of a streak carried over than the model expected.

The green line tests a change to the model: centring each player's finishing skill on shot volume
instead of one common average, because players who shoot more finish slightly better. The link is
real in both data sets, and here it forecast individual players a little better, though within the
noise. But it over-forecast
the group (compare the green line with the black diamonds), and in MLS below it forecast worse, so the
rankings keep the common average. A likely reason is that volume is partly caused by finishing: a
player on a hot streak keeps getting picked and shoots more, so the fitted link includes luck that
does not repeat.

Full results, including every player with shots in both halves and the best first-half records, are in
[reports/backtest.md](reports/backtest.md).

### MLS: who converts best next season?

StatsBomb's open data has no full MLS seasons, so this part uses the free
[American Soccer Analysis](https://app.americansocceranalysis.com) API, which publishes each player's
non-penalty shots, goals and ASA's own xG for every MLS season. ASA does not publish single shots, so the
model is the same finishing model rebuilt for season totals: each player-season counts as one average
chance, a correction per season keeps ASA's xG in line with that season's scoring, and each player's
finishing skill uses the player's whole MLS career. Before ranking anyone, the same back-test as above is run
across seasons: fitted on every season before the latest, it forecasts the latest season for every
returning player.

<!-- MLS:START -->
Data: American Soccer Analysis, 2013-2026: 7,765 player-seasons,
2,593 players, 153,339 non-penalty shots. 2026 so far:
531 games (21 play-off games), the last on 2026-12-03.
Spread of finishing skill in MLS (σ, log-odds): 0.072, 90% interval 0.025
to 0.107.

**Back-test** (fitted on 2013-2025, forecasting 2026):

| Forecast of 2026 goals above xG (112 returning players with 30+ shots in 2026) | RMSE (goals) | MSE minus model's | 90% interval |
|---|---|---|---|
| Everyone finishes like an average finisher | 2.35 | +0.116 | -0.041 to +0.266 |
| Last season's record carries over (2025) | 5.75 | +27.624 | +10.837 to +50.989 |
| Career record carries over (2013-2025) | 5.22 | +21.811 | +5.674 to +45.120 |
| Model's shrunk finishing estimate | 2.33 | — | — |
| Model with the shot-volume prior (M10) | 2.54 | +1.024 | -0.001 to +2.094 |

Of a returning regular's career record above xG, a share of **-0.03** showed up in 2026
(90% interval -0.11 to 0.07); of last season's record alone, -0.03
(-0.11 to 0.06). The model's forecasts assumed 0.02, and the model with the
shot-volume prior -0.01. As a group, these regulars scored +0.9 goals per 100 shots more than
an average 2026 finisher would have from the same chances; the model forecast +0.1, and the model
with the shot-volume prior +1.9.

**Shot-volume prior (M10):** in the 2013-2025 fit, finishing skill rises by γ = +0.131
log-odds per SD of shots per season (90% interval +0.108 to
+0.155). The watch list below uses the common average.

**Watch list for 2027** (fitted on 2013-2026; 142 players with at least 30 non-penalty shots
in 2026; 0 of them have a 90% interval for θ above zero):

| Rank | Player | 2026 team | Career shots | Goals | Average finisher | Raw per 100 | Odds vs average (90% range) | Model per 100 | Chance better | 2026 shots |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Evander | FC Cincinnati | 401 | 50 | 31.0 | +4.7 | ×1.09 (×0.98 to ×1.27) | +0.7 | 88% | 107 |
| 2 | Lionel Messi | Inter Miami CF | 482 | 80 | 60.2 | +4.1 | ×1.08 (×0.98 to ×1.24) | +0.9 | 88% | 185 |
| 3 | Dejan Joveljic | Sporting Kansas City / Seattle Sounders FC | 308 | 63 | 48.3 | +4.8 | ×1.07 (×0.96 to ×1.22) | +0.8 | 82% | 76 |
| 4 | Christian Ramírez | Austin FC | 327 | 68 | 55.3 | +3.9 | ×1.06 (×0.95 to ×1.20) | +0.8 | 78% | 35 |
| 5 | Facundo Torres | Austin FC | 234 | 35 | 24.2 | +4.6 | ×1.05 (×0.94 to ×1.20) | +0.5 | 75% | 41 |
<!-- MLS:END -->

![MLS back-test: past finishing records against the next season](reports/mls_backtest.png)

The back-test is the main result. In MLS, neither last season's finishing record nor a whole career's
predicted the following season: forecasting from either did far worse than assuming everyone is
average. In the chart, the forecasts from past records (orange) climb steeply, but what happened
(black) stays roughly flat and close to the model's forecast (blue). The model, which pulls almost every
record back to average, did as well as assuming everyone is average, and no better by a margin the data
can confirm. One thing it missed: as a group, the regular shooters finished a little above the
league-wide average, while the model forecast them close to it. Centring skill on shot volume (the green
line) overcorrects: it forecast the regulars well above what happened, and forecast individual players
worse than the common average did.

![Top MLS finishers by the model](reports/mls_top15.png)

The watch list is the model's best guess at who converts best, but the gaps between its top players are
small and none is confidently better than average. One caveat: ASA's xG ran high in the two latest
seasons. The correction per season fixes the overall level, but not any change in how ASA's model values
different kinds of shots.

The [full ranking](reports/mls_finishing_2026.csv) is a CSV file, and the details,
including the back-test for every returning player, in [reports/mls.md](reports/mls.md). MLS data:
American Soccer Analysis, licensed CC BY-SA 4.0; the derived MLS tables are shared under the same
licence.

### Chicago Fire

<!-- FIRE:START -->
Chicago Fire FC has 6 players with at least 30 non-penalty shots in 2026. Their rank among all
142 such players, by the same model as the watch list (whole MLS careers, 2013-2026):

| Rank (of 142) | Player | Position | 2026 shots | 2026 goals | Career shots | Average finisher | Odds vs average (90% range) | Chance better | Note |
|---|---|---|---|---|---|---|---|---|---|
| 20 | Maren Haile-Selassie | W | 69 | 14 | 158 | 20.0 | ×1.03 (×0.92 to ×1.17) | 66% |  |
| 39 | Philip Zinckernagel | W | 102 | 6 | 180 | 17.6 | ×1.02 (×0.91 to ×1.15) | 58% |  |
| 83 | Hugo Cuypers | ST | 36 | 11 | 195 | 36.9 | ×1.00 (×0.89 to ×1.12) | 50% |  |
| 84 | Anton Salétros | CM | 38 | 2 | 38 | 2.0 | ×1.00 (×0.88 to ×1.13) | 50% | new to MLS |
| 88 | Robert Lewandowski | ST | 48 | 7 | 48 | 7.4 | ×1.00 (×0.88 to ×1.13) | 50% | new to MLS |
| 108 | Jonathan Bamba | W | 61 | 6 | 125 | 13.7 | ×0.99 (×0.88 to ×1.11) | 45% |  |

None of them has a 90% interval that rules out an average finisher.

**New to MLS in 2026** (Anton Salétros: 38 shots, 2 goals against 2.0 for an average finisher, 50% chance better; Robert Lewandowski: 48 shots, 7 goals against 7.4 for an average finisher, 50% chance better). Every MLS shot the model has for these players came in 2026, and the model sees only MLS shots, so it keeps their estimates close to average.
<!-- FIRE:END -->

For a player new to MLS, the model has only the shots taken in MLS. With few of them it keeps the
estimate close to average, which is the right answer for the data it has, but it ignores everything
the player did before MLS. Two fixes would help: a "new to MLS" flag, so arrivals are not pooled with
players the model has followed for years, or a prior built from the player's record in the previous
league.

### Scout reports

[`reports/players/index.html`](reports/players/index.html) links one page for each of the best and
worst finishers. Each page has three plain-English sentences, the estimate with its range, a shot
map and the numbers behind them. The pages are self-contained HTML files with the charts embedded.
GitHub shows them as source code, so download the folder and open `index.html` in a browser.

## Reproduce

Requires Python 3.11. From the project folder:

```
python -m venv .venv
.venv\Scripts\activate             # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt

python -m src.ingest --leagues all   # downloads events and lineups into data/raw (skips files already there)
python -m src.features               # features table and the train/test split
python -m src.baseline               # logistic regression, test-set predictions
python -m src.model                  # both Bayesian fits, diagnostics
python -m src.evaluate               # metrics, calibration plot, DATA and METRICS blocks above
python -m src.report                 # finishing estimates, shrinkage plot, scout pages, FINISHERS block
python -m src.backtest               # half-season back-test of the finishing estimates, BACKTEST block
python -m src.mls                    # MLS from American Soccer Analysis: back-test, watch list, MLS, FIRE, SUMMARY
python -m pytest                     # tests
```

The scripts run in this order, and each one reads what the one before it wrote.
`src.model` runs its chains in parallel on the CPU. PyTensor, which PyMC uses, prints a one-line
"g++ not available" warning on import. It is harmless, because NumPyro compiles the model through JAX.
[`DEVELOPMENT.md`](DEVELOPMENT.md) explains what each step reads and writes, its options, how to query the
results, and how to change the code.

## Project layout

```
src/
  common.py      paths, league list, DuckDB connection, README block writer
  ingest.py      download and cache events and lineups; matches, shots, key-passes and players tables
  features.py    shot geometry and categories; features table
  pitch.py       half-pitch drawing shared by the notebook and the shot maps
  design.py      match-level split, standardisation, one-hot design matrix
  baseline.py    logistic regression baseline
  model.py       Bayesian model, sampling, posterior xG, diagnostics
  evaluate.py    log loss, Brier score, calibration, metrics report
  report.py      finishing estimates, shrinkage plot, scout pages
  backtest.py    fit on the first half of the season, forecast finishing in the second
  mls.py         MLS season totals from American Soccer Analysis: model, back-test, watch list
tests/           one test file per module
notebooks/eda.ipynb   goal rates by distance, angle, body part and assist type; shot heatmap
reports/         every generated table, figure and page
DEVELOPMENT.md   how to run, use and change the code
NOTES.md         milestone notes: worked examples by hand and interview questions
PLAN.md          the plan the project was built to
```

## Limitations

- **One season.** Finishing skill is estimated from a single season, which is why the intervals are
  wide. Several seasons per player would separate skill from luck much better.
- **Survivorship in who gets to shoot.** Players reach the shot threshold because coaches keep
  picking them, and a player who finishes badly may lose minutes before taking many shots. The
  players in the table are not a random sample, and the model treats every player's skill as drawn
  from the same distribution whatever their shot volume. In this data, players who take more shots
  do finish better, but a prior centred on volume forecast worse in MLS (see the back-tests), partly
  because volume is itself a result of finishing.
- **Only two summaries of the freeze frame.** The model counts defenders inside the triangle between
  the ball and the posts, and measures how far the goalkeeper is off the line. It ignores the
  keeper's sideways position, defenders just outside the triangle, and how close anyone is to the
  shooter, all of which StatsBomb's own xG may use.
- **One skill per player.** The same θ applies to shots with the feet and headers, so a striker who
  is a strong header of the ball but an average finisher with the feet gets one blended value.
- **League differences are not modelled.** All four leagues share one intercept and one set of
  coefficients. Differences in goalkeeping or defending between leagues can end up in the players' θ.
- **StatsBomb's xG is not a clean benchmark.** StatsBomb trained its xG model on its own data, which
  may include these same seasons. If so, its test-set score is partly in-sample, and its lead over
  this project's models overstates how much better it would do on shots it has never seen.
- **Same-season test set.** The split by match tests how the model does on new matches, not on a new
  season.
- **"Average finisher" xG runs lower than the average shot's goal rate.** Better finishers take more
  of the shots, so the population xG of an average finisher sits below the actual goal total. This
  follows from the definition and is not a calibration error; `NOTES.md` (M4) splits the gap into its
  causes.

## More detail

[`NOTES.md`](NOTES.md) walks through each milestone. It includes the shot-angle formula and one shot's
xG worked by hand, the sampler problems and how they were fixed, the parameter-recovery test, and the
shrinkage checked against the textbook formula.
