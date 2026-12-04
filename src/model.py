"""Bayesian hierarchical xG model with a finishing-skill term per player.

    goal ~ Bernoulli(p),   logit(p) = intercept + X·beta + theta[player]

    intercept ~ Normal(-2, 1)     log-odds of the reference shot (decision D4)
    beta      ~ Normal(0, 1)      one per column of the design matrix
    sigma     ~ HalfNormal(0.5)   how much finishing skill varies between players
    z[player] ~ Normal(0, 1)
    theta     = sigma * z         finishing skill (non-centred parameterisation)

M10 adds an option, the shot-volume prior: each player's skill is centred on
the player's shot volume instead of on one common average,

    gamma     ~ Normal(0, 0.5)    change in skill per SD of volume
    theta     = gamma * volume[player] + sigma * z

where volume is the log of the player's shot count in the fitted data,
standardised across players. VOLUME_PRIOR says which version the fits use;
the back-tests fit both (src/backtest.py, src/mls.py).

xG is the probability with theta = 0: the chance an average finisher scores.

Two fits (decision D2):
    train  training shots only. Its population xG on the test shots fills the
           Bayesian row of reports/metrics.md.
    full   every non-penalty shot. Feeds the finishing-skill reports in M5.

Usage:
    python -m src.model                 both fits
    python -m src.model --fit train     one fit (train or full)
"""

import argparse
import os
import time
import warnings

# Run the 4 chains in parallel: JAX sees one CPU device unless told to split it.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
# There is no C compiler on this machine, so tell PyTensor not to look for one.
# It still prints a one-line "g++ not available" warning on import; that is
# harmless, because NumPyro compiles the model through JAX instead.
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")
warnings.filterwarnings("ignore", category=FutureWarning, module="arviz")

import arviz as az  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pymc as pm  # noqa: E402

from src.common import DATA_DIR, REPORTS_DIR, connect, save_test_predictions, write_readme_block  # noqa: E402
from src.design import model_inputs  # noqa: E402

MODEL_NAME = "Bayesian"
# Draws raised from 1,000 in M7. With the freeze-frame features, sigma's posterior sits
# closer to zero, where NUTS moves slowly: 1,000 draws gave sigma a tail ESS of 288
# (train fit) and an R-hat of 1.016 (first-half fit), against the 400 and 1.01 standard.
CHAINS, TUNE, DRAWS = 4, 1000, 2000
# Raised from PyMC's default of 0.8, which left 8 (train) and 5 (full) divergences,
# all at the large-sigma end of the posterior. A higher target means smaller steps.
TARGET_ACCEPT = 0.95
SEED = 42
# M10: centre each player's finishing skill on shot volume? Decided by the rule written in
# PLAN.md before the back-tests ran: only if it forecast better in both. It forecast better
# in the European back-test and worse in the MLS one, so the fits keep the common average.
VOLUME_PRIOR = False


def posterior_path(fit):
    return DATA_DIR / f"posterior_{fit}.nc"


# ---------- model ----------

def player_volume(shot_counts):
    """Shot volume per player: log of the shot count, standardised across players.

    The log, because the step from 5 to 50 shots says more about a player's role than
    the step from 100 to 145. Standardised, so gamma is the change in skill per SD.
    """
    v = np.log(np.asarray(shot_counts, dtype=float))
    return (v - v.mean()) / v.std()


def build_model(X, y, player_idx, player_ids, volume=None):
    """The PyMC model. X: (shots, features) DataFrame; player_idx: 0..n_players-1 per shot.

    volume: None for the common-average prior, or one value per player (player_volume())
    for the M10 shot-volume prior.
    """
    coords = {"feature": list(X.columns), "player": list(player_ids)}
    with pm.Model(coords=coords) as model:
        intercept = pm.Normal("intercept", mu=-2.0, sigma=1.0)
        beta = pm.Normal("beta", mu=0.0, sigma=1.0, dims="feature")
        sigma = pm.HalfNormal("sigma", sigma=0.5)
        # Non-centred: sample z on a fixed Normal(0, 1) scale and multiply by sigma.
        # Sampling theta ~ Normal(0, sigma) directly creates a "funnel" (when sigma
        # is small every theta must be tiny), which NUTS explores badly.
        z = pm.Normal("z", mu=0.0, sigma=1.0, dims="player")
        if volume is None:
            theta = pm.Deterministic("theta", sigma * z, dims="player")
        else:
            v = pm.Data("volume", np.asarray(volume, dtype=float), dims="player")
            gamma = pm.Normal("gamma", mu=0.0, sigma=0.5)
            theta = pm.Deterministic("theta", gamma * v + sigma * z, dims="player")
        eta = intercept + pm.math.dot(X.to_numpy(), beta) + theta[player_idx]
        pm.Bernoulli("goal", logit_p=eta, observed=np.asarray(y))
    return model


def sample(model, draws=DRAWS, tune=TUNE, chains=CHAINS, target_accept=TARGET_ACCEPT, seed=SEED):
    with model:
        return pm.sample(draws=draws, tune=tune, chains=chains, target_accept=target_accept,
                         nuts_sampler="numpyro", random_seed=seed, progressbar=False)


# ---------- xG from posterior draws ----------

def xg_numpy(X, intercept, beta):
    """xG for an average finisher (theta = 0): sigmoid(intercept + X·beta). Plain numpy."""
    eta = intercept + np.asarray(X) @ np.asarray(beta)
    return 1.0 / (1.0 + np.exp(-eta))


def posterior_mean_xg(X, idata, chunk=500):
    """Average, over posterior draws, of each shot's xG.

    This is the posterior mean of p. It is not the same as p computed at the
    posterior-mean coefficients, because sigmoid is curved (Jensen's inequality).
    """
    post = idata.posterior.stack(sample=("chain", "draw"))
    intercepts = post["intercept"].values                                 # (draws,)
    betas = post["beta"].sel(feature=list(X.columns)).values              # (features, draws)
    total = np.zeros(len(X))
    for start in range(0, len(intercepts), chunk):
        stop = start + chunk
        total += xg_numpy(X, intercepts[start:stop], betas[:, start:stop]).sum(axis=1)
    return total / len(intercepts)


# ---------- diagnostics ----------

def diagnostics(idata, sampled=("intercept", "beta", "sigma", "z")):
    """Max R-hat, min bulk/tail ESS over every sampled parameter, and divergences.

    gamma, the shot-volume coefficient, is checked too when the fit has one.
    """
    sampled = list(sampled) + (["gamma"] if "gamma" in idata.posterior else [])
    rhat = az.rhat(idata, var_names=sampled)
    ess_bulk = az.ess(idata, var_names=sampled, method="bulk")
    ess_tail = az.ess(idata, var_names=sampled, method="tail")
    return {
        "max_rhat": max(float(rhat[v].max()) for v in sampled),
        "min_ess_bulk": min(float(ess_bulk[v].min()) for v in sampled),
        "min_ess_tail": min(float(ess_tail[v].min()) for v in sampled),
        "divergences": int(idata.sample_stats["diverging"].sum()),
        "sampling_seconds": float(idata.posterior.attrs.get("sampling_time", float("nan"))),
    }


def write_diagnostics():
    """reports/diagnostics.md and the README's DIAGNOSTICS block, from whichever posterior files exist."""
    rows, summaries = [], []
    for fit in ["train", "full"]:
        path = posterior_path(fit)
        if not path.exists():
            continue
        idata = az.from_netcdf(path)
        d = diagnostics(idata)
        rows.append(
            f"| {fit} | {idata.posterior.sizes['player']} | {idata.posterior.attrs.get('n_shots', '?')} "
            f"| {idata.posterior.sizes['chain']} × {idata.posterior.sizes['draw']} "
            f"| {d['max_rhat']:.4f} | {d['min_ess_bulk']:.0f} | {d['min_ess_tail']:.0f} "
            f"| {d['divergences']} | {d['sampling_seconds']:.0f} s |"
        )
        summaries.append(f"{fit} fit: max R-hat {d['max_rhat']:.4f}, min bulk/tail ESS "
                         f"{d['min_ess_bulk']:.0f}/{d['min_ess_tail']:.0f}, {d['divergences']} divergences")
    text = f"""# Sampler diagnostics

Generated by `python -m src.model`. Do not edit by hand.

NumPyro NUTS, {TUNE} tuning steps per chain, target_accept {TARGET_ACCEPT}.
R-hat, ESS and divergences cover every sampled parameter: intercept, beta, sigma,
every player's z, and gamma when the fit has the shot-volume prior (theta is
computed from them).

| Fit | Players | Shots | Chains × draws | Max R-hat | Min bulk ESS | Min tail ESS | Divergences | Sampling time |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Rules of thumb: R-hat below 1.01 means the chains agree; bulk and tail ESS above 400
mean enough effectively independent draws for means and 90% intervals; any divergence
means part of the posterior may be under-explored.
"""
    path = REPORTS_DIR / "diagnostics.md"
    path.write_text(text, encoding="utf-8")
    write_readme_block("DIAGNOSTICS", f"Sampler check (NUTS, {CHAINS} chains × {DRAWS} draws, target_accept "
                                      f"{TARGET_ACCEPT}): " + "; ".join(summaries) + ".")
    return path


# ---------- fits ----------

def fit(which):
    """Fit on training shots ('train') or all shots ('full'), save the posterior."""
    # Read, then close: sampling takes minutes and shouldn't lock the database.
    con = connect(read_only=True)
    shots, X, _ = model_inputs(con)
    con.close()
    rows = (shots["split"] == "train").to_numpy() if which == "train" else np.ones(len(shots), bool)

    player_idx, player_ids = pd.factorize(shots.loc[rows, "player_id"], sort=True)
    volume = player_volume(np.bincount(player_idx)) if VOLUME_PRIOR else None
    model = build_model(X[rows], shots.loc[rows, "is_goal"], player_idx, player_ids, volume)
    print(f"[{which}] sampling: {rows.sum()} shots, {len(player_ids)} players, {X.shape[1]} features", flush=True)
    start = time.time()
    idata = sample(model)
    idata.posterior.attrs["n_shots"] = int(rows.sum())
    print(f"[{which}] done in {time.time() - start:.0f} s", flush=True)

    d = diagnostics(idata)
    print(f"[{which}] max R-hat {d['max_rhat']:.4f}, min ESS bulk {d['min_ess_bulk']:.0f} / tail "
          f"{d['min_ess_tail']:.0f}, divergences {d['divergences']}", flush=True)
    idata.to_netcdf(posterior_path(which))

    if which == "train":
        test = ~rows
        p_test = posterior_mean_xg(X[test], idata)
        con = connect()
        save_test_predictions(con, shots.loc[test, "shot_id"], MODEL_NAME, p_test)
        con.close()
        print(f"[train] wrote population xG (theta = 0) for {test.sum()} test shots", flush=True)
    return idata


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", choices=["train", "full", "both"], default="both")
    args = parser.parse_args()
    for which in (["train", "full"] if args.fit == "both" else [args.fit]):
        fit(which)
    REPORTS_DIR.mkdir(exist_ok=True)
    print("wrote", write_diagnostics().relative_to(REPORTS_DIR.parent))


if __name__ == "__main__":
    main()
