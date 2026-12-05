"""Fit the scikit-learn logistic regression baseline and store its test predictions.

Fitted twice: on every feature, and on the core features only (without the
freeze-frame, pass-height and distance-shape columns), so the metrics table
shows what those extra features add.

Usage:
    python -m src.baseline                 fit both, store test predictions
    python -m src.baseline --feature-cv    only print the cross-validation behind the extra features
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.common import connect, save_test_predictions
from src.design import EXTRA_COLUMNS, model_inputs

MODEL_NAME = "Baseline"
CORE_MODEL_NAME = "Baseline, core features"

# The extra features in groups, for the drop-one-group cross-validation.
FEATURE_GROUPS = {
    "log distance": ["log_distance"],
    "header x distance": ["head_x_distance"],
    "pass height": ["pass_high", "pass_low"],
    "defenders in the cone": ["any_defender_in_cone", "defenders_in_cone"],
    "goalkeeper": ["keeper_distance", "keeper_missing"],
}


def fit_baseline(X, y):
    # C is the inverse strength of scikit-learn's built-in shrinkage; C=inf turns
    # it off, giving plain maximum likelihood. The Bayesian model (src/model.py) uses the
    # same features, so the only differences are its priors and its player term.
    model = LogisticRegression(C=np.inf, max_iter=5000)
    return model.fit(X, y)


def coefficient_table(model, columns):
    """Coefficients on the log-odds scale, plus the odds ratio exp(coefficient)."""
    coefs = pd.Series(np.r_[model.intercept_, model.coef_[0]], index=["intercept", *columns])
    return pd.DataFrame({"log_odds": coefs, "odds_ratio": np.exp(coefs)})


def cv_log_loss(X, y, matches, n_splits=5):
    """Mean log loss over grouped folds: each fold holds out whole matches, as the train/test split does."""
    losses = []
    for fit_rows, held_out in GroupKFold(n_splits=n_splits).split(X, y, groups=matches):
        model = fit_baseline(X.iloc[fit_rows], y[fit_rows])
        p = np.clip(model.predict_proba(X.iloc[held_out])[:, 1], 1e-15, 1 - 1e-15)
        losses.append(-np.mean(y[held_out] * np.log(p) + (1 - y[held_out]) * np.log(1 - p)))
    return float(np.mean(losses))


def feature_cv(shots, X):
    """Cross-validated log loss on the training matches only: core features, all, and all minus each extra group.

    The test set is not used, so choosing features this way leaves it a fair final check.
    """
    train = (shots["split"] == "train").to_numpy()
    Xt, y, matches = X[train].reset_index(drop=True), shots.loc[train, "is_goal"].to_numpy(), shots.loc[train, "match_id"]
    rows = [("core features only", cv_log_loss(Xt.drop(columns=EXTRA_COLUMNS), y, matches)),
            ("all features", cv_log_loss(Xt, y, matches))]
    rows += [(f"all minus {name}", cv_log_loss(Xt.drop(columns=cols), y, matches)) for name, cols in FEATURE_GROUPS.items()]
    return pd.DataFrame(rows, columns=["features", "cv_log_loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feature-cv", action="store_true", help="only print the feature cross-validation")
    args = parser.parse_args()
    if args.feature_cv:
        con = connect(read_only=True)
        shots, X, _ = model_inputs(con)
        con.close()
        print("5-fold cross-validation on the training matches (folds hold out whole matches):")
        print(feature_cv(shots, X).to_string(index=False, float_format="%.5f"))
        return

    con = connect()
    shots, X, scaling = model_inputs(con)
    train = (shots["split"] == "train").to_numpy()

    model = fit_baseline(X[train], shots.loc[train, "is_goal"])
    p_test = model.predict_proba(X[~train])[:, 1]
    save_test_predictions(con, shots.loc[~train, "shot_id"], MODEL_NAME, p_test)

    X_core = X.drop(columns=EXTRA_COLUMNS)
    model_core = fit_baseline(X_core[train], shots.loc[train, "is_goal"])
    save_test_predictions(con, shots.loc[~train, "shot_id"], CORE_MODEL_NAME, model_core.predict_proba(X_core[~train])[:, 1])
    con.close()

    print(f"trained on {train.sum()} shots, predicted {(~train).sum()} test shots")
    for col, (mean, sd) in scaling.items():
        print(f"scaling for {col}: training mean {mean:.3f}, SD {sd:.3f}")
    print("\ncoefficients:")
    print(coefficient_table(model, X.columns).round(3).to_string())


if __name__ == "__main__":
    main()
