"""Fit the scikit-learn logistic regression baseline and store its test predictions.

Usage:
    python -m src.baseline
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.common import connect, save_test_predictions
from src.design import model_inputs

MODEL_NAME = "Baseline"


def fit_baseline(X, y):
    # C is the inverse strength of scikit-learn's built-in shrinkage; C=inf turns
    # it off, giving plain maximum likelihood. The Bayesian model in M4 uses the
    # same features, so the only differences are its priors and its player term.
    model = LogisticRegression(C=np.inf, max_iter=5000)
    return model.fit(X, y)


def coefficient_table(model, columns):
    """Coefficients on the log-odds scale, plus the odds ratio exp(coefficient)."""
    coefs = pd.Series(np.r_[model.intercept_, model.coef_[0]], index=["intercept", *columns])
    return pd.DataFrame({"log_odds": coefs, "odds_ratio": np.exp(coefs)})


def main():
    con = connect()
    shots, X, scaling = model_inputs(con)
    train = (shots["split"] == "train").to_numpy()

    model = fit_baseline(X[train], shots.loc[train, "is_goal"])
    p_test = model.predict_proba(X[~train])[:, 1]
    save_test_predictions(con, shots.loc[~train, "shot_id"], MODEL_NAME, p_test)
    con.close()

    print(f"trained on {train.sum()} shots, predicted {(~train).sum()} test shots")
    for col, (mean, sd) in scaling.items():
        print(f"scaling for {col}: training mean {mean:.3f}, SD {sd:.3f}")
    print("\ncoefficients:")
    print(coefficient_table(model, X.columns).round(3).to_string())


if __name__ == "__main__":
    main()
