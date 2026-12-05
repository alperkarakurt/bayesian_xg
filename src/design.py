"""What the models see: the train/test split and the design matrix.

The scikit-learn baseline and the PyMC model both build their inputs here, so
they are guaranteed the same split, the same encoding and the same scaling.
"""

import numpy as np
import pandas as pd

SEED = 42
TRAIN_FRACTION = 0.8

# Standardised with the training mean and SD, so a coefficient is the change in
# log-odds for one SD more distance (or angle), and a Normal(0, 1) prior is sensible.
CONTINUOUS = ["distance", "log_distance", "angle", "keeper_distance"]

# Already 0/1. Left as they are, so each coefficient reads as "the change in
# log-odds when this is true".
FLAGS = ["first_time", "under_pressure", "is_free_kick",
         "pass_high", "pass_low", "any_defender_in_cone", "keeper_missing"]

# Counts, left as they are: the coefficient is the change in log-odds per defender.
COUNTS = ["defenders_in_cone"]

# A header loses value with distance faster than a kick does. This column is
# (standardised distance) for headers and 0 otherwise, so its coefficient is the
# extra change in log-odds per SD of distance when the shot is a header.
INTERACTIONS = {"head_x_distance": ("body_part=head", "distance")}

# Freeze-frame, pass-height and distance-shape columns, added on top of the core
# shot features. The baseline is also fitted without them, so the metrics table
# shows what they add (src/baseline.py).
EXTRA_COLUMNS = ["log_distance", "keeper_distance", "pass_high", "pass_low", "any_defender_in_cone",
              "keeper_missing", "defenders_in_cone", "head_x_distance"]

# One-hot encoded, with one reference level per category that gets no column.
# The reference is the most common level, so the intercept describes an
# ordinary shot: with the foot, in regular play, after an ordinary pass.
CATEGORIES = {
    "body_part": "foot",
    "play_pattern": "Regular Play",
    "assist_type": "other pass",
}


# ---------- split ----------

def split_matches(match_ids, seed=SEED, train_fraction=TRAIN_FRACTION):
    """Put whole matches in train or test, so no match has shots on both sides.

    Returns a DataFrame with columns match_id and split ("train" / "test").
    """
    # Sort first so the result depends only on the set of ids and the seed,
    # not on the order the ids arrived in.
    ids = np.sort(np.asarray(match_ids))
    shuffled = np.random.default_rng(seed).permutation(ids)
    n_train = round(train_fraction * len(ids))
    return pd.DataFrame({
        "match_id": shuffled,
        "split": ["train"] * n_train + ["test"] * (len(ids) - n_train),
    })


def write_split(con):
    """Store the split as a table, so every model reads the identical split."""
    match_ids = [m for (m,) in con.sql("SELECT match_id FROM matches").fetchall()]
    con.register("split_df", split_matches(match_ids))
    con.execute("CREATE OR REPLACE TABLE split AS SELECT * FROM split_df ORDER BY match_id")
    con.unregister("split_df")


# ---------- design matrix ----------

def load_model_data(con):
    """Every non-penalty shot with its features and its split."""
    return con.sql("""
        SELECT f.*, s.split
        FROM features f
        JOIN split s USING (match_id)
        ORDER BY f.match_id, f.shot_id
    """).df()


def fit_scaling(train):
    """Mean and SD of each continuous feature, from training shots only.

    Using test shots here would leak information about the test set into the model.
    """
    return {col: (train[col].mean(), train[col].std()) for col in CONTINUOUS}


def design_matrix(shots, scaling):
    """Model inputs, one row per shot: scaled continuous features, 0/1 flags, one-hot categories.

    Pass *all* shots and select train or test rows afterwards: the one-hot
    columns come from the levels present, so train and test get the same columns.
    """
    X = pd.DataFrame(index=shots.index)
    for col in CONTINUOUS:
        mean, sd = scaling[col]
        # A missing value (keeper_distance when no keeper is in the frame) gets the
        # training mean, which is 0 once standardised; the keeper_missing flag
        # carries the effect of the missing keeper instead.
        X[col] = ((shots[col] - mean) / sd).fillna(0.0)
    for col in FLAGS + COUNTS:
        X[col] = shots[col].astype(float)
    for col, reference in CATEGORIES.items():
        for level in sorted(shots[col].unique()):
            if level != reference:
                X[f"{col}={level}"] = (shots[col] == level).astype(float)
    for name, (a, b) in INTERACTIONS.items():
        X[name] = X[a] * X[b]
    return X


def model_inputs(con):
    """All shots, their design matrix, and the training scaling used to build it."""
    shots = load_model_data(con)
    scaling = fit_scaling(shots[shots["split"] == "train"])
    return shots, design_matrix(shots, scaling), scaling
