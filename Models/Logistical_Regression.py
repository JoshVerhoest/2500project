# Logistic regression model that predicts whether a batted ball is a hit (1) or an out (0).
# Compares a model using all features against one using a reduced feature set.

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# Cleaned dataset lives one folder above this script
DATA_PATH = Path(__file__).resolve().parent.parent / "cleaned_hits.csv"

# Column to predict: 1 = hit, 0 = out
TARGET = "hit"


# Every candidate feature: batted-ball, swing-mechanics, and hit-location columns
ALL_FEATURES = [
    "launch_speed",
    "launch_angle",
    "bat_speed",
    "swing_length",
    "attack_angle",
    "attack_direction",
    "swing_path_tilt",
    "intercept_ball_minus_batter_pos_x_inches",
    "intercept_ball_minus_batter_pos_y_inches",
    "hc_x",
    "hc_y",
]


# Smaller subset of the most useful features
REDUCED_FEATURES = [
    "hc_y",
    "launch_angle",
    "launch_speed",
    "intercept_ball_minus_batter_pos_x_inches",
]


def split_data(df, test_seed=42, val_seed=21):
    """Split into train / validation / test (64% / 16% / 20%)."""
    # First carve off 20% as the final test set
    df_tr, df_te = train_test_split(df, test_size=0.2, random_state=test_seed)
    # Then take 20% of the remainder (16% overall) as the validation set
    df_tr, df_val = train_test_split(df_tr, test_size=0.2, random_state=val_seed)
    return df_tr, df_val, df_te


def fit_model(X_tr, y_tr):
    """Standardize then fit logistic regression.

    Scaling matters: the raw columns span very different ranges (hc_x ~0-250 vs
    attack_angle ~0-40) and lbfgs does not converge in the default 100 iterations
    without it.
    """
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_tr, y_tr)
    return model


def best_threshold(model, X_val, y_val):
    """Return the probability cutoff maximizing F1 on the validation set."""
    # Predicted probability of a hit for each validation row
    proba = model.predict_proba(X_val)[:, 1]
    # Try cutoffs from 0.05 to 0.94 and keep the one with the highest F1
    thresholds = np.arange(0.05, 0.95, 0.01)
    scores = [f1_score(y_val, proba >= t) for t in thresholds]
    best = int(np.argmax(scores))
    return thresholds[best], scores[best]


def report(split_name, model, X, y, threshold):
    """Print AUC, accuracy, precision, recall and F1 for one data split."""
    proba = model.predict_proba(X)[:, 1]
    # Convert probabilities to 0/1 predictions using the chosen cutoff.
    # AUC below uses the raw probabilities, so it doesn't depend on the threshold.
    y_pred =(proba >= threshold).astype(int)
    print(
        f"  {split_name:11s}"
        f" auc {roc_auc_score(y, proba):.4f}"
        f"  accuracy {accuracy_score(y, y_pred):.4f}"
        f"  precision {precision_score(y, y_pred, zero_division=0):.4f}"
        f"  recall {recall_score(y, y_pred):.4f}"
        f"  f1 {f1_score(y, y_pred):.4f}"
    )


def evaluate(label, features, df_tr, df_val, df_te):
    """Fit on train, tune the threshold on validation, report honestly on test."""
    model = fit_model(df_tr[features], df_tr[TARGET])

    threshold, val_f1 = best_threshold(model, df_val[features], df_val[TARGET])
    print(f"\n{label} ({len(features)} features)")
    print(f"  threshold {threshold:.2f} chosen on validation (val f1 {val_f1:.4f})")

    # Validation numbers are optimistic because the threshold was tuned on them.
    # The test split is untouched until here, so it is the number to quote.
    report("validation", model, df_val[features], df_val[TARGET], threshold)
    report("test", model, df_te[features], df_te[TARGET], threshold)
    return model, threshold


def main():
    df = pd.read_csv(DATA_PATH)
    # One split shared by both feature sets so the comparison is fair
    df_tr, df_val, df_te = split_data(df)
    print(f"train {len(df_tr)}  validation {len(df_val)}  test {len(df_te)}")

    # Run the full fit / tune / evaluate flow once per feature set
    evaluate("All features", ALL_FEATURES, df_tr, df_val, df_te)
    evaluate("Reduced feature set", REDUCED_FEATURES, df_tr, df_val, df_te)


if __name__ == "__main__":
    main()
