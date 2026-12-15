# K-Means model for baseball batted balls.
# Part A: group batted balls into "types" (unsupervised) and visualize them.
# Part B: use K-Means clusters to predict whether a batted ball is a hit or an out.

import math
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ---------- Configuration ----------
DATA_FILE = "full_league_hits.csv"
RANDOM_STATE = 2500  # fixed seed so results are reproducible

# Event types that count as a hit vs. an out (everything else is dropped)
HITS = ["single", "double", "triple", "home_run"]
OUTS = ["field_out", "force_out", "grounded_into_double_play", "double_play",
        "fielders_choice", "fielders_choice_out", "sac_fly",
        "sac_fly_double_play", "triple_play"]

# Feature sets compared in Part B
TWO_FEATURES = ["launch_speed", "launch_angle"]
THREE_FEATURES = ["launch_speed", "launch_angle", "spray_angle"]

EXPLORE_K_VALUES = list(range(2, 9))                         # K range for Part A (silhouette search)
PREDICT_K_VALUES = [5, 10, 15, 20, 30, 40, 50, 75, 100]      # K values tried when tuning Part B
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]  # hit-rate cutoffs to try


def load_data():
    """Load the CSV, keep only hit/out events, and build the target and spray angle."""
    df = pd.read_csv(DATA_FILE, low_memory=False)

    # Keep only rows that are clearly a hit or an out
    df = df[df["events"].isin(HITS + OUTS)].reset_index(drop=True).copy()
    # Target label: 1 = hit, 0 = out
    df["hit"] = df["events"].isin(HITS).astype(int)

    # Compute spray angle (horizontal direction of the batted ball) from hit coordinates
    hc_x = df["hc_x"].tolist()
    hc_y = df["hc_y"].tolist()
    stand = df["stand"].tolist()
    angles = []
    for i in range(len(df)):
        # Shift so home plate is the origin (125.42, 198.27 are the plate's pixel coords)
        x = hc_x[i] - 125.42
        y = 198.27 - hc_y[i]  # flip y since image coordinates grow downward
        angle = math.degrees(math.atan2(x, y))
        # Mirror for left-handed batters so pull/opposite field mean the same thing for everyone
        if stand[i] == "L":
            angle = -angle
        angles.append(angle)
    df["spray_angle"] = angles

    # Keep only the model columns and drop rows with missing values
    data = df[["launch_speed", "launch_angle", "spray_angle", "hit"]].dropna()
    return data.reset_index(drop=True)


def split_data(data):
    """Split into train/validation/test (~64/16/20) by taking every 5th row."""
    test = data.iloc[::5]                                # every 5th row -> test (20%)
    rest = data.drop(test.index).reset_index(drop=True)  # remaining 80% (train + validation)
    val = rest.iloc[::5]                                 # every 5th of the rest -> validation
    train = rest.drop(val.index)                         # everything else -> train
    return train, val, test, rest


def scale(X_train, X_other):
    """Standardize X_other using the mean/std of X_train (avoids leaking test data)."""
    mean = X_train.mean()
    std = X_train.std()
    return (X_other - mean) / std


def compute_scores(predictions, actual):
    """Return (accuracy, precision, recall, F1) with 1 = hit as the positive class."""
    # Confusion matrix counts
    tp = 0  # predicted hit, was hit
    fp = 0  # predicted hit, was out
    fn = 0  # predicted out, was hit
    tn = 0  # predicted out, was out
    for i in range(len(actual)):
        if predictions[i] == 1 and actual[i] == 1:
            tp += 1
        elif predictions[i] == 1 and actual[i] == 0:
            fp += 1
        elif predictions[i] == 0 and actual[i] == 1:
            fn += 1
        else:
            tn += 1

    accuracy = (tp + tn) / len(actual)
    # Avoid dividing by zero if the model never correctly predicts a hit
    if tp == 0:
        return accuracy, 0, 0, 0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    return accuracy, precision, recall, f1


def cluster_hit_rates(labels, y):
    """For each cluster, compute the fraction of balls that were hits.

    Returns (rates, totals): dicts keyed by cluster id.
    """
    totals = {}  # number of balls in each cluster
    hits = {}    # number of hits in each cluster
    for i in range(len(labels)):
        c = labels[i]
        if c in totals:
            totals[c] += 1
            hits[c] += y[i]
        else:
            totals[c] = 1
            hits[c] = y[i]
    rates = {}
    for c in totals:
        rates[c] = hits[c] / totals[c]
    return rates, totals


def explore_clusters(data):
    """Part A: pick K via silhouette score, describe each cluster, and save plots."""
    X = scale(data[TWO_FEATURES], data[TWO_FEATURES])

    print("\n========== Part A: Exploring batted-ball types ==========")
    # Try each K and record how well-separated the clusters are
    silhouettes = []
    for k in EXPLORE_K_VALUES:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        # Silhouette on a 5000-row sample because the full calculation is slow
        s = silhouette_score(X, labels, sample_size=5000, random_state=RANDOM_STATE)
        silhouettes.append(s)
        print("K =", k, " silhouette =", round(s, 3))

    # Choose the K with the best silhouette, but require K >= 4 so we get enough distinct types
    best_k = None
    best_s = None
    for i in range(len(EXPLORE_K_VALUES)):
        k = EXPLORE_K_VALUES[i]
        if k >= 4 and (best_s is None or silhouettes[i] > best_s):
            best_k = k
            best_s = silhouettes[i]
    print("Chosen K for exploring:", best_k)

    # Refit with the chosen K and measure each cluster's hit rate
    km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X).tolist()
    rates, totals = cluster_hit_rates(labels, data["hit"].tolist())

    # Sum raw exit velocity and launch angle per cluster (used to compute averages)
    speeds = data["launch_speed"].tolist()
    angles = data["launch_angle"].tolist()
    speed_sum = {}
    angle_sum = {}
    for i in range(len(labels)):
        c = labels[i]
        if c in speed_sum:
            speed_sum[c] += speeds[i]
            angle_sum[c] += angles[i]
        else:
            speed_sum[c] = speeds[i]
            angle_sum[c] = angles[i]

    # Print a profile for each cluster, sorted from lowest to highest hit rate
    order = sorted(rates, key=lambda c: rates[c])
    print("\nCluster profiles (lowest to highest hit rate):")
    legend_text = {}  # label text used in the scatter plot legend
    for c in order:
        avg_speed = speed_sum[c] / totals[c]
        avg_angle = angle_sum[c] / totals[c]
        print("Cluster", c, "| exit velo", round(avg_speed, 1),
              "| launch angle", round(avg_angle, 1),
              "| hit rate", round(rates[c], 2), "| balls", totals[c])
        legend_text[c] = ("Cluster " + str(c) + ": " + str(round(avg_speed)) + " mph, "
                          + str(round(avg_angle)) + " deg, "
                          + str(round(rates[c] * 100)) + "% hits")

    # Plot 1: scatter of exit velocity vs. launch angle, colored by cluster
    plt.figure(figsize=(9, 6))
    for c in order:
        xs = []
        ys = []
        # Plot every 6th point only, to keep the chart readable and fast
        for i in range(0, len(labels), 6):
            if labels[i] == c:
                xs.append(speeds[i])
                ys.append(angles[i])
        plt.scatter(xs, ys, s=8, alpha=0.6, label=legend_text[c])
    plt.title("K-Means: " + str(best_k) + " types of batted balls")
    plt.xlabel("Exit velocity (mph)")
    plt.ylabel("Launch angle (degrees)")
    plt.legend(fontsize=8, loc="lower left")
    plt.tight_layout()
    plt.savefig("kmeans_clusters.png", dpi=150)
    plt.close()

    # Plot 2: silhouette score for each K, with the chosen K marked
    plt.figure(figsize=(7, 4.5))
    plt.plot(EXPLORE_K_VALUES, silhouettes, marker="o")
    plt.axvline(best_k, color="tab:red", linestyle="--", alpha=0.6,
                label="Chosen K = " + str(best_k))
    plt.title("Choosing K for exploring: silhouette score")
    plt.xlabel("K (number of clusters)")
    plt.ylabel("Silhouette score (higher = better separated)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("kmeans_silhouette.png", dpi=150)
    plt.close()


def predict_with_clusters(km, rates, X, threshold):
    """Predict hit (1) or out (0): a ball is a 'hit' if its cluster's hit rate >= threshold."""
    labels = km.predict(X)  # assign each new ball to its nearest cluster
    predictions = []
    for c in labels:
        if rates[c] >= threshold:
            predictions.append(1)
        else:
            predictions.append(0)
    return predictions


def tune_model(train, val, features):
    """Grid search over K and threshold; return the combo with the best validation F1."""
    # Scale using training statistics only
    X_tr = scale(train[features], train[features])
    X_va = scale(train[features], val[features])
    y_tr = train["hit"].tolist()
    y_va = val["hit"].tolist()

    best_k = None
    best_t = None
    best_f1 = 0
    for k in PREDICT_K_VALUES:
        # Cluster the training data and learn each cluster's hit rate
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_tr).tolist()
        rates, totals = cluster_hit_rates(labels, y_tr)
        # Try each threshold on the validation set
        for t in THRESHOLDS:
            predictions = predict_with_clusters(km, rates, X_va, t)
            acc, prec, rec, f1 = compute_scores(predictions, y_va)
            if f1 > best_f1:
                best_k = k
                best_t = t
                best_f1 = f1
    return best_k, best_t, best_f1


def final_test(rest, test, features, k, threshold):
    """Refit on train+validation with the chosen settings and score on the untouched test set."""
    X_rest = scale(rest[features], rest[features])
    X_test = scale(rest[features], test[features])
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_rest).tolist()
    rates, totals = cluster_hit_rates(labels, rest["hit"].tolist())
    predictions = predict_with_clusters(km, rates, X_test, threshold)
    return compute_scores(predictions, test["hit"].tolist())



def main():
    data = load_data()

    # Basic dataset summary and the accuracy of a trivial "always guess out" model
    print("Data shape:", data.shape)
    print("Class counts (1 = hit, 0 = out):")
    print(data["hit"].value_counts())
    baseline = 1 - data["hit"].mean()
    print("Baseline (always guess out) accuracy:", round(baseline, 4))

    # Part A: unsupervised exploration
    explore_clusters(data)

    # Part B: use clusters as a hit/out classifier
    print("\n========== Part B: Predicting hits with clusters ==========")
    train, val, test, rest = split_data(data)

    # Tune K and threshold separately for each feature set
    k2, t2, f1_2 = tune_model(train, val, TWO_FEATURES)
    print("Exit velo + launch angle: best K =", k2, "threshold =", t2,
          "validation F1 =", round(f1_2, 4))
    k3, t3, f1_3 = tune_model(train, val, THREE_FEATURES)
    print("Exit velo + launch angle + spray angle: best K =", k3, "threshold =", t3,
          "validation F1 =", round(f1_3, 4))

    # Keep whichever feature set had the better validation F1
    if f1_3 > f1_2:
        features = THREE_FEATURES
        k = k3
        t = t3
        print("\nFinal choice: 3 features, K =", k, "threshold =", t)
    else:
        features = TWO_FEATURES
        k = k2
        t = t2
        print("\nFinal choice: 2 features, K =", k, "threshold =", t)

    # Evaluate once on the held-out test set
    acc, prec, rec, f1 = final_test(rest, test, features, k, t)
    print("--- Final test results (K-Means) ---")
    print("Accuracy: ", round(acc, 4), " (baseline:", round(baseline, 4), ")")
    print("Precision:", round(prec, 4))
    print("Recall:   ", round(rec, 4))
    print("F1:       ", round(f1, 4))

    # Bar chart of test metrics, with the baseline accuracy as a red dashed line
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    scores = [acc, prec, rec, f1]
    plt.figure(figsize=(7, 4.5))
    plt.bar(labels, scores, color="tab:green")
    plt.hlines(baseline, -0.4, 0.4, color="red", linestyle="--",
               label="Baseline accuracy (always guess out)")
    # Write each score above its bar
    for i in range(len(scores)):
        plt.text(i, scores[i] + 0.02, str(round(scores[i], 2)), ha="center")
    plt.ylim(0, 1)
    plt.title("K-Means test results (K = " + str(k) + ", threshold = " + str(t) + ")")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("kmeans_results.png", dpi=150)
    plt.close()
    print("\nSaved charts: kmeans_silhouette.png, kmeans_clusters.png, kmeans_results.png")

if __name__ == "__main__":
    main()
