
import math
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = "full_league_hits.csv"

# Results that count as a hit. Everything in OUTS counts as an out.
HITS = ["single", "double", "triple", "home_run"]
OUTS = ["field_out", "force_out", "grounded_into_double_play", "double_play",
        "fielders_choice", "fielders_choice_out", "sac_fly",
        "sac_fly_double_play", "triple_play"]

# All 10 stats, all known the moment the ball is hit (no answer leakage)
ALL_FEATURES = [
    "launch_speed",     # exit velocity (how hard the ball was hit)
    "launch_angle",     # angle the ball came off the bat
    "spray_angle",      # direction the ball went (we make this one below)
    "bat_speed",        # how fast the swing was
    "swing_length",     # how long the swing was
    "release_speed",    # how fast the pitch was
    "plate_x",          # where the pitch crossed the plate (left/right)
    "plate_z",          # where the pitch crossed the plate (high/low)
    "attack_angle",     # was the bat moving up or down at contact
    "swing_path_tilt",  # how steep the swing was
]

TOP_FEATURES = ["launch_speed", "launch_angle", "spray_angle"]

K_VALUES = list(range(1, 52, 2))  # 1, 3, 5, ..., 51 (odd numbers only)


# PART 1 - The KNN class (same as HW 3)
class KNN():
    """K-Nearest Neighbors classifier implemented from scratch."""

    def __init__(self, k):
        """Initialize the KNN model. Assume K is always a positive odd integer."""
        self.k = k

    def fit(self, X, y):
        """Store training data and labels."""
        # "Training" for KNN = just saving the examples + their answers
        self.X_train = X
        self.y_train = y

    def euclidean_distance(self, x1, x2):
        """Distance between two points: square root of the sum of squared differences."""
        total = 0
        for i in range(len(x1)):
            total = total + (x1[i] - x2[i]) ** 2
        return math.sqrt(total)

    def compute_distances(self, x):
        """Distance from point x to every training point, as (distance, label) pairs."""
        distances = []
        for i in range(len(self.X_train)):
            d = self.euclidean_distance(x, self.X_train[i])
            distances.append((d, self.y_train[i]))
        return distances

    def get_kneighbors(self, distances):
        """Sort by distance (closest first) and keep only the first K."""
        distances.sort()  # tuples sort by their first item, the distance
        return distances[:self.k]

    def classification(self, k_nearest):
        """Majority vote: return the label that shows up most among the K neighbors."""
        counts = {}
        for distance, label in k_nearest:
            if label in counts:
                counts[label] = counts[label] + 1
            else:
                counts[label] = 1

        # Pick the label with the most votes. K is odd so there's no tie
        best_label = None
        best_count = 0
        for label in counts:
            if counts[label] > best_count:
                best_label = label
                best_count = counts[label]
        return best_label

    def predict_single(self, x):
        """Predict one point: distances -> K nearest -> vote."""
        distances = self.compute_distances(x)
        k_nearest = self.get_kneighbors(distances)
        return self.classification(k_nearest)

    def predict(self, X):
        """Predict every point in X."""
        predictions = []
        for x in X:
            predictions.append(self.predict_single(x))
        return predictions


# PART 2 - Helper functions
def add_spray_angle(df):
    """Spray angle in degrees (0 = center field, positive = pulled)."""
    angles = []
    for i in range(len(df)):
        x = df["hc_x"].iloc[i] - 125.42   # home plate is at (125.42, 198.27)
        y = 198.27 - df["hc_y"].iloc[i]
        angle = math.degrees(math.atan2(x, y))
        if df["stand"].iloc[i] == "L":
            angle = -angle
        angles.append(angle)
    df["spray_angle"] = angles
    return df


def scale(X_train, X_other):
    """Z-score scaling using the TRAINING mean and std (no data leakage).

    KNN uses distance, so big-number stats would drown out small ones.
    """
    mean = X_train.mean()
    std = X_train.std()
    return (X_other - mean) / std


def compute_scores(predictions, actual):
    """Accuracy, precision, recall, and F1 for the positive class (hit = 1)."""
    tp = 0  # predicted hit, really a hit
    fp = 0  # predicted hit, really an out
    fn = 0  # predicted out, really a hit
    tn = 0  # predicted out, really an out
    for i in range(len(actual)):
        if predictions[i] == 1 and actual[i] == 1:
            tp = tp + 1
        elif predictions[i] == 1 and actual[i] == 0:
            fp = fp + 1
        elif predictions[i] == 0 and actual[i] == 1:
            fn = fn + 1
        else:
            tn = tn + 1

    accuracy = (tp + tn) / len(actual)
    if tp == 0:
        return accuracy, 0, 0, 0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    return accuracy, precision, recall, f1


def run_knn(X, y, features, name):
    """Pick the best K on validation data, then score the final model on test data."""
    print("\n==========", name, "(" + str(len(features)), "stats) ==========")
    X = X[features]

    # ---- Split the data: test, validation, train ----
    # Every 5th row -> TEST (used once at the end). Every 5th of the rest ->
    # VALIDATION (to pick K). The rest -> TRAINING. No randomness.
    X_test = X.iloc[::5]
    y_test = y[X_test.index]
    X_rest = X.drop(X_test.index).reset_index(drop=True)
    y_rest = y.drop(X_test.index).reset_index(drop=True)

    X_val = X_rest.iloc[::5]
    y_val = y_rest[X_val.index]
    X_train = X_rest.drop(X_val.index)
    y_train = y_rest[X_train.index]

    # ---- Scale, then convert to plain Python lists for the KNN class ----
    X_train_list = scale(X_train, X_train).values.tolist()
    X_val_list = scale(X_train, X_val).values.tolist()
    y_train_list = y_train.tolist()
    y_val_list = y_val.tolist()


    print("Computing distances (this takes a few minutes)...")
    model = KNN(max(K_VALUES))  # only need to keep the closest 51
    model.fit(X_train_list, y_train_list)
    sorted_distances = []
    for x in X_val_list:
        sorted_distances.append(model.get_kneighbors(model.compute_distances(x)))

    f1_by_k = []
    best_k = 1
    best_f1 = 0
    for k in K_VALUES:
        predictions = []
        for distances in sorted_distances:
            predictions.append(model.classification(distances[:k]))  # vote of k closest
        acc, prec, rec, f1 = compute_scores(predictions, y_val_list)
        f1_by_k.append(f1)
        print("K =", k, " validation F1 =", round(f1, 4))
        if f1 > best_f1:  # strict > so a tie keeps the smaller K
            best_f1 = f1
            best_k = k

    print("Best K:", best_k, "with validation F1 =", round(best_f1, 4))

    # ---- Final model: train on train + validation, score on test ----
    # Same K, validation rows put back in, re-scaled on the bigger set
    print("Scoring the final model on the test set...")
    final_model = KNN(best_k)
    final_model.fit(scale(X_rest, X_rest).values.tolist(), y_rest.tolist())
    test_predictions = final_model.predict(scale(X_rest, X_test).values.tolist())
    acc, prec, rec, f1 = compute_scores(test_predictions, y_test.tolist())

    print("--- Final test results:", name, "---")
    print("Accuracy: ", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall:   ", round(rec, 4))
    print("F1:       ", round(f1, 4))
    return [acc, prec, rec, f1], f1_by_k, best_k


def main():
    df = pd.read_csv(DATA_FILE, low_memory=False)

    # Keep only plays that are a hit or an out, and make the 0/1 target
    df = df[df["events"].isin(HITS + OUTS)]
    df = df.reset_index(drop=True).copy()
    y = df["events"].isin(HITS).astype(int)

    df = add_spray_angle(df)

    # Drop rows missing any of our stats (about 4% are missing swing data)
    X = df[ALL_FEATURES]
    keep = X.notna().all(axis=1)
    X = X[keep].reset_index(drop=True)
    y = y[keep].reset_index(drop=True)

    # ---- Quick EDA ----
    print("Data shape:", X.shape)
    print("Class counts (1 = hit, 0 = out):")
    print(y.value_counts())
    baseline = 1 - y.mean()
    print("Baseline (always guess out) accuracy:", round(baseline, 4))
    print("Feature means (notice how different the scales are):")
    print(X.mean())

    #weighs every stat equally, so useless stats add noise
    all_scores, all_f1s, all_k = run_knn(X, y, ALL_FEATURES, "All stats")
    top_scores, top_f1s, top_k = run_knn(X, y, TOP_FEATURES, "Top stats only")

    print("\n========== Comparison ==========")
    print("Baseline accuracy:", round(baseline, 4))
    print("All 10 stats -> accuracy", round(all_scores[0], 4),
          " F1", round(all_scores[3], 4))
    print("Top 3 stats  -> accuracy", round(top_scores[0], 4),
          " F1", round(top_scores[3], 4))

    # ---- Chart 1: validation F1 for each K ----
    plt.figure(figsize=(8, 5))
    plt.plot(K_VALUES, all_f1s, marker="o", color="gray", label="All 10 stats")
    plt.plot(K_VALUES, top_f1s, marker="o", color="tab:blue",
             label="Top 3 stats (exit velo, launch angle, direction)")
    plt.axvline(top_k, color="tab:blue", linestyle="--", alpha=0.5)
    plt.title("KNN: Choosing K (validation F1 for predicting hits)")
    plt.xlabel("K (number of neighbors)")
    plt.ylabel("Validation F1 score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("knn_choosing_k.png", dpi=150)
    plt.close()

    # ---- Chart 2: final test results vs the baseline ----
    labels = ["Accuracy", "Precision", "Recall", "F1"]
    positions = range(len(labels))
    width = 0.35
    plt.figure(figsize=(8, 5))
    plt.bar([p - width / 2 for p in positions], all_scores, width,
            color="gray", label="All 10 stats")
    plt.bar([p + width / 2 for p in positions], top_scores, width,
            color="tab:blue", label="Top 3 stats")
    # Baseline line only over the Accuracy bars (it's an accuracy number)
    plt.hlines(baseline, -0.45, 0.45, color="red", linestyle="--",
               label="Baseline accuracy (always guess out)")
    plt.xticks(list(positions), labels)
    plt.ylim(0, 1)
    plt.title("KNN test results: fewer stats work better")
    plt.ylabel("Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("knn_results.png", dpi=150)
    plt.close()
    print("\nSaved charts: knn_choosing_k.png, knn_results.png")


if __name__ == '__main__':
    main()
