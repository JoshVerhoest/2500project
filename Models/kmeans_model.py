import math
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

DATA_FILE = "full_league_hits.csv"
RANDOM_STATE = 2500

HITS = ["single", "double", "triple", "home_run"]
OUTS = ["field_out", "force_out", "grounded_into_double_play", "double_play",
        "fielders_choice", "fielders_choice_out", "sac_fly",
        "sac_fly_double_play", "triple_play"]

TWO_FEATURES = ["launch_speed", "launch_angle"]
THREE_FEATURES = ["launch_speed", "launch_angle", "spray_angle"]

EXPLORE_K_VALUES = list(range(2, 9))
PREDICT_K_VALUES = [5, 10, 15, 20, 30, 40, 50, 75, 100]
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65]


def load_data():
    df = pd.read_csv(DATA_FILE, low_memory=False)

    df = df[df["events"].isin(HITS + OUTS)].reset_index(drop=True).copy()
    df["hit"] = df["events"].isin(HITS).astype(int)

    hc_x = df["hc_x"].tolist()
    hc_y = df["hc_y"].tolist()
    stand = df["stand"].tolist()
    angles = []
    for i in range(len(df)):
        x = hc_x[i] - 125.42
        y = 198.27 - hc_y[i]
        angle = math.degrees(math.atan2(x, y))
        if stand[i] == "L":
            angle = -angle
        angles.append(angle)
    df["spray_angle"] = angles

    data = df[["launch_speed", "launch_angle", "spray_angle", "hit"]].dropna()
    return data.reset_index(drop=True)


def split_data(data):
    test = data.iloc[::5]
    rest = data.drop(test.index).reset_index(drop=True)
    val = rest.iloc[::5]
    train = rest.drop(val.index)
    return train, val, test, rest


def scale(X_train, X_other):
    mean = X_train.mean()
    std = X_train.std()
    return (X_other - mean) / std


def compute_scores(predictions, actual):
    tp = 0
    fp = 0
    fn = 0
    tn = 0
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
    if tp == 0:
        return accuracy, 0, 0, 0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    return accuracy, precision, recall, f1


def cluster_hit_rates(labels, y):
    totals = {}
    hits = {}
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
    X = scale(data[TWO_FEATURES], data[TWO_FEATURES])

    print("\n========== Part A: Exploring batted-ball types ==========")
    silhouettes = []
    for k in EXPLORE_K_VALUES:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        s = silhouette_score(X, labels, sample_size=5000, random_state=RANDOM_STATE)
        silhouettes.append(s)
        print("K =", k, " silhouette =", round(s, 3))

    best_k = None
    best_s = None
    for i in range(len(EXPLORE_K_VALUES)):
        k = EXPLORE_K_VALUES[i]
        if k >= 4 and (best_s is None or silhouettes[i] > best_s):
            best_k = k
            best_s = silhouettes[i]
    print("Chosen K for exploring:", best_k)

    km = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X).tolist()
    rates, totals = cluster_hit_rates(labels, data["hit"].tolist())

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

    order = sorted(rates, key=lambda c: rates[c])
    print("\nCluster profiles (lowest to highest hit rate):")
    legend_text = {}
    for c in order:
        avg_speed = speed_sum[c] / totals[c]
        avg_angle = angle_sum[c] / totals[c]
        print("Cluster", c, "| exit velo", round(avg_speed, 1),
              "| launch angle", round(avg_angle, 1),
              "| hit rate", round(rates[c], 2), "| balls", totals[c])
        legend_text[c] = ("Cluster " + str(c) + ": " + str(round(avg_speed)) + " mph, "
                          + str(round(avg_angle)) + " deg, "
                          + str(round(rates[c] * 100)) + "% hits")

    plt.figure(figsize=(9, 6))
    for c in order:
        xs = []
        ys = []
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
    labels = km.predict(X)
    predictions = []
    for c in labels:
        if rates[c] >= threshold:
            predictions.append(1)
        else:
            predictions.append(0)
    return predictions


def tune_model(train, val, features):
    X_tr = scale(train[features], train[features])
    X_va = scale(train[features], val[features])
    y_tr = train["hit"].tolist()
    y_va = val["hit"].tolist()

    best_k = None
    best_t = None
    best_f1 = 0
    for k in PREDICT_K_VALUES:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_tr).tolist()
        rates, totals = cluster_hit_rates(labels, y_tr)
        for t in THRESHOLDS:
            predictions = predict_with_clusters(km, rates, X_va, t)
            acc, prec, rec, f1 = compute_scores(predictions, y_va)
            if f1 > best_f1:
                best_k = k
                best_t = t
                best_f1 = f1
    return best_k, best_t, best_f1


def final_test(rest, test, features, k, threshold):
    X_rest = scale(rest[features], rest[features])
    X_test = scale(rest[features], test[features])
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_rest).tolist()
    rates, totals = cluster_hit_rates(labels, rest["hit"].tolist())
    predictions = predict_with_clusters(km, rates, X_test, threshold)
    return compute_scores(predictions, test["hit"].tolist())



def main():
    data = load_data()

    print("Data shape:", data.shape)
    print("Class counts (1 = hit, 0 = out):")
    print(data["hit"].value_counts())
    baseline = 1 - data["hit"].mean()
    print("Baseline (always guess out) accuracy:", round(baseline, 4))

    explore_clusters(data)

    print("\n========== Part B: Predicting hits with clusters ==========")
    train, val, test, rest = split_data(data)

    k2, t2, f1_2 = tune_model(train, val, TWO_FEATURES)
    print("Exit velo + launch angle: best K =", k2, "threshold =", t2,
          "validation F1 =", round(f1_2, 4))
    k3, t3, f1_3 = tune_model(train, val, THREE_FEATURES)
    print("Exit velo + launch angle + spray angle: best K =", k3, "threshold =", t3,
          "validation F1 =", round(f1_3, 4))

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

    acc, prec, rec, f1 = final_test(rest, test, features, k, t)
    print("--- Final test results (K-Means) ---")
    print("Accuracy: ", round(acc, 4), " (baseline:", round(baseline, 4), ")")
    print("Precision:", round(prec, 4))
    print("Recall:   ", round(rec, 4))
    print("F1:       ", round(f1, 4))

    labels = ["Accuracy", "Precision", "Recall", "F1"]
    scores = [acc, prec, rec, f1]
    plt.figure(figsize=(7, 4.5))
    plt.bar(labels, scores, color="tab:green")
    plt.hlines(baseline, -0.4, 0.4, color="red", linestyle="--",
               label="Baseline accuracy (always guess out)")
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
