import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

df = pd.read_csv('cleaned_hits.csv')


df_tr, df_te = train_test_split(df,test_size=0.2,random_state=42)
df_tr, df_val = train_test_split(df_tr,test_size=0.2,random_state=21)



feature_cols = ['hc_x','hc_y','launch_speed','launch_angle','bat_speed','swing_length','attack_angle','attack_direction','swing_path_tilt','intercept_ball_minus_batter_pos_x_inches','intercept_ball_minus_batter_pos_y_inches','spray_angle']

K_RANGE = list(range(5, 32, 2))

def make_scaler(df_fit, cols):
    """Return a function that z-scores `cols` using the mean/std of df_fit.

    The scaler is fit on training data only so validation/test data don't leak in.
    Without scaling, Area (~100,000) dominates the distance and features like
    Eccentricity (~0.8) are effectively ignored.
    """
    mu = df_fit[cols].mean()
    sd = df_fit[cols].std()

    def scale(df):
        out = df.copy()
        out[cols] = (df[cols] - mu) / sd
        return out
    return scale


def best_k_for_subset(df_tr, df_va, cols, k_range=K_RANGE):
    """Try every k for one feature subset; return (best_f1, best_k)."""
    best = (0, None)
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(df_tr[cols].values, df_tr['hit'].values)
        f1 = f1_score(df_va['hit'], model.predict(df_va[cols].values))
        if f1 > best[0]:
            best = (f1, k)
    return best


def forward_selection(df_tr, df_va, cols, k_range=K_RANGE):
    """
    Start with no features. Each round, add the single feature that gives the
    highest validation F1 (over all k). Stop when no feature improves F1.
    Much faster than searching all 2^16 subsets (which i realised would take 22 days).
    """
    chosen = []
    best_f1, best_k = 0, None
    remaining = list(cols)
    while remaining:
        round_best = (0, None, None)  # (f1, feature, k)
        for f in remaining:
            f1, k = best_k_for_subset(df_tr, df_va, chosen + [f], k_range)
            if f1 > round_best[0]:
                round_best = (f1, f, k)
        if round_best[0] <= best_f1:
            break
        best_f1, f, best_k = round_best
        chosen.append(f)
        remaining.remove(f)
        print(f'  added {f:<20} F1={best_f1:.4f}  k={best_k}')
    return best_f1, chosen, best_k

forward_selection(df_tr, df_val, feature_cols)