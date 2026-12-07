import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import numpy as np



df = pd.read_csv('cleaned_hits.csv')


df_tr, df_te = train_test_split(df,test_size=0.2,random_state=42)
df_tr, df_val = train_test_split(df_tr,test_size=0.2,random_state=21)



X_tr = df_tr[["launch_speed",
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
    "spray_angle"
    ]].values
y_tr = df_tr['hit'].values

X_val = df_val[["launch_speed",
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
    "spray_angle"]].values
y_val = df_val['hit'].values

model = LogisticRegression()
model.fit(X_tr, y_tr)

y_pred = model.predict(X_val)

def best_threshold(X_tr, y_tr, X_val, y_val):
    model = LogisticRegression()
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_val)[:, 1]
    threshold = .35
    y_pred = (proba >= threshold).astype(int)

    best_t, best_f1 = .5, 0
    for t in np.arange(.05, .95, .01):
        f = f1_score(y_val, proba >= t)
        if f > best_f1:
            best_t, best_f1 = t, f
    print(best_t, best_f1)

Feature_cols = ["launch_speed",
    "launch_angle",
    "bat_speed",
    "swing_length",
    "attack_angle",
    "spray_angle"]

best_threshold(X_tr, y_tr, X_val, y_val)
best_threshold(df_tr[Feature_cols], y_tr, df_val[Feature_cols], y_val)

