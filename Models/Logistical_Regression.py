import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import sys, os


df = pd.read_csv('cleaned_hits.csv')


df_tr, df_te = train_test_split(df,test_size=0.2,random_state=42)
df_tr, df_val = train_test_split(df_tr,test_size=0.2,random_state=21)



X_tr = df_tr[["launch_speed","launch_angle","bat_speed","swing_length"]].values
y_tr = df_tr['hit'].values

X_val = df_val[["launch_speed","launch_angle","bat_speed","swing_length"]].values
y_val = df_val['hit'].values

model = LogisticRegression()
model.fit(X_tr, y_tr)

y_pred = model.predict(X_val)

print(classification_report(y_val, y_pred))