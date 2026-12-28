#!/usr/bin/env python3
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut

df = pd.read_csv("data/processed/windows_features.csv")
drop_cols = {"group_id", "session_id", "note", "start_idx", "label"}
feature_cols = [c for c in df.columns if c not in drop_cols]

X = df[feature_cols].to_numpy(dtype=float)
y = df["label"].to_numpy(dtype=int)
groups = df["group_id"].to_numpy()
logo = LeaveOneGroupOut()

models = {
    "RandomForest": lambda: RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    ),
    "HistGB": lambda: HistGradientBoostingClassifier(
        max_depth=5, learning_rate=0.05, random_state=42
    ),
}

best_name, best_f1 = None, -1.0
for name, make_clf in models.items():
    y_true_all, y_pred_all, group_acc = [], [], []
    for train_idx, test_idx in logo.split(X, y, groups):
        clf = make_clf()
        clf.fit(X[train_idx], y[train_idx])
        preds = clf.predict(X[test_idx])
        y_true_all.extend(y[test_idx])
        y_pred_all.extend(preds)
        group_acc.append((groups[test_idx][0], int(y[test_idx][0]), float((preds == y[test_idx]).mean())))

    macro_f1 = f1_score(y_true_all, y_pred_all, average="macro")
    print(f"\n=== {name} | LOGO macro-F1 = {macro_f1:.3f} ===")
    print(confusion_matrix(y_true_all, y_pred_all, labels=[0, 1, 2]))
    print(classification_report(y_true_all, y_pred_all, labels=[0, 1, 2], digits=3))
    weak = sorted(group_acc, key=lambda t: t[2])[:4]
    print("Phiên yếu nhất:", [(g, f"lbl{l}", f"{acc:.2f}") for g, l, acc in weak])

    if macro_f1 > best_f1:
        best_f1 = macro_f1
        best_name = name

final_clf = models[best_name]()
final_clf.fit(X, y)
joblib.dump({"model": final_clf, "features": feature_cols, "win_len": 20, "dt": 0.1}, "vib_detector.joblib")
print(f"\nĐã lưu vib_detector.joblib ({best_name}, LOGO macro-F1={best_f1:.3f})")
