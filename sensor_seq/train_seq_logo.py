#!/usr/bin/env python3
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = np.load("data/processed/windows_seq.npz")
X_seq = data["X"]          # (N, 20, 3)
y = data["y"].astype(int)
groups = data["groups"]

# Chuyển (N, 20, 3) -> (N, 60) + thêm tổng/đỉnh nhanh ở cuối nếu cần
N, T, C = X_seq.shape
X = X_seq.reshape(N, T * C).astype(np.float32)

logo = LeaveOneGroupOut()
make_model = lambda: make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=400,
        early_stopping=True,
        random_state=42,
    ),
)

y_true_all, y_pred_all = [], []
for tr, te in logo.split(X, y, groups):
    clf = make_model()
    clf.fit(X[tr], y[tr])
    y_true_all.extend(y[te])
    y_pred_all.extend(clf.predict(X[te]))

macro_f1 = f1_score(y_true_all, y_pred_all, average="macro")
print(f"=== Seq-MLP | LOGO macro-F1 = {macro_f1:.3f} ===")
print(confusion_matrix(y_true_all, y_pred_all, labels=[0, 1, 2]))
print(classification_report(y_true_all, y_pred_all, labels=[0, 1, 2], digits=3))

final_clf = make_model()
final_clf.fit(X, y)
joblib.dump({"model": final_clf, "win_len": T, "channels": C}, "vib_seq_detector.joblib")
print("Đã lưu vib_seq_detector.joblib")
