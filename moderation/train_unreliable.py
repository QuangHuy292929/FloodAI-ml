"""Huấn luyện mô hình văn phong "tin không đáng tin" trên VLSP 2020 ReINTEL (tùy chọn) và ghi model/unreliable.joblib.

Kết quả đo trên tập valid của chính bộ dữ liệu (không phải miền tin mưa lũ). Chạy sau download_data.py:

    python train_unreliable.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from train import matrix, vectorizers

DATA, OUT = Path("data"), Path("model")


def main() -> None:
    train = pd.read_parquet(DATA / "ReINTEL__train.parquet").dropna()
    valid = pd.read_parquet(DATA / "ReINTEL__valid.parquet").dropna()
    duplicates = int(valid.text.isin(set(train.text)).sum())
    valid = valid[~valid.text.isin(set(train.text))]  # bỏ bài trùng với train để không đo thổi phồng
    vecs = vectorizers()
    clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", solver="liblinear").fit(
        matrix(vecs, list(train.text), fit=True), train.labels.values)
    probability = clf.predict_proba(matrix(vecs, list(valid.text)))[:, 1]
    y = valid.labels.values
    report = {"n_train": int(len(train)), "n_valid": int(len(y)), "removed_duplicates_vs_train": duplicates,
              "positive_rate_valid": round(float(y.mean()), 4), "roc_auc": round(float(roc_auc_score(y, probability)), 4),
              "pr_auc": round(float(average_precision_score(y, probability)), 4), "by_threshold": {}}
    for threshold in (0.5, 0.7, 0.85):
        predicted = probability >= threshold
        report["by_threshold"][str(threshold)] = {
            "precision": round(float(precision_score(y, predicted, zero_division=0)), 4),
            "recall": round(float(recall_score(y, predicted)), 4), "flagged_rate": round(float(np.mean(predicted)), 4)}
    OUT.mkdir(exist_ok=True)
    joblib.dump({"vecs": vecs, "clf": clf}, OUT / "unreliable.joblib", compress=3)
    (OUT / "metrics_unreliable.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
