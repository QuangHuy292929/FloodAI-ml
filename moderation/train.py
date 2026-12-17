"""Huấn luyện ba bộ phân loại kiểm duyệt văn bản tiếng Việt và đo trên tập test chính thức của từng bộ dữ liệu."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from features import hand_features, normalize

D, OUT = Path("data"), Path("model")


def load_tasks():
    ct = {s: pd.read_parquet(D / f"ViCTSD__{s}.parquet") for s in ("train", "validation", "test")}
    hs = pd.read_parquet(D / "ViHSD__train.parquet"); sp = pd.read_parquet(D / "ViSpamReviews__train.parquet")
    pick = lambda df, t: df[df.type == t]
    return {
        "toxic": {"source": "ViCTSD (tarudesu/ViCTSD) - nhãn Toxicity",
                  "train": (ct["train"].Comment, ct["train"].Toxicity), "dev": (ct["validation"].Comment, ct["validation"].Toxicity),
                  "test": (ct["test"].Comment, ct["test"].Toxicity)},
        "abusive": {"source": "ViHSD (visolex/ViHSD) - nhãn label_id>=1 (xúc phạm hoặc thù ghét)",
                    **{k: (pick(hs, t).free_text, (pick(hs, t).label_id >= 1).astype(int)) for k, t in (("train", "train"), ("dev", "dev"), ("test", "test"))}},
        "spam": {"source": "ViSpamReviews (visolex/ViSpamReviews) - nhãn Label",
                 **{k: (pick(sp, t).Comment, pick(sp, t).Label) for k, t in (("train", "train"), ("dev", "dev"), ("test", "test"))}},
    }


def clean(pair):
    x, y = pair; keep = x.notna() & (x.astype(str).str.strip() != "")
    return x[keep].astype(str), y[keep]


def dedupe_against_train(task):
    """Loại bình luận dev/test trùng nguyên văn với train (tránh đo thổi phồng)."""
    seen = set(normalize(t) for t in task["train"][0])
    removed = {}
    for split in ("dev", "test"):
        x, y = task[split]; keep = [normalize(t) not in seen for t in x]
        removed[split] = int(len(x) - sum(keep))
        task[split] = (x[keep], y[keep])
    return removed


def vectorizers():
    return (TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=150000),
            TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=250000))


def matrix(vecs, texts, fit=False):
    parts = [(v.fit_transform(texts) if fit else v.transform(texts)) for v in vecs]
    return sparse.hstack(parts + [hand_features(texts)]).tocsr()


def thresholds(y, p):
    """review: ngưỡng thấp nhất giữ recall >= 0.85; reject: ngưỡng thấp nhất đạt precision >= 0.85 (trên dev)."""
    order = np.unique(np.round(p, 4)); best_review, best_reject = float(order.min()), 1.01
    for t in order:
        pred = p >= t
        if pred.sum() == 0: continue
        if recall_score(y, pred) >= 0.85: best_review = max(best_review, float(t))
    for t in sorted(order):
        pred = p >= t
        if pred.sum() >= 5 and precision_score(y, pred, zero_division=0) >= 0.85: best_reject = float(t); break
    return best_review, best_reject


def main():
    OUT.mkdir(exist_ok=True); report = {"trained_at": datetime.now(timezone.utc).isoformat(), "tasks": {}}
    for name, task in load_tasks().items():
        for split in ("train", "dev", "test"):
            task[split] = clean(task[split])
        removed = dedupe_against_train(task)
        vecs = vectorizers(); Xtr = matrix(vecs, list(task["train"][0]), fit=True); ytr = np.asarray(task["train"][1])
        clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced", solver="liblinear").fit(Xtr, ytr)
        Xdev = matrix(vecs, list(task["dev"][0])); ydev = np.asarray(task["dev"][1]); pdev = clf.predict_proba(Xdev)[:, 1]
        review, reject = thresholds(ydev, pdev)
        Xte = matrix(vecs, list(task["test"][0])); yte = np.asarray(task["test"][1]); pte = clf.predict_proba(Xte)[:, 1]
        res = {"source": task["source"], "n_train": int(len(ytr)), "n_dev": int(len(ydev)), "n_test": int(len(yte)),
               "removed_duplicates_vs_train": removed, "positive_rate_test": round(float(yte.mean()), 4),
               "roc_auc": round(float(roc_auc_score(yte, pte)), 4), "pr_auc": round(float(average_precision_score(yte, pte)), 4),
               "thresholds_from_dev": {"review": round(review, 4), "reject": round(reject, 4)}}
        for label, thr in (("at_review", review), ("at_reject", reject), ("at_0.5", 0.5)):
            pred = pte >= thr
            res[label] = {"threshold": round(float(thr), 4), "precision": round(float(precision_score(yte, pred, zero_division=0)), 4),
                          "recall": round(float(recall_score(yte, pred)), 4), "f1": round(float(f1_score(yte, pred)), 4),
                          "flagged_rate": round(float(pred.mean()), 4)}
        report["tasks"][name] = res
        joblib.dump({"vecs": vecs, "clf": clf, "review": review, "reject": reject}, OUT / f"{name}.joblib", compress=3)
        print(name, json.dumps({k: res[k] for k in ("n_test", "positive_rate_test", "roc_auc", "pr_auc", "at_review", "at_reject")}, ensure_ascii=False))
    (OUT / "metrics.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
