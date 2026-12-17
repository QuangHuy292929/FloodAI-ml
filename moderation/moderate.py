"""Bộ kiểm duyệt hỗ trợ người duyệt: xếp mức ưu tiên và nêu lý do. Không tự duyệt hay tự xóa bài.

- toxic, abusive: hồi quy logistic trên TF-IDF (huấn luyện bằng train.py từ ViCTSD và ViHSD).
- spam: luật (spam_rules.py). Mô hình spam học từ đánh giá sản phẩm bị loại vì lệch miền (xem README).
"""
from __future__ import annotations

from pathlib import Path

import joblib
from scipy import sparse

from features import hand_features
from spam_rules import spam_score
from verify_rules import verify_score

MODEL_VERSION = "moderation-v1 (toxic+abusive: tfidf-lr, spam: rules)"
# Ngưỡng chọn thận trọng cho miền tin mưa lũ (xem domain_check.py). Chỉnh trên bộ mẫu nhỏ tự viết nên chỉ là điểm xuất phát.
STYLE_MEDIUM = 0.85  # tại ngưỡng này độ chính xác trên tập valid ReINTEL là 0.88 nhưng recall chỉ 0.34
T = {"abusive_review": 0.90, "abusive_high": 0.97, "toxic_review": 0.50, "toxic_high": 0.90,
     "spam_review": 0.50, "spam_high": 0.80}


class Moderator:
    def __init__(self, model_dir: Path):
        self.models = {n: joblib.load(Path(model_dir) / f"{n}.joblib") for n in ("toxic", "abusive")}
        extra = Path(model_dir) / "unreliable.joblib"  # tùy chọn: mô hình văn phong tin không đáng tin (VLSP ReINTEL)
        self.unreliable = joblib.load(extra) if extra.exists() else None

    def _score(self, name: str, text: str) -> float:
        m = self.models[name]
        parts = [v.transform([text]) for v in m["vecs"]] + [hand_features([text])]
        return float(m["clf"].predict_proba(sparse.hstack(parts).tocsr())[0, 1])

    def _style(self, text: str) -> float | None:
        if self.unreliable is None:
            return None
        m = self.unreliable
        parts = [v.transform([text]) for v in m["vecs"]] + [hand_features([text])]
        return round(float(m["clf"].predict_proba(sparse.hstack(parts).tocsr())[0, 1]), 4)

    def _verification(self, text: str) -> dict:
        v = verify_score(text)
        style = self._style(text)
        if style is not None:
            v["style_score"] = style
            if style >= STYLE_MEDIUM and v["level"] == "LOW":  # mô hình yếu: chỉ nâng lên MEDIUM khi điểm rất cao
                v["level"] = "MEDIUM"; v["signals"].append(f"văn phong giống tin không đáng tin (mô hình ReINTEL, {style:.2f})")
        return v

    def assess(self, text: str) -> dict:
        text = str(text or "").strip()
        if not text:
            return {"suggestion": "LIKELY_OK", "scores": {"toxic": 0.0, "abusive": 0.0, "spam": 0.0}, "reasons": [],
                    "verification": {"score": 0.0, "level": "LOW", "signals": []}, "model_version": MODEL_VERSION}
        spam, signals = spam_score(text)
        scores = {"toxic": round(self._score("toxic", text), 4), "abusive": round(self._score("abusive", text), 4),
                  "spam": round(spam, 4)}
        high = [n for n in scores if scores[n] >= T[f"{n}_high"]]
        review = [n for n in scores if scores[n] >= T[f"{n}_review"]]
        suggestion = "REVIEW_HIGH" if high else "REVIEW" if review else "LIKELY_OK"
        reasons = [{"toxic": "ngôn từ độc hại", "abusive": "ngôn từ xúc phạm", "spam": "dấu hiệu spam/quảng cáo"}[n]
                   + (f" ({', '.join(signals)})" if n == "spam" and signals else "") for n in (high or review)]
        return {"suggestion": suggestion, "scores": scores, "reasons": reasons,
                "verification": self._verification(text), "model_version": MODEL_VERSION}
