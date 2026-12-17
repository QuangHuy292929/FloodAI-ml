"""Chuẩn hóa văn bản và đặc trưng thủ công dùng chung cho huấn luyện và phục vụ."""
from __future__ import annotations

import re
import unicodedata

import numpy as np
from scipy import sparse

URL = re.compile(r"(https?://|www\.|\b[\w-]+\.(com|vn|net|org|info|xyz)\b)", re.I)
PHONE = re.compile(r"(\+?84|0)[\s.\-]?\d{2,3}[\s.\-]?\d{3}[\s.\-]?\d{3,4}")
REPEAT = re.compile(r"(.)\1{3,}")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = REPEAT.sub(lambda m: m.group(1) * 2, text)  # "hayyyyy" -> "hayy"
    return re.sub(r"\s+", " ", text).strip()


def hand_features(texts) -> sparse.csr_matrix:
    rows = []
    for raw in texts:
        t = str(raw)
        n = max(len(t), 1)
        letters = [c for c in t if c.isalpha()]
        rows.append([
            1.0 if URL.search(t) else 0.0, 1.0 if PHONE.search(t) else 0.0,
            len(REPEAT.findall(t)) / 5.0, sum(c.isupper() for c in letters) / max(len(letters), 1),
            min(n, 2000) / 2000.0, sum(not c.isalnum() and not c.isspace() for c in t) / n,
            1.0 if n < 12 else 0.0])
    return sparse.csr_matrix(np.asarray(rows, dtype=float))
