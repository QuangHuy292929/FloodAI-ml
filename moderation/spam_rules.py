"""Điểm spam theo luật. Số điện thoại một mình KHÔNG bị tính: bài cứu hộ hợp lệ thường kèm số liên hệ."""
from __future__ import annotations

import re
import unicodedata

from features import PHONE, REPEAT, URL

ADS = ["vay tien", "lai suat", "cho vay", "no xau", "kiem tien", "thu nhap", "cong tac vien", "lam viec tai nha",
       "inbox", "freeship", "free ship", "giao hang", "dat hang", "mua 1 tang 1", "khuyen mai", "giam gia", "gia re",
       "cam ket loi nhuan", "dau tu", "chung khoan", "casino", "ca cuoc", "nha cai", "thuong nap", "sinh ly",
       "tang like", "tang follow", "zalo", "click", "link tai bio", "phim sex", "khong can von", "uy tin"]


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn").replace("đ", "d")


def spam_score(text: str) -> tuple[float, list[str]]:
    t = str(text or ""); f = _fold(t); signals: list[str] = []
    hits = sum(1 for k in ADS if k in f)
    score = min(hits, 3) * 0.22
    if hits: signals.append(f"từ khóa quảng cáo x{hits}")
    has_url, has_phone = bool(URL.search(t)), bool(PHONE.search(t))
    if has_url: score += 0.25; signals.append("liên kết")
    if has_phone and hits: score += 0.2; signals.append("số điện thoại kèm quảng cáo")
    letters = [c for c in t if c.isalpha()]
    runs = len(REPEAT.findall(t))  # chuỗi ký tự lặp >= 4 lần liên tiếp
    if runs >= 4: score += 0.55; signals.append("nhiều chuỗi ký tự lặp")
    elif runs >= 2: score += 0.3; signals.append("ký tự lặp bất thường")
    if len(letters) >= 12 and sum(c.isupper() for c in letters) / len(letters) > 0.7: score += 0.15; signals.append("viết hoa toàn bộ")
    words = re.findall(r"\w+", f)
    if len(words) >= 8 and len(set(words)) / len(words) < 0.45: score += 0.25; signals.append("lặp từ nhiều")
    return min(score, 1.0), signals
