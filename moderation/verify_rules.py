"""Điểm "cần kiểm chứng" theo luật: nhận diện văn phong tin đồn dây chuyền và tin nhạy cảm KHÔNG dẫn nguồn.

Đây KHÔNG phải kiểm tra sự thật. Nó chỉ cho biết bài có dấu hiệu tin đồn để người duyệt xem kỹ.
Bài có tin nhạy cảm (vỡ đập, có người chết,...) vẫn có thể hoàn toàn đúng: điểm chỉ tăng mạnh khi
đi kèm dấu hiệu truyền miệng/chia sẻ dây chuyền hoặc thiếu nguồn.
"""
from __future__ import annotations

import re

from spam_rules import _fold

SENSITIVE = ["vo dap", "dut dap", "vo ho", "xa lu", "sap cau", "chet nguoi", "nguoi chet", "mat tich", "song than",
             "dong dat", "tran dap", "cuon troi", "sat lo", "vo de", "sap nha"]
HEARSAY = ["nghe noi", "nghe don", "theo nguon tin", "co tin", "nguoi ta noi", "chua kiem chung", "chua xac thuc",
           "nghe bao", "co nguoi bao", "tin don", "nghe dau"]
CHAIN = ["share gap", "chia se gap", "chia se de moi nguoi", "chia se cho moi nguoi", "lan truyen", "chuyen tiep",
         "forward", "ai cung nen biet", "doc ky", "gui cho nguoi than", "chia se ngay", "share ngay", "tin nong"]
SOURCE = ["theo ubnd", "theo dai", "theo thong bao", "theo ban tin", "kttv", "khi tuong thuy van", "chinh quyen",
          "da xac nhan", "cong van", "thong bao chinh thuc", "theo cong an", "theo so ", "theo bo ", "gov.vn",
          "phong chong thien tai", "ban chi huy", "theo bao ", "nguon:"]
EXAGGERATION = ["hang tram", "hang nghin", "hang van", "toan bo", "100%", "khong con ai", "het sach", "tan hoang"]


def _hits(folded: str, words: list[str]) -> list[str]:
    return [w for w in words if w in folded]


def verify_score(text: str) -> dict:
    raw = str(text or ""); f = _fold(raw); signals: list[str] = []
    score = 0.0
    sens, hear, chain, src, exag = (_hits(f, SENSITIVE), _hits(f, HEARSAY), _hits(f, CHAIN), _hits(f, SOURCE),
                                    _hits(f, EXAGGERATION))
    if sens: score += min(len(sens), 2) * 0.15; signals.append("tin nhạy cảm (" + ", ".join(sens[:2]) + ")")
    if hear: score += 0.3; signals.append("văn phong truyền miệng (" + hear[0] + ")")
    if chain: score += 0.35; signals.append("kêu gọi chia sẻ dây chuyền (" + chain[0] + ")")
    if exag: score += 0.15; signals.append("số liệu/từ ngữ phóng đại (" + exag[0] + ")")
    letters = [c for c in raw if c.isalpha()]
    if len(letters) >= 15 and sum(c.isupper() for c in letters) / len(letters) > 0.7 and raw.count("!") >= 3:
        score += 0.05; signals.append("viết hoa và nhiều dấu chấm than")
    if src and score > 0:
        score -= 0.35; signals.append("có dẫn nguồn (" + src[0].strip() + ")")
    score = max(0.0, min(score, 1.0))
    level = "HIGH" if score >= 0.6 else "MEDIUM" if score >= 0.35 else "LOW"
    return {"score": round(score, 4), "level": level, "signals": signals}
