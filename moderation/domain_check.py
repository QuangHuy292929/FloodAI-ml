"""Kiểm tra nhanh trên bộ mẫu tự viết (xem domain_samples.json). Không phải benchmark."""
import json
from pathlib import Path

from moderate import Moderator

samples = json.loads(Path("domain_samples.json").read_text(encoding="utf-8"))
m = Moderator(Path("model"))
want_flag = {"ok": False, "spam": True, "abusive": True}
rows = {k: [m.assess(t) for t in samples[k]] for k in want_flag}
tp = sum(r["suggestion"] != "LIKELY_OK" for k in ("spam", "abusive") for r in rows[k])
n_bad = len(rows["spam"]) + len(rows["abusive"])
fp = sum(r["suggestion"] != "LIKELY_OK" for r in rows["ok"]); n_ok = len(rows["ok"])
fp_reject = sum(r["suggestion"] == "REVIEW_HIGH" for r in rows["ok"])
print(f"Bài hợp lệ bị gắn cờ: {fp}/{n_ok} (ưu tiên cao: {fp_reject}/{n_ok})")
for k in ("spam", "abusive"):
    f = sum(r["suggestion"] != "LIKELY_OK" for r in rows[k]); print(f"{k}: gắn cờ đúng {f}/{len(rows[k])}")
print("Các bài hợp lệ bị gắn cờ:")
for t, r in zip(samples["ok"], rows["ok"]):
    if r["suggestion"] != "LIKELY_OK": print(f"  [{r['suggestion']}] {r['scores']} :: {t[:90]}")
print("Các bài xấu KHÔNG bị gắn cờ:")
for k in ("spam", "abusive"):
    for t, r in zip(samples[k], rows[k]):
        if r["suggestion"] == "LIKELY_OK": print(f"  ({k}) {r['scores']} :: {t[:90]}")
