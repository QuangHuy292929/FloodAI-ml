"""Tải các bộ dữ liệu công khai dùng để huấn luyện vào data/ (không đưa dữ liệu vào git).

Nguồn (Hugging Face): tarudesu/ViCTSD, visolex/ViHSD, visolex/ViSpamReviews, truongpdd/vslp_2020_ReIntel.
Giấy phép và điều khoản sử dụng của từng bộ dữ liệu thuộc về tác giả của chúng: kiểm tra thẻ dữ liệu trước khi dùng ngoài mục đích học tập.

    python download_data.py
"""
from __future__ import annotations

from pathlib import Path

import httpx

DATASETS = ["tarudesu/ViCTSD", "visolex/ViHSD", "visolex/ViSpamReviews", "truongpdd/vslp_2020_ReIntel"]
OUT = Path(__file__).parent / "data"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    with httpx.Client(timeout=120, follow_redirects=True) as client:
        for dataset in DATASETS:
            response = client.get("https://datasets-server.huggingface.co/parquet", params={"dataset": dataset})
            response.raise_for_status()
            for item in response.json()["parquet_files"]:
                # tên tệp khớp với train.py: <TênBộ>__<split>.parquet (ReINTEL dùng tên viết gọn)
                name = dataset.split("/")[1]
                name = "ReINTEL" if "ReIntel" in name else name
                target = OUT / f"{name}__{item['split']}.parquet"
                data = client.get(item["url"])
                data.raise_for_status()
                target.write_bytes(data.content)
                print(f"{target.name}: {len(data.content):,} byte")


if __name__ == "__main__":
    main()
