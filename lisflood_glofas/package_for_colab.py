"""Đóng gói mã cần thiết cho notebook Colab (colab_fetch_static.ipynb) thành lisflood_glofas_remote.zip.

    python lisflood_glofas/package_for_colab.py
"""
import zipfile
from pathlib import Path

FILES = ["__init__.py", "config.py", "cut_static.py", "range_cut.py", "download_static.py", "remote_fetch.py"]
HERE = Path(__file__).parent
OUT = HERE.parent / "lisflood_glofas_remote.zip"

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as archive:
    for name in FILES:
        archive.write(HERE / name, f"lisflood_glofas/{name}")
print(f"Created {OUT} ({OUT.stat().st_size:,} bytes)")
