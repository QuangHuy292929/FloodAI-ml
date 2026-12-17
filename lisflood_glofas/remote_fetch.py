r"""Chạy trên máy có đường truyền tốt (Colab/VPS): tải từng file, cắt theo khung, xóa bản gốc, đóng gói zip.

python -m lisflood_glofas.remote_fetch --work /content/work --out /content/lisflood_static_cut.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import unquote

import httpx

from .cut_static import cut_file
from .range_cut import CENTRAL_BBOX, RangeUnsupported, cut_remote
from .download_static import ROOT, fetch, list_files, local_path, retry

PRIORITY = ["Main", "Catchments_morphology_and_river_network", "GloFASv4.0_calibrated_parameters",
            "Land_use", "Soil_properties", "Lakes_Reservoirs_ID_tables", "Vegetation_properties", "Water_demand"]


def order(url: str) -> tuple[int, str]:
    top = unquote(url[len(ROOT):]).split("/")[0]
    return (PRIORITY.index(top) if top in PRIORITY else len(PRIORITY), url)


def _remote_filesystem():
    import aiohttp
    import fsspec
    return fsspec.filesystem("http", headers={"Accept-Encoding": "identity"},
                             client_kwargs={"timeout": aiohttp.ClientTimeout(total=900)})


def process(client, url: str, size: int, raw_dir: Path, cut_dir: Path, bbox, fs=None) -> dict:
    rel = unquote(url[len(ROOT):])
    target = cut_dir / rel
    if target.exists():
        return {"file": rel, "status": "có sẵn"}
    if url.endswith(".map"):  # PCRaster: không cắt được ở đây và đã có bản .nc tương ứng, khỏi tải
        return {"file": rel, "status": "bỏ qua .map"}
    if fs is not None and url.endswith(".nc"):
        try:
            with fs.open(url, "rb", block_size=1 << 20, cache_type="readahead") as meta,                     fs.open(url, "rb", cache_type="none") as raw_file:
                r, c = cut_remote(meta, raw_file, target, bbox)
            return {"file": rel, "status": f"vùng {r}x{c}"}
        except RangeUnsupported as error:
            print(f"  (tải đủ file {rel}: {error})", flush=True)
    raw = local_path(raw_dir, url)
    print(f"  ... đang tải {rel} ({size / 2**20:.0f} MiB)", flush=True)
    fetch(client, url, size, raw)
    print(f"  ... tải xong {rel}, đang cắt", flush=True)
    if raw.suffix == ".nc":
        cells = cut_file(raw, target, bbox)
        status = f"cắt {cells[0]}x{cells[1]}"
    else:  # csv/txt/ldd .map: giữ nguyên (nhỏ); .map không cắt được ở đây
        target.parent.mkdir(parents=True, exist_ok=True)
        raw.replace(target) if raw.suffix != ".map" else None
        status = "sao chép" if raw.suffix != ".map" else "bỏ qua .map"
    if raw.exists():
        raw.unlink()
    return {"file": rel, "status": status}


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--raw-dir", type=Path, help="Thư mục tạm cho bản gốc (mặc định: <work>/raw)")
    p.add_argument("--bbox", nargs=4, type=float, default=list(CENTRAL_BBOX),
                   metavar=("LAT_MIN", "LAT_MAX", "LON_MIN", "LON_MAX"))
    p.add_argument("--include-water-demand", action="store_true")
    p.add_argument("--full-download", action="store_true", help="Tải đủ từng file rồi cắt (chậm), thay vì đọc theo vùng")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    raw_dir, cut_dir = a.raw_dir or a.work / "raw", a.work / "cut"
    with httpx.Client(follow_redirects=True, timeout=120, headers={"Accept-Encoding": "identity"}) as client:
        urls = sorted(list_files(client, ROOT), key=order)
        if not a.include_water_demand:
            urls = [u for u in urls if "/Water_demand/" not in u]
        sizes = {u: int(retry(client.head, u).headers["content-length"]) for u in urls}
        print(f"{len(urls)} file ({sum(sizes.values()) / 2**30:.2f} GiB nếu tải đủ); chế độ: "
              f"{'tải đủ' if a.full_download else 'đọc theo vùng'}", flush=True)
        done, failed = [], 0
        with ThreadPoolExecutor(a.workers) as pool:
            fs = None if a.full_download else _remote_filesystem()
            jobs = {pool.submit(process, client, u, sizes[u], raw_dir, cut_dir, tuple(a.bbox), fs): u for u in urls}
            for job in as_completed(jobs):
                u = jobs[job]
                try:
                    r = job.result()
                    done.append(r)
                    print(f"{r['status']:14s} {r['file']}", flush=True)
                except Exception as error:
                    failed += 1
                    print(f"LỖI            {unquote(u[len(ROOT):])}: {error}", file=sys.stderr, flush=True)
    files = sorted(f for f in cut_dir.rglob("*") if f.is_file())
    manifest = {"bbox_lat_min_lat_max_lon_min_lon_max": a.bbox, "source": ROOT, "failed": failed,
                "files": {str(f.relative_to(cut_dir)): {"bytes": f.stat().st_size,
                                                        "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                          for f in files}}
    (cut_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(cut_dir.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(cut_dir))
    print(f"Đóng gói {a.out} ({a.out.stat().st_size / 2**20:.1f} MiB); lỗi: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
