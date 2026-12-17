r"""Tải bản đồ tĩnh/tham số OS-LISFLOOD v4.x của JRC: tiếp tục được khi đứt, kiểm tra kích thước.

python -m lisflood_glofas.download_static --dest D:\...\lisflood_static_v4 [--include-water-demand] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse

import httpx

ROOT = ("https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/CEMS-GLOFAS/"
        "LISFLOOD_static_and_parameter_maps_for_GloFAS/v1.1.1_OS-LISFLOOD-v4.x/")
CHUNK = 1 << 20


def retry(call, *args, **kwargs):
    for attempt in range(6):
        try:
            r = call(*args, **kwargs)
            r.raise_for_status()
            return r
        except httpx.HTTPError:
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def list_files(client: httpx.Client, url: str) -> list[str]:
    stack, files = [url], []
    while stack:
        d = stack.pop()
        r = retry(client.get, d)
        for h in re.findall(r'<a href="([^"?]+)"', r.text):
            if h.startswith(("/", "..", "http")):
                continue
            (stack if h.endswith("/") else files).append(urljoin(d, h))
    return files


def local_path(dest: Path, url: str) -> Path:
    rel = unquote(urlparse(url).path[len(urlparse(ROOT).path):])
    target = (dest / rel).resolve()
    if dest.resolve() not in target.parents:  # chặn tên file thoát khỏi thư mục đích
        raise ValueError(f"Đường dẫn không an toàn: {rel}")
    return target


def fetch(client: httpx.Client, url: str, size: int, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == size:
        return "có sẵn"
    part = path.with_name(path.name + ".part")
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with client.stream("GET", url, headers=headers, timeout=60) as r:
                if r.status_code == 200 and have:
                    part.unlink()
                    have = 0
                elif r.status_code not in (200, 206):
                    r.raise_for_status()
                with part.open("ab" if have else "wb") as f:
                    for chunk in r.iter_bytes(CHUNK):
                        f.write(chunk)
            if part.stat().st_size == size:
                part.replace(path)
                return "đã tải"
        except httpx.HTTPError:
            pass
        time.sleep(min(2 ** attempt, 60))
    raise RuntimeError(f"Tải thất bại: {url}")


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--dest", required=True, type=Path)
    p.add_argument("--include-water-demand", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args(argv)
    with httpx.Client(follow_redirects=True, timeout=120, headers={"Accept-Encoding": "identity"}) as client:
        urls = list_files(client, ROOT)
        if not a.include_water_demand:
            urls = [u for u in urls if "/Water_demand/" not in u]
        sizes = {u: int(retry(client.head, u).headers["content-length"]) for u in urls}
        a.dest.mkdir(parents=True, exist_ok=True)
        need = sum(s for u, s in sizes.items()
                   if not (local_path(a.dest, u).exists() and local_path(a.dest, u).stat().st_size == s))
        free = shutil.disk_usage(a.dest).free
        print(f"{len(urls)} file, tổng {sum(sizes.values()) / 2**30:.2f} GiB, còn cần tải "
              f"{need / 2**30:.2f} GiB, ổ còn trống {free / 2**30:.1f} GiB")
        if a.dry_run:
            return 0
        if free < need + 5 * 2**30:
            print("Không đủ chỗ (cần dư tối thiểu 5 GiB).", file=sys.stderr)
            return 1
        failed = 0
        with ThreadPoolExecutor(a.workers) as pool:
            jobs = {u: pool.submit(fetch, client, u, sizes[u], local_path(a.dest, u)) for u in urls}
            for u, job in jobs.items():
                try:
                    print(f"{job.result():8s} {unquote(u[len(ROOT):])}", flush=True)
                except Exception as error:
                    failed += 1
                    print(f"LỖI      {unquote(u[len(ROOT):])}: {error}", file=sys.stderr, flush=True)
        print("Xong." if not failed else f"{failed} file lỗi, chạy lại để tiếp tục.")
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
