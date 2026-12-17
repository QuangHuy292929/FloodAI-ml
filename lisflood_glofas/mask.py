"""Mặt nạ lưu vực từ mạng sông (ldd) và kiểm tra ô lưới của trạm bằng diện tích góp nước."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

# Mã ldd kiểu bàn phím số (PCRaster): (bước hàng theo hướng bắc→nam, bước cột)
_DIRS = {1: (1, -1), 2: (1, 0), 3: (1, 1), 4: (0, -1), 6: (0, 1), 7: (-1, -1), 8: (-1, 0), 9: (-1, 1)}


class MaskError(RuntimeError):
    pass


def read_field(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đọc biến 2D đầu tiên (không phải lat/lon/crs) cùng trục; trả (dữ liệu, lat, lon)."""
    with Dataset(path) as ds:
        lat, lon = np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:])
        for name, v in ds.variables.items():
            if name not in ("lat", "lon", "crs") and v.ndim == 2:
                return np.ma.filled(v[:].astype(float), np.nan), lat, lon
    raise MaskError(f"{path} không có biến 2D.")


def cell_of(lat: np.ndarray, lon: np.ndarray, latitude: float, longitude: float) -> tuple[int, int]:
    i, j = int(np.abs(lat - latitude).argmin()), int(np.abs(lon - longitude).argmin())
    if abs(lat[i] - latitude) > 0.026 or abs(lon[j] - longitude) > 0.026:
        raise MaskError(f"Tọa độ {latitude},{longitude} nằm ngoài lưới.")
    return i, j


def catchment_mask(ldd: np.ndarray, lat: np.ndarray, outlets: list[tuple[int, int]]) -> np.ndarray:
    """True cho mọi ô có đường chảy xuôi dòng đi qua một ô trong `outlets`."""
    n_rows, n_cols = ldd.shape
    sign = 1 if lat[0] > lat[-1] else -1  # lat giảm dần: hàng tăng = đi về phía nam
    rr, cc = np.indices(ldd.shape)
    dest = np.full(ldd.size, -1, dtype=np.int64)
    code = np.where(np.isfinite(ldd), ldd, 0).astype(int)
    for k, (dr, dc) in _DIRS.items():
        sel = code == k
        r, c = rr[sel] + dr * sign, cc[sel] + dc
        ok = (r >= 0) & (r < n_rows) & (c >= 0) & (c < n_cols)
        idx = np.flatnonzero(sel.ravel())
        dest[idx[ok]] = (r[ok] * n_cols + c[ok])
    inside = np.zeros(ldd.size, dtype=bool)
    frontier = np.array([r * n_cols + c for r, c in outlets], dtype=np.int64)
    inside[frontier] = True
    while frontier.size:
        upstream = np.flatnonzero(np.isin(dest, frontier) & ~inside)
        inside[upstream] = True
        frontier = upstream
    return inside.reshape(ldd.shape)


def write_mask(mask: np.ndarray, lat: np.ndarray, lon: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as d:
        d.createDimension("lat", len(lat)); d.createDimension("lon", len(lon))
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        v = d.createVariable("mask", "i1", ("lat", "lon"), zlib=True)
        v.long_name = "catchment mask (1 = inside)"
        v[:] = mask.astype("i1")


def upstream_area_km2(upArea_nc: Path, stations) -> dict[str, float]:
    area, lat, lon = read_field(upArea_nc)
    return {code: float(area[cell_of(lat, lon, la, lo)]) / 1e6 for code, la, lo in stations}


def load_registry_grids(registry_json: Path, codes: list[str] | None = None) -> dict[str, tuple[float, float, float]]:
    data = json.loads(Path(registry_json).read_text(encoding="utf-8"))
    return {loc["code"]: (loc["grid"]["latitude"], loc["grid"]["longitude"], loc["grid"]["upstreamAreaKm2"])
            for loc in data["locations"] if loc.get("grid") and (codes is None or loc["code"] in codes)}


def check_grid(static_dir: Path, registry_json: Path, codes: list[str], tolerance: float = 0.05) -> list[dict]:
    """So diện tích góp nước trong bản đồ với registry cho từng trạm; lệch quá `tolerance` (tỷ lệ) là ô sai."""
    grids = load_registry_grids(registry_json, codes)
    upa = Path(static_dir) / "Catchments_morphology_and_river_network" / "upArea_repaired.nc"
    areas = upstream_area_km2(upa, [(c, g[0], g[1]) for c, g in grids.items()])
    rows = []
    for code, (la, lo, expected) in grids.items():
        got = areas[code]
        rows.append({"station": code, "lat": la, "lon": lo, "registry_km2": expected, "map_km2": round(got, 1),
                     "relative_diff": round(abs(got - expected) / expected, 4),
                     "ok": abs(got - expected) / expected <= tolerance})
    return rows
