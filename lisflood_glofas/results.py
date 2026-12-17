"""Đọc lưu lượng LISFLOOD tại ô trạm và ghi JSON đúng hình dạng Open-Meteo Flood API."""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

UNIT = "m³/s"


class ResultError(RuntimeError):
    pass


def read_discharge(path: Path, var: str, stations, days: int) -> dict[str, list[float]]:
    from netCDF4 import Dataset
    if not Path(path).exists():
        raise ResultError(f"Không thấy {path}; kiểm tra repDischargeMaps và tên tệp.")
    with Dataset(path) as ds:
        lat_name = "lat" if "lat" in ds.variables else "y"
        lon_name = "lon" if "lon" in ds.variables else "x"
        lats, lons = np.asarray(ds.variables[lat_name][:]), np.asarray(ds.variables[lon_name][:])
        data = np.ma.filled(ds.variables[var][:].astype(float), np.nan)
    if data.ndim != 3 or data.shape[0] != days:
        raise ResultError(f"Chuỗi lưu lượng có {data.shape[0] if data.ndim else 0} bước, cần {days}.")
    out = {}
    for code, lat, lon in stations:
        i, j = int(np.abs(lats - lat).argmin()), int(np.abs(lons - lon).argmin())
        if abs(lats[i] - lat) > 0.026 or abs(lons[j] - lon) > 0.026:
            raise ResultError(f"Trạm {code} nằm ngoài lưới đầu ra.")
        values = data[:, i, j]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ResultError(f"Lưu lượng không hợp lệ tại {code}.")
        out[code] = [float(v) for v in values]
    return out


def write_result(results_dir: Path, station, today: date, values: list[float], now: datetime) -> Path:
    body = {
        "latitude": station.latitude, "longitude": station.longitude,
        "generationtime_ms": 0.0, "utc_offset_seconds": 0, "timezone": "GMT",
        "timezone_abbreviation": "GMT",
        "daily_units": {"time": "iso8601", "river_discharge": UNIT},
        "daily": {"time": [(today + timedelta(days=i)).isoformat() for i in range(len(values))],
                  "river_discharge": values},
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{station.code}.json"
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(body), encoding="utf-8")
    os.replace(tmp, path)
    stamp = int(now.timestamp())
    init = int(datetime(today.year, today.month, today.day, tzinfo=timezone.utc).timestamp())
    meta = results_dir / "meta.json"
    tmp = meta.with_suffix(".json.part")
    tmp.write_text(json.dumps({"last_run_initialisation_time": init, "last_run_availability_time": stamp,
                               "last_run_modification_time": stamp}), encoding="utf-8")
    os.replace(tmp, meta)
    return path
