"""Lấy mưa/nhiệt độ/ET0 theo ngày từ Open-Meteo và ghi forcing NetCDF cho LISFLOOD."""
from __future__ import annotations

import time
from datetime import date, timedelta

import httpx
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .config import Grid, RainConfig

DAILY = "precipitation_sum,temperature_2m_mean,et0_fao_evapotranspiration"
EPOCH = date(1970, 1, 1)


class ForcingError(RuntimeError):
    pass


def cell_centers(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Tâm ô theo lưới GloFAS: vĩ độ giảm dần (bắc -> nam), kinh độ tăng dần."""
    n_lat = int(round((grid.lat_max - grid.lat_min) / grid.step))
    n_lon = int(round((grid.lon_max - grid.lon_min) / grid.step))
    lats = grid.lat_max - grid.step * (np.arange(n_lat) + 0.5)
    lons = grid.lon_min + grid.step * (np.arange(n_lon) + 0.5)
    return np.round(lats, 6), np.round(lons, 6)


def _coarse(axis: np.ndarray, k: int) -> np.ndarray:
    idx = list(range(0, len(axis), k))
    if idx[-1] != len(axis) - 1:
        idx.append(len(axis) - 1)
    return axis[idx]


def _get(client: httpx.Client, url: str, params: dict) -> list[dict]:
    delay = 1.0
    for attempt in range(4):
        try:
            response = client.get(url, params=params, timeout=60)
            if response.status_code == 429 or response.status_code >= 500:
                raise httpx.HTTPStatusError("retry", request=response.request, response=response)
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, list) else [data]
        except (httpx.TransportError, httpx.HTTPStatusError) as error:
            if attempt == 3:
                raise ForcingError(f"Open-Meteo lỗi: {error}") from error
            time.sleep(delay)
            delay *= 2
    raise AssertionError


def fetch_daily(client: httpx.Client, rain: RainConfig, lats: np.ndarray, lons: np.ndarray,
                start: date, end: date, today: date) -> dict[str, np.ndarray]:
    """Trả {'pr','ta','et0'}: mảng (ngày, lat, lon) tại các điểm lấy mẫu `lats`×`lons`."""
    days = (end - start).days + 1
    if days <= 0:
        raise ForcingError("Khoảng ngày rỗng.")
    cutoff = today - timedelta(days=rain.archive_lag_days)
    segments = []
    if start <= cutoff:
        segments.append((rain.archive_url, start, min(end, cutoff)))
    if end > cutoff:
        segments.append((rain.forecast_url, max(start, cutoff + timedelta(days=1)), end))
    points = [(la, lo) for la in lats for lo in lons]
    out = {k: np.full((days, len(points)), np.nan) for k in ("pr", "ta", "et0")}
    for url, seg_start, seg_end in segments:
        offset = (seg_start - start).days
        n = (seg_end - seg_start).days + 1
        for b in range(0, len(points), rain.batch_size):
            batch = points[b:b + rain.batch_size]
            items = _get(client, url, {
                "latitude": ",".join(f"{p[0]:.4f}" for p in batch),
                "longitude": ",".join(f"{p[1]:.4f}" for p in batch),
                "daily": DAILY, "timezone": "GMT",
                "start_date": seg_start.isoformat(), "end_date": seg_end.isoformat()})
            if len(items) != len(batch):
                raise ForcingError("Số điểm Open-Meteo trả về không khớp.")
            for j, item in enumerate(items):
                d = item.get("daily") or {}
                if len(d.get("time", [])) != n:
                    raise ForcingError("Số ngày Open-Meteo trả về không khớp.")
                for key, name in (("pr", "precipitation_sum"), ("ta", "temperature_2m_mean"),
                                  ("et0", "et0_fao_evapotranspiration")):
                    values = np.array([np.nan if v is None else v for v in d.get(name, [])], dtype=float)
                    if values.shape != (n,):
                        raise ForcingError(f"Thiếu cột {name}.")
                    out[key][offset:offset + n, b + j] = values
    for key, arr in out.items():
        if not np.isfinite(arr).all():
            raise ForcingError(f"Forcing '{key}' có giá trị thiếu; không điền số liệu giả.")
    shape = (days, len(lats), len(lons))
    return {k: v.reshape(shape) for k, v in out.items()}


def upsample(coarse: np.ndarray, c_lats: np.ndarray, c_lons: np.ndarray,
             lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """Nội suy tuyến tính từ lưới mẫu thưa về tâm ô của lưới LISFLOOD."""
    la_asc = c_lats[::-1] if c_lats[0] > c_lats[-1] else c_lats
    flip = c_lats[0] > c_lats[-1]
    target = np.stack(np.meshgrid(lats, lons, indexing="ij"), axis=-1)
    result = np.empty((coarse.shape[0], len(lats), len(lons)))
    for t in range(coarse.shape[0]):
        field = coarse[t][::-1] if flip else coarse[t]
        if len(la_asc) == 1 or len(c_lons) == 1:
            result[t] = field.mean()
            continue
        result[t] = RegularGridInterpolator((la_asc, c_lons), field, method="linear")(target)
    return result


def build_forcing(client: httpx.Client, rain: RainConfig, grid: Grid, start: date, end: date,
                  today: date) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    lats, lons = cell_centers(grid)
    k = max(1, round(rain.sample_step_deg / grid.step))
    c_lats, c_lons = _coarse(lats, k), _coarse(lons, k)
    raw = fetch_daily(client, rain, c_lats, c_lons, start, end, today)
    full = {key: upsample(val, c_lats, c_lons, lats, lons) for key, val in raw.items()}
    pr = np.clip(full["pr"], 0, None)
    et0 = np.clip(full["et0"], 0, None)
    return ({"pr": pr, "ta": full["ta"], "et0": et0,
             "e0": et0 * rain.e0_factor, "es0": et0 * rain.es0_factor}, lats, lons)


def write_netcdf(path, name: str, units: str, data: np.ndarray, lats: np.ndarray,
                 lons: np.ndarray, start: date) -> None:
    from netCDF4 import Dataset
    with Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("time", data.shape[0])
        ds.createDimension("lat", len(lats))
        ds.createDimension("lon", len(lons))
        t = ds.createVariable("time", "f8", ("time",))
        t.units, t.calendar = "days since 1970-01-01 00:00:00", "proleptic_gregorian"
        t[:] = (start - EPOCH).days + np.arange(data.shape[0])
        la = ds.createVariable("lat", "f8", ("lat",))
        la.units, la.standard_name = "degrees_north", "latitude"
        la[:] = lats
        lo = ds.createVariable("lon", "f8", ("lon",))
        lo.units, lo.standard_name = "degrees_east", "longitude"
        lo[:] = lons
        v = ds.createVariable(name, "f4", ("time", "lat", "lon"), zlib=True, fill_value=np.float32(-9999))
        v.units = units
        v[:] = data.astype("f4")


UNITS = {"pr": "mm/day", "ta": "degC", "e0": "mm/day", "es0": "mm/day", "et0": "mm/day"}


def write_forcing(directory, names: dict, forcing: dict[str, np.ndarray], lats, lons, start: date) -> None:
    from pathlib import Path
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for key, data in forcing.items():
        write_netcdf(directory / f"{names[key]}.nc", names[key], UNITS[key], data, lats, lons, start)
