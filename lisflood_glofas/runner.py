"""Điều phối: khởi động nguội (warmup), bắt kịp trạng thái, rồi chạy dự báo 8 ngày."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

from .config import Catchment, Config
from .forcing import build_forcing, write_forcing
from .results import read_discharge, write_result
from .settings import render

FORECAST_DAYS = 8


class RunError(RuntimeError):
    pass


def _state_dir(cfg: Config, c: Catchment) -> Path:
    return cfg.workdir / c.name / "state"


def read_state_date(cfg: Config, c: Catchment) -> date | None:
    path = _state_dir(cfg, c) / "state.json"
    if not path.exists():
        return None
    return date.fromisoformat(json.loads(path.read_text(encoding="utf-8"))["date"])


def _execute(cfg: Config, settings: Path, log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("wb") as handle:
        try:
            result = subprocess.run([*cfg.lisflood_command, str(settings)], stdout=handle,
                                    stderr=subprocess.STDOUT, timeout=cfg.run_timeout_s, check=False)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise RunError(f"Không chạy được LISFLOOD: {error}") from error
    if result.returncode != 0:
        raise RunError(f"LISFLOOD thoát mã {result.returncode}; xem {log}")


def _run(cfg: Config, c: Catchment, client: httpx.Client, label: str, start: date, end: date,
         today: date, init_dir: Path | None, cold: bool, init_date: date | None = None) -> Path:
    run_dir = cfg.workdir / c.name / "runs" / label
    meteo, out = run_dir / "meteo", run_dir / "out"
    if os.environ.get("LF_REUSE_FORCING") and (meteo / f"{cfg.rain.names['pr']}.nc").exists():
        if out.exists():  # chỉ dùng khi phát triển: giữ forcing đã tải, làm sạch đầu ra
            shutil.rmtree(out)
        out.mkdir(parents=True)
    else:
        if run_dir.exists():
            shutil.rmtree(run_dir)
        out.mkdir(parents=True)
        rain = replace(cfg.rain, sample_step_deg=c.sample_step_deg) if c.sample_step_deg else cfg.rain
        forcing, lats, lons = build_forcing(client, rain, c.grid, start, end, today)
        write_forcing(meteo, cfg.rain.names, forcing, lats, lons, start)
    settings = render(c, run_dir / "settings.xml", start, end, meteo, out, init_dir, cold, init_date)
    _execute(cfg, settings, run_dir / "lisflood.log")
    return out


def _save_state(cfg: Config, c: Catchment, out: Path, day: date) -> None:
    files = sorted(out.glob(c.state_out_glob)) + [f for f in (out / "lzavin.map.nc", out / "avgdis.map.nc") if f.exists()]
    if not files:
        raise RunError(f"LISFLOOD không ghi trạng thái cuối ({c.state_out_glob}) trong {out}.")
    target = _state_dir(cfg, c)
    staging = target.with_name("state.tmp")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    pattern, replacement = c.state_rename
    for file in files:
        name = re.sub(pattern, replacement, file.name)
        if name in ("lzavin.map.nc", "avgdis.map.nc"):  # chế độ Run đọc lzavin.nc / avgdis.nc
            name = name.replace(".map.nc", ".nc")
        shutil.copy2(file, staging / name)
    missing = [v for v in c.state_variables if not any(f.name.startswith(v) for f in files)]
    if missing:
        raise RunError("Thiếu biến trạng thái: " + ", ".join(missing))
    (staging / "state.json").write_text(json.dumps({"date": day.isoformat()}), encoding="utf-8")
    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)


def warmup(cfg: Config, c: Catchment, client: httpx.Client, start: date, today: date) -> None:
    """Chạy nguội từ `start` đến hôm qua rồi lưu trạng thái. Cần vài tháng đến vài năm để ổn định."""
    last = today - timedelta(days=1)
    if start >= last:
        raise RunError("Ngày bắt đầu warmup phải sớm hơn hôm qua.")
    out = _run(cfg, c, client, "warmup", start, last, today, None, True)
    _save_state(cfg, c, out, last)


def forecast(cfg: Config, c: Catchment, client: httpx.Client, today: date,
             now: datetime | None = None) -> dict[str, Path]:
    now = now or datetime.now(timezone.utc)
    last = today - timedelta(days=1)
    state_day = read_state_date(cfg, c)
    if state_day is None:
        raise RunError(f"Chưa có trạng thái cho {c.name}; chạy lệnh warmup trước.")
    if state_day > last:
        raise RunError("Trạng thái mới hơn ngày dự báo.")
    if state_day < last:  # bắt kịp bằng mưa quan trắc/phân tích gần đây
        out = _run(cfg, c, client, "catchup", state_day + timedelta(days=1), last, today,
                   _state_dir(cfg, c), False, state_day)
        _save_state(cfg, c, out, last)
    end = today + timedelta(days=FORECAST_DAYS - 1)
    out = _run(cfg, c, client, "forecast", today, end, today, _state_dir(cfg, c), False, last)
    series = read_discharge(out / c.discharge_file, c.discharge_var,
                            [(s.code, s.latitude, s.longitude) for s in c.stations], FORECAST_DAYS)
    paths = {}
    for s in c.stations:
        paths[s.code] = write_result(cfg.results_dir, s, today, series[s.code], now)
    return paths
