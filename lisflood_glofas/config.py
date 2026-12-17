from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Grid:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    step: float = 0.05


@dataclass(frozen=True)
class Station:
    code: str
    latitude: float  # tâm ô lưới GloFAS đã đăng ký trong forecast-locations.json
    longitude: float


@dataclass(frozen=True)
class Catchment:
    name: str
    base_settings: Path
    grid: Grid
    stations: tuple[Station, ...]
    state_variables: tuple[str, ...] = ()
    state_out_glob: str = "*.end.nc"
    state_rename: tuple[str, str] = ("^$", "")
    discharge_file: str = "dis.nc"
    discharge_var: str = "dis"
    textvar_overrides: dict = field(default_factory=dict)
    textvar_add: dict = field(default_factory=dict)  # biến mới cần thêm vào settings (phiên bản LISFLOOD mới hơn mẫu)
    setoptions: dict = field(default_factory=dict)
    time_format: str = "%d/%m/%Y %H:%M"
    step_time_of_day: str = "00:00"
    sample_step_deg: float | None = None  # mật độ điểm mưa riêng (lưu vực lớn dùng thưa hơn)


@dataclass(frozen=True)
class RainConfig:
    forecast_url: str = "https://api.open-meteo.com/v1/forecast"
    archive_url: str = "https://archive-api.open-meteo.com/v1/archive"
    sample_step_deg: float = 0.1
    batch_size: int = 50
    archive_lag_days: int = 6
    e0_factor: float = 1.25  # xấp xỉ: nước mở / ET0 (chỉnh theo hiệu chỉnh của bạn)
    es0_factor: float = 1.0  # xấp xỉ: bốc hơi đất trống / ET0
    names: dict = field(default_factory=lambda: {
        "pr": "pr", "ta": "ta", "e0": "e0", "es0": "es0", "et0": "et0"})


@dataclass(frozen=True)
class Config:
    workdir: Path
    results_dir: Path
    lisflood_command: tuple[str, ...]
    run_timeout_s: int
    rain: RainConfig
    catchments: tuple[Catchment, ...]

    def catchment_of(self, latitude: float, longitude: float, tol: float = 0.002):
        for c in self.catchments:
            for s in c.stations:
                if abs(s.latitude - latitude) < tol and abs(s.longitude - longitude) < tol:
                    return c, s
        return None


def load_config(path: str | Path) -> Config:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent

    def rel(p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (base / q).resolve()

    catchments = []
    for item in raw.get("catchments", []):
        try:
            grid = Grid(**item["grid"])
            if grid.lat_min >= grid.lat_max or grid.lon_min >= grid.lon_max or grid.step <= 0:
                raise ConfigError(f"Lưới không hợp lệ: {item['name']}")
            stations = tuple(Station(**s) for s in item["stations"])
            if not stations:
                raise ConfigError(f"Lưu vực {item['name']} chưa có trạm.")
            for s in stations:
                if not (grid.lat_min <= s.latitude <= grid.lat_max and grid.lon_min <= s.longitude <= grid.lon_max):
                    raise ConfigError(f"Trạm {s.code} nằm ngoài lưới {item['name']}.")
            extra = {k: item[k] for k in (
                "state_variables", "state_out_glob", "discharge_file", "discharge_var",
                "textvar_overrides", "textvar_add", "setoptions", "time_format", "step_time_of_day", "sample_step_deg") if k in item}
            if "state_variables" in extra:
                extra["state_variables"] = tuple(extra["state_variables"])
            if "state_rename" in item:
                extra["state_rename"] = tuple(item["state_rename"])
            catchments.append(Catchment(item["name"], rel(item["base_settings"]), grid, stations, **extra))
        except (KeyError, TypeError) as error:
            raise ConfigError(f"Cấu hình lưu vực lỗi: {error}") from error
    if not catchments:
        raise ConfigError("Cần ít nhất một lưu vực.")
    codes = [s.code for c in catchments for s in c.stations]
    if len(codes) != len(set(codes)):
        raise ConfigError("Mã trạm trùng.")
    rain = RainConfig(**raw.get("rain", {}))
    return Config(rel(raw.get("workdir", "work")), rel(raw.get("results_dir", "results")),
                  tuple(raw.get("lisflood_command", ["lisflood"])), int(raw.get("run_timeout_s", 3600)),
                  rain, tuple(catchments))
