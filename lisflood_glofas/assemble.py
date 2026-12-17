"""Lắp thư mục mô hình LISFLOOD (bố cục của lisflood-usecases) từ bản đồ GloFAS đã cắt."""
from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from .cut_static import cut_file
from .mask import cell_of, catchment_mask, read_field, write_mask

CATCH = "Catchments_morphology_and_river_network"
G = "_Global_03min"


def _plan() -> list[tuple[str, str]]:
    """(đích tương đối trong thư mục mô hình, nguồn tương đối trong thư mục static)."""
    p: list[tuple[str, str]] = [
        ("maps/ldd.nc", f"{CATCH}/ldd_repaired.nc"), ("maps/upArea.nc", f"{CATCH}/upArea_repaired.nc"),
        ("maps/outlets_World.nc", f"{CATCH}/outlets_Global_03min_JRC5440final.nc"),
        ("maps/chanleng.nc", f"{CATCH}/chanlength{G}.nc"),
        ("maps/lakemask.nc", f"Lakes_Reservoirs_ID_tables/lakemask{G}.nc"),
        ("maps/lakes_463.nc", f"Lakes_Reservoirs_ID_tables/20220802_lakes{G}.nc"),
        ("maps/res_687.nc", f"Lakes_Reservoirs_ID_tables/20220802_reservoirs{G}.nc"),
        ("maps/lusemask.nc", f"Land_use/lusemask{G}.nc"),
    ]
    for name in ("gradient", "elvstd", "chan", "changrad", "chanman", "chanbw", "chans", "chanflpn", "chanbnkf"):
        p.append((f"maps/{name}.nc", f"{CATCH}/{name}{G}.nc"))
    for name in ("pixleng", "pixarea", "latitude"):
        p.append((f"maps/{name}.nc", f"Main/{name}{G}.nc"))
    for layer in ("1", "2", "3"):
        p.append((f"maps/thetar{layer}.nc", f"Soil_properties/thetar{layer}{G}.nc"))
    for var in ("thetas", "lambda", "genua", "ksat"):
        for name in (f"{var}1_o", f"{var}2_o", f"{var}1_f", f"{var}2_f"):
            p.append((f"maps/{name}.nc", f"Soil_properties/{name}{G}.nc"))
        p.append((f"maps/{var}3.nc", f"Soil_properties/{var}3{G}.nc"))
    for var in ("soildepth",):
        for layer in ("1", "2", "3"):
            for lc in ("o", "f"):
                p.append((f"soilhyd/{var}{layer}_{lc}.nc", f"Soil_properties/{var}{layer}_{lc}{G}.nc"))
    for var in ("cropcoef", "cropgrpn"):
        for lc in ("o", "i", "f"):
            p.append((f"maps/{var}_{lc}.nc", f"Vegetation_properties/{var}_{lc}{G}.nc"))
    for lc in ("o", "f"):
        p.append((f"maps/mannings_{lc}.nc", f"Vegetation_properties/mannings_{lc}{G}.nc"))
    for name in ("fracsealed", "fracforest", "fracwater", "fracother", "fracirrigated", "fracrice"):
        p.append((f"landuse/{name}.nc", f"Land_use/{name}{G}.nc"))
    for name in ("laio", "laif", "laii"):
        p.append((f"lai/{name}.nc", f"Vegetation_properties/{name}.nc"))
    # Tham số hiệu chỉnh GloFAS v4.0 (dạng bản đồ)
    for target, src in {"uztc": "UZTC", "lztc": "LZTC", "gwpercvalue": "GwPercValue", "gwloss": "GwLoss",
                        "b_xinanjiang": "b_Xinanjiang", "powerprefflow": "PowerPrefFlow",
                        "calchanman": "CalChanMan1", "calchanman2": "CalChanMan2", "snowmeltcoef": "SnowMeltCoef",
                        "qsplitmult": "QSplitMult", "lzthreshold": "LZthreshold",
                        "adjust_normal_flood": "adjustNormalFlood", "reservoirrnormqmult": "ReservoirRnormqMult",
                        "lakemultiplier": "LakeMultiplier"}.items():
        p.append((f"maps/{target}.nc", f"GloFASv4.0_calibrated_parameters/{src}_GloFASv40.nc"))
    return p


# Biến textvar của settings mẫu trỏ tới các bản đồ hiệu chỉnh (thay cho giá trị số trong mẫu)
CALIBRATION_TEXTVARS = {
    "UpperZoneTimeConstant": "uztc", "LowerZoneTimeConstant": "lztc", "GwPercValue": "gwpercvalue",
    "GwLoss": "gwloss", "b_Xinanjiang": "b_xinanjiang", "PowerPrefFlow": "powerprefflow",
    "CalChanMan": "calchanman", "CalChanMan2": "calchanman2", "SnowMeltCoef": "snowmeltcoef",
    "QSplitMult": "qsplitmult", "LZThreshold": "lzthreshold", "adjust_Normal_Flood": "adjust_normal_flood",
    "ReservoirRnormqMult": "reservoirrnormqmult", "LakeMultiplier": "lakemultiplier"}


def assemble(static_dir: Path, model_dir: Path, stations: list[tuple[float, float]],
             bbox: tuple[float, float, float, float] | None = None) -> dict:
    """`bbox` (lat_min, lat_max, lon_min, lon_max): cắt mọi bản đồ về khung này; phải trùng lưới forcing."""
    static_dir, model_dir = Path(static_dir), Path(model_dir)
    missing, copied = [], 0
    for dst, src in _plan():
        source = static_dir / src
        if not source.exists():
            missing.append(src)
            continue
        target = model_dir / dst
        target.parent.mkdir(parents=True, exist_ok=True)
        if bbox is not None and source.suffix == ".nc":
            cut_file(source, target, bbox)
        else:
            shutil.copy2(source, target)
        copied += 1
    tables = model_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for f in (static_dir / "Lakes_Reservoirs_ID_tables").glob("*"):
        if f.suffix in (".txt", ".csv"):
            shutil.copy2(f, tables / f.name)
    ldd, lat, lon = read_field(static_dir / CATCH / "ldd_repaired.nc")
    outlets = [cell_of(lat, lon, la, lo) for la, lo in stations]
    mask = catchment_mask(ldd, lat, outlets)
    if bbox is None:
        write_mask(mask, lat, lon, model_dir / "maps" / "mask.nc")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            write_mask(mask, lat, lon, Path(tmp) / "mask.nc")
            cut_file(Path(tmp) / "mask.nc", model_dir / "maps" / "mask.nc", bbox)
    return {"copied": copied, "missing": missing, "mask_cells": int(mask.sum()),
            "mask_area_km2": float(read_field(static_dir / "Main" / f"pixarea{G}.nc")[0][mask].sum() / 1e6)}


def plan_catchment(static_dir: Path, stations: list[tuple[float, float]], pad: float = 0.1,
                   step: float = 0.05) -> tuple[float, float, float, float]:
    """Khung lưới (lat_min, lat_max, lon_min, lon_max) vừa phủ mặt nạ lưu vực, cạnh nằm trên lưới 0,05°."""
    import numpy as np
    ldd, lat, lon = read_field(Path(static_dir) / CATCH / "ldd_repaired.nc")
    mask = catchment_mask(ldd, lat, [cell_of(lat, lon, la, lo) for la, lo in stations])
    rows, cols = np.where(mask)

    def snap(value: float, up: bool) -> float:
        n = value / step
        return round((np.ceil(n - 1e-9) if up else np.floor(n + 1e-9)) * step, 6)

    return (snap(lat[rows].min() - step / 2 - pad, False), snap(lat[rows].max() + step / 2 + pad, True),
            snap(lon[cols].min() - step / 2 - pad, False), snap(lon[cols].max() + step / 2 + pad, True))


def catchment_entry(name: str, stations: dict[str, tuple[float, float]], grid: tuple[float, float, float, float],
                    model_dir: str, template: str = "settings_templates/settings_lat_lon-Run.xml",
                    sample_step_deg: float | None = None) -> dict:
    """Mục cấu hình cho một lưu vực (đường dẫn trong container). Nước dùng, hồ, hồ chứa, tưới lúa: tắt."""
    overrides = {"PathRoot": model_dir, "MaskMap": "$(PathMaps)/mask.nc",
                 "Gauges": " ".join(f"{lo} {la}" for la, lo in stations.values()),
                 "PrefixPrecipitation": "pr", "PrefixTavg": "ta", "PrefixE0": "e0", "PrefixES0": "es0",
                 "PrefixET0": "et0", "MapCropCoef": "$(PathRoot)/maps/cropcoef_o"}
    overrides.update({k: f"$(PathRoot)/maps/{v}" for k, v in CALIBRATION_TEXTVARS.items()})
    add = {"NumDaysSpinUp": 0, "PrevDischargeAvg": -9999, "ChanBottomWMult": 1, "ChanDepthTMult": 1, "ChanSMult": 1,
           "BankFullPerc": 0.5, "ChanqavgdtTS": "$(PathOut)/chanqavgdt.tss", "ChanQEnd": "$(PathOut)/chanq.end",
           **{n: 0 for n in ("cumSeepTopToSubBOtherInit", "cumSeepTopToSubBForestInit",
                              "cumSeepTopToSubBIrrigationInit", "TimeSinceStartPrerunChunkInit",
                              "LZInflowCUMInit", "CumQInit")}}
    entry = {"name": name, "base_settings": template,
             "grid": dict(zip(("lat_min", "lat_max", "lon_min", "lon_max"), grid)),
             "stations": [{"code": c, "latitude": la, "longitude": lo} for c, (la, lo) in stations.items()],
             "state_variables": ["lz", "uz"], "discharge_file": "dis.nc", "discharge_var": "dis",
             "step_time_of_day": "00:00", "textvar_overrides": overrides, "textvar_add": add,
             "setoptions": {"wateruse": 0, "inflow": 0, "simulateLakes": 0, "simulateReservoirs": 0,
                            "wateruseRegion": 0, "riceIrrigation": 0, "drainedIrrigation": 0,
                            "repEndMaps": 1, "ColdStart": 0}}
    if sample_step_deg:
        entry["sample_step_deg"] = sample_step_deg
    return entry
