"""Sinh file settings LISFLOOD từ file settings GloFAS gốc bằng cách ghi đè textvar/setoption."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import date, datetime
from pathlib import Path

from .config import Catchment


class SettingsError(RuntimeError):
    pass


# Khởi động ấm: biến *InitValue của settings -> tên tệp trạng thái cuối (<tên>.end.nc) do lần chạy trước ghi ra.
STATE_INIT = {
    "OFDirectInitValue": "ofdir", "OFOtherInitValue": "ofoth", "OFForestInitValue": "offor",
    "SnowCoverAInitValue": "scova", "SnowCoverBInitValue": "scovb", "SnowCoverCInitValue": "scovc",
    "FrostIndexInitValue": "frost", "CumIntInitValue": "cum", "WaterDepthInitValue": "wdept",
    "UZInitValue": "uz", "DSLRInitValue": "dslr", "LZInitValue": "lz",
    "TotalCrossSectionAreaInitValue": "chcro", "ThetaInit1Value": "tha", "ThetaInit2Value": "thb",
    "ThetaInit3Value": "thc", "CrossSection2AreaInitValue": "ch2cr", "PrevSideflowInitValue": "chside",
    "PrevDischarge": "chanq", "CumIntForestInitValue": "cumf", "UZForestInitValue": "uzf",
    "DSLRForestInitValue": "dslf", "ThetaForestInit1Value": "thfa", "ThetaForestInit2Value": "thfb",
    "ThetaForestInit3Value": "thfc", "CumIntIrrigationInitValue": "cumi", "UZIrrigationInitValue": "uzi",
    "DSLRIrrigationInitValue": "dsli", "ThetaIrrigationInit1Value": "thia", "ThetaIrrigationInit2Value": "thib",
    "ThetaIrrigationInit3Value": "thic", "CumIntSealedInitValue": "cseal"}


def fmt(day: date, catchment: Catchment) -> str:
    hh, mm = catchment.step_time_of_day.split(":")
    return datetime(day.year, day.month, day.day, int(hh), int(mm)).strftime(catchment.time_format)


def render(catchment: Catchment, target: Path, start: date, end: date, meteo: Path, out: Path,
           init_dir: Path | None, cold_start: bool, init_date: date | None = None) -> Path:
    tree = ET.parse(catchment.base_settings)
    root = tree.getroot()
    textvars: dict[str, list] = {}
    for e in root.iter("textvar"):  # cùng tên có thể ở cả lfuser và lfbinding: ghi đè mọi bản
        textvars.setdefault(e.get("name"), []).append(e)
    options = {e.get("name"): e for e in root.iter("setoption")}
    values = {"StepStart": fmt(start, catchment), "StepEnd": fmt(end, catchment),
              "PathMeteo": meteo.as_posix(), "PathOut": out.as_posix()}
    # Khởi động nguội: PathInit là nơi LISFLOOD ghi avgdis/lzavin, nên đặt cùng thư mục đầu ra.
    if "PathInit" in textvars:
        values["PathInit"] = (init_dir if init_dir is not None else out).as_posix()
    values.update({k: str(v) for k, v in catchment.textvar_overrides.items()})
    optional: dict[str, str] = {}
    if not cold_start and init_dir is not None and init_date is not None:
        optional = {k: f"{init_dir.as_posix()}/{stem}.end.nc" for k, stem in STATE_INIT.items()}
        optional["timestepInit"] = fmt(init_date, catchment)
        # Chế độ Run đọc lzavin/avgdis qua đuôi .nc (đuôi .map của mẫu bị hiểu là PCRaster)
        optional["LZAvInflowMap"] = f"{init_dir.as_posix()}/lzavin.nc"
        optional["AvgDis"] = f"{init_dir.as_posix()}/avgdis.nc"
    binding = root.find("lfbinding")
    for key, value in catchment.textvar_add.items():
        if key not in textvars:
            if binding is None:
                raise SettingsError("File settings gốc thiếu phần lfbinding.")
            element = ET.SubElement(binding, "textvar", name=key, value=str(value))
            textvars[key] = [element]
        else:
            for element in textvars[key]:
                element.set("value", str(value))
    missing = [k for k in values if k not in textvars]
    if missing:
        raise SettingsError("File settings gốc thiếu textvar: " + ", ".join(missing))
    for key, value in values.items():
        for element in textvars[key]:
            element.set("value", value)
    for key, value in optional.items():  # chỉ ghi nếu settings có biến này
        for element in textvars.get(key, []):
            element.set("value", value)
    wanted = {"InitLisflood": 1 if cold_start else 0, "repDischargeMaps": 1}
    wanted.update(catchment.setoptions)
    lfoptions = root.find("lfoptions")
    for key in [k for k in wanted if k not in options]:  # tùy chọn mới của LISFLOOD mà mẫu cũ không có
        if key in ("InitLisflood", "repDischargeMaps") or lfoptions is None:
            raise SettingsError(f"File settings gốc thiếu setoption: {key}")
        options[key] = ET.SubElement(lfoptions, "setoption", name=key, choice="0")
    for key, value in wanted.items():
        options[key].set("choice", str(int(value)))
    target.parent.mkdir(parents=True, exist_ok=True)
    tree.write(target, encoding="utf-8", xml_declaration=True)
    return target
