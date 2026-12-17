"""Cắt file NetCDF toàn cầu (lưới 0.05°) theo khung tọa độ, giữ nguyên giá trị thô và thuộc tính."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

# Khung mặc định: Việt Nam và vùng thượng nguồn sông Hồng (Trung Quốc, Lào).
DEFAULT_BBOX = (8.0, 27.0, 100.0, 110.5)  # lat_min, lat_max, lon_min, lon_max


class CutError(RuntimeError):
    pass


def _axis_name(ds: Dataset, options: tuple[str, ...]) -> str:
    for name in options:
        if name in ds.variables and len(ds.variables[name].dimensions) == 1:
            return name
    raise CutError(f"Không thấy trục tọa độ {options}.")


def cut_file(src: Path, dst: Path, bbox: tuple[float, float, float, float] = DEFAULT_BBOX) -> tuple[int, int]:
    lat_min, lat_max, lon_min, lon_max = bbox
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    with Dataset(src) as s:
        s.set_auto_maskandscale(False)
        lat_name, lon_name = _axis_name(s, ("lat", "latitude", "y")), _axis_name(s, ("lon", "longitude", "x"))
        lats, lons = np.asarray(s[lat_name][:]), np.asarray(s[lon_name][:])
        li = np.where((lats >= lat_min) & (lats <= lat_max))[0]
        lo = np.where((lons >= lon_min) & (lons <= lon_max))[0]
        if li.size == 0 or lo.size == 0:
            raise CutError(f"Khung cắt nằm ngoài lưới của {src}.")
        sl = {s[lat_name].dimensions[0]: slice(int(li.min()), int(li.max()) + 1),
              s[lon_name].dimensions[0]: slice(int(lo.min()), int(lo.max()) + 1)}
        with Dataset(tmp, "w", format="NETCDF4") as d:
            d.setncatts({k: s.getncattr(k) for k in s.ncattrs()})
            for name, dim in s.dimensions.items():
                if name in sl:
                    size = sl[name].stop - sl[name].start
                else:
                    size = None if dim.isunlimited() else len(dim)
                d.createDimension(name, size)
            d.set_auto_maskandscale(False)
            for name, v in s.variables.items():
                attrs = {k: v.getncattr(k) for k in v.ncattrs()}
                fill = attrs.pop("_FillValue", None)
                nv = d.createVariable(name, v.dtype, v.dimensions, zlib=bool(v.dimensions), fill_value=fill)
                nv.setncatts(attrs)
                if not v.dimensions:
                    nv.assignValue(v[...])
                    continue
                index = tuple(sl.get(dim, slice(None)) for dim in v.dimensions)
                if v.ndim >= 3 and index[0] == slice(None):  # theo từng bước thời gian để tiết kiệm RAM
                    for t in range(v.shape[0]):
                        nv[t] = v[(t,) + index[1:]]
                else:
                    nv[...] = v[index]
    tmp.replace(dst)
    return int(li.size), int(lo.size)
