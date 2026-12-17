"""Cắt vùng từ file NetCDF4 không nén mà không tải cả file: đọc đúng dải hàng bằng seek/read (HTTP Range).

Chỉ áp dụng khi biến lưu liền mạch hoặc theo từng mặt phẳng, không nén/lọc. Ngược lại ném RangeUnsupported
để nơi gọi quay về phương án tải đủ rồi cắt.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from netCDF4 import Dataset

INTERNAL = {"DIMENSION_LIST", "REFERENCE_LIST", "CLASS", "NAME", "_Netcdf4Dimid", "_Netcdf4Coordinates",
            "_NCProperties"}
# Khung nhanh cho Vu Gia–Thu Bồn và Sông Ba (miền Trung): lat_min, lat_max, lon_min, lon_max
CENTRAL_BBOX = (12.5, 16.5, 107.0, 109.5)


class RangeUnsupported(RuntimeError):
    pass


def _attrs(obj) -> dict:
    out = {}
    for key, value in obj.attrs.items():
        if key in INTERNAL:
            continue
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace")
        elif isinstance(value, np.ndarray) and value.dtype.kind in "SO":
            value = " ".join(x.decode() if isinstance(x, bytes) else str(x) for x in value.ravel())
        out[key] = value
    return out


def _is_scale(dset) -> bool:
    return "DIMENSION_SCALE" in str(dset.attrs.get("CLASS", ""))


def _lead_names(lead: tuple, scales: dict) -> list[str]:
    """Đặt tên các chiều đứng trước (lat, lon) theo trục DIMENSION_SCALE cùng kích thước."""
    used: list[str] = []
    for n in lead:
        cand = [k for k, size in scales.items() if size == n and k not in ("lat", "lon") and k not in used]
        used.append(cand[0] if cand else f"dim{len(used)}")
    return used


def _plane_offsets(dset, n_planes: int, plane_bytes: int) -> list[int]:
    if dset.compression or dset.shuffle or dset.fletcher32 or dset.scaleoffset is not None:
        raise RangeUnsupported(f"{dset.name} có nén/lọc.")
    if dset.chunks is None:
        base = dset.id.get_offset()
        if base is None:
            raise RangeUnsupported(f"{dset.name} không có offset liền mạch.")
        return [base + p * plane_bytes for p in range(n_planes)]
    if any(c != 1 for c in dset.chunks[:-2]) or tuple(dset.chunks[-2:]) != tuple(dset.shape[-2:]):
        raise RangeUnsupported(f"{dset.name} chunk không theo mặt phẳng đầy đủ.")
    lead = dset.shape[:-2]
    out = []
    for p in range(n_planes):
        coord = tuple(np.unravel_index(p, lead)) + (0, 0) if lead else (0, 0)
        info = dset.id.get_chunk_info_by_coord(tuple(int(c) for c in coord))
        if info.filter_mask != 0 or info.size != plane_bytes:
            raise RangeUnsupported(f"{dset.name} chunk bị lọc.")
        out.append(int(info.byte_offset))
    return out


def cut_remote(meta_file, raw_file, dst: Path, bbox=CENTRAL_BBOX) -> tuple[int, int]:
    """`meta_file`: đối tượng file đọc cho h5py; `raw_file`: đối tượng file riêng để đọc dải byte (seek/read)."""
    lat_min, lat_max, lon_min, lon_max = bbox
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    h = h5py.File(meta_file, "r")
    if "lat" not in h or "lon" not in h:
        raise RangeUnsupported("Không có trục lat/lon.")
    lats, lons = h["lat"][:], h["lon"][:]
    li = np.where((lats >= lat_min) & (lats <= lat_max))[0]
    lo = np.where((lons >= lon_min) & (lons <= lon_max))[0]
    if li.size == 0 or lo.size == 0:
        raise RangeUnsupported("Khung cắt nằm ngoài lưới.")
    r0, r1, c0, c1 = int(li.min()), int(li.max()) + 1, int(lo.min()), int(lo.max()) + 1
    H, W = len(lats), len(lons)
    scales = {k: v.shape[0] for k, v in h.items()
              if isinstance(v, h5py.Dataset) and v.ndim == 1 and _is_scale(v)}
    sizes = {"lat": r1 - r0, "lon": c1 - c0}
    with Dataset(tmp, "w", format="NETCDF4") as d:
        d.setncatts(_attrs(h))
        dims_made: set[str] = set()

        def ensure(name: str, n: int):
            if name not in dims_made:
                d.createDimension(name, n)
                dims_made.add(name)

        for name, dset in h.items():
            if not isinstance(dset, h5py.Dataset):
                continue
            if "This is a netCDF dimension but not a netCDF variable" in str(dset.attrs.get("NAME", b"")):
                continue  # trục chỉ là chiều, không phải biến
            attrs = _attrs(dset)
            fill = attrs.pop("_FillValue", None)
            if fill is not None:
                fill = np.asarray(fill).ravel()[0]
            if dset.ndim == 0:
                v = d.createVariable(name, dset.dtype.newbyteorder('='), (), fill_value=fill)
                v.setncatts(attrs)
                v.assignValue(dset[()])
                continue
            if name in ("lat", "lon"):
                axis, sl = (lats, slice(r0, r1)) if name == "lat" else (lons, slice(c0, c1))
                ensure(name, sizes[name])
                v = d.createVariable(name, dset.dtype.newbyteorder('='), (name,))
                v.setncatts(attrs)
                v[:] = dset[sl]
                continue
            if dset.shape[-2:] == (H, W) and dset.ndim >= 2:
                lead = dset.shape[:-2]
                lead_dims = _lead_names(lead, scales)
                for dn, n in zip(lead_dims, lead):
                    ensure(dn, n)
                ensure("lat", sizes["lat"]); ensure("lon", sizes["lon"])
                v = d.createVariable(name, dset.dtype.newbyteorder('='), tuple(lead_dims) + ("lat", "lon"), zlib=True,
                                     fill_value=fill)
                v.setncatts(attrs)
                plane_bytes = H * W * dset.dtype.itemsize
                n_planes = int(np.prod(lead)) if lead else 1
                offsets = _plane_offsets(dset, n_planes, plane_bytes)
                row_bytes = W * dset.dtype.itemsize
                for p, base in enumerate(offsets):
                    raw_file.seek(base + r0 * row_bytes)
                    buf = raw_file.read((r1 - r0) * row_bytes)
                    if len(buf) != (r1 - r0) * row_bytes:
                        raise RangeUnsupported("Đọc dải byte thiếu dữ liệu.")
                    band = np.frombuffer(buf, dtype=dset.dtype).reshape(r1 - r0, W)[:, c0:c1]
                    if lead:
                        v[tuple(int(i) for i in np.unravel_index(p, lead))] = band
                    else:
                        v[:] = band
            elif dset.ndim == 1 and name in scales:  # trục khác (ví dụ time): chép nguyên
                ensure(name, dset.shape[0])
                v = d.createVariable(name, dset.dtype.newbyteorder('='), (name,))
                v.setncatts(attrs)
                v[:] = dset[:]
            else:
                raise RangeUnsupported(f"Biến {name} có dạng không hỗ trợ: {dset.shape}.")
    tmp.replace(dst)
    return r1 - r0, c1 - c0
