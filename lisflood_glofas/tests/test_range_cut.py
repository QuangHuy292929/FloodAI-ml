import numpy as np
import pytest
from netCDF4 import Dataset

from lisflood_glofas.cut_static import cut_file
from lisflood_glofas.range_cut import RangeUnsupported, cut_remote

H, W = 120, 200


def make(path, layout):
    lat = 15.0 - 0.05 * np.arange(H) + 0.0
    lon = 100.0 + 0.05 * np.arange(W)
    rng = np.random.default_rng(1)
    with Dataset(path, "w") as d:
        d.title = "g"
        d.createDimension("lat", H); d.createDimension("lon", W); d.createDimension("time", 3)
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        d.createVariable("crs", "i4", ()).assignValue(1)
        kw = {"contiguous": True} if layout == "contiguous" else {"chunksizes": (1, H, W)}
        if layout == "zlib":
            kw = {"zlib": True, "chunksizes": (1, H, W)}
        a = d.createVariable("Band1", "f4", ("lat", "lon"), fill_value=-9999.0, **({"contiguous": True} if layout != "zlib" else {"zlib": True}))
        a.units = "m"; a[:] = rng.random((H, W)).astype("f4")
        b = d.createVariable("lai", "f4", ("time", "lat", "lon"), fill_value=-1.0, **kw)
        b[:] = rng.random((3, H, W)).astype("f4")


@pytest.mark.parametrize("layout", ["contiguous", "planechunk"])
def test_remote_cut_equals_local_cut(tmp_path, layout):
    make(tmp_path / "g.nc", layout)
    bbox = (11.0, 13.0, 101.0, 105.0)
    cut_file(tmp_path / "g.nc", tmp_path / "ref.nc", bbox)
    with open(tmp_path / "g.nc", "rb") as m, open(tmp_path / "g.nc", "rb") as r:
        shape = cut_remote(m, r, tmp_path / "rc.nc", bbox)
    with Dataset(tmp_path / "ref.nc") as a, Dataset(tmp_path / "rc.nc") as b:
        assert shape == (a.dimensions["lat"].size, a.dimensions["lon"].size)
        for name in ("Band1", "lai", "lat", "lon"):
            assert np.array_equal(a[name][:], b[name][:]), name
        assert b["Band1"].units == "m" and b.title == "g" and b["lai"].shape[0] == 3
        assert b["Band1"]._FillValue == -9999.0 and b["crs"][...] == 1


def test_compressed_falls_back(tmp_path):
    make(tmp_path / "z.nc", "zlib")
    with open(tmp_path / "z.nc", "rb") as m, open(tmp_path / "z.nc", "rb") as r, pytest.raises(RangeUnsupported):
        cut_remote(m, r, tmp_path / "o.nc", (11.0, 13.0, 101.0, 105.0))


def test_real_laif_layout_time_axis_and_array_fill(tmp_path):
    """Mô phỏng laif.nc: biến Band1 (time,lat,lon) chunk từng mặt phẳng, time là trục có biến, _FillValue dạng mảng."""
    lat = 15.0 - 0.05 * np.arange(H); lon = 100.0 + 0.05 * np.arange(W)
    rng = np.random.default_rng(2)
    with Dataset(tmp_path / "laif.nc", "w") as d:
        d.createDimension("time", 4); d.createDimension("lon", W); d.createDimension("lat", H)
        d.createVariable("time", "f8", ("time",))[:] = np.arange(4)
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("crs", "i4", ()).assignValue(1)
        v = d.createVariable("Band1", "f4", ("time", "lat", "lon"), chunksizes=(1, H, W), fill_value=-999999.0)
        v.setncattr("missing_value", np.float32(-999999.0))
        v[:] = rng.random((4, H, W)).astype("f4")
    bbox = (11.0, 13.0, 101.0, 105.0)
    cut_file(tmp_path / "laif.nc", tmp_path / "ref.nc", bbox)
    with open(tmp_path / "laif.nc", "rb") as m, open(tmp_path / "laif.nc", "rb") as r:
        cut_remote(m, r, tmp_path / "rc.nc", bbox)
    with Dataset(tmp_path / "ref.nc") as a, Dataset(tmp_path / "rc.nc") as b:
        assert np.array_equal(a["Band1"][:], b["Band1"][:]) and b["Band1"].dimensions == ("time", "lat", "lon")
        assert np.array_equal(a["time"][:], b["time"][:])
