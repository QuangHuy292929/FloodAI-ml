import numpy as np
from netCDF4 import Dataset

from lisflood_glofas.cut_static import cut_file


def make(path):
    lat = 89.975 - 0.05 * np.arange(3600)[:0 + 400]  # 400 hàng, 89.975 -> 70.025
    lon = -179.975 + 0.05 * np.arange(800)
    with Dataset(path, "w") as d:
        d.title = "global"
        d.createDimension("lat", len(lat)); d.createDimension("lon", len(lon)); d.createDimension("time", 3)
        d.createVariable("lat", "f8", ("lat",))[:] = lat
        d.createVariable("lon", "f8", ("lon",))[:] = lon
        d.createVariable("crs", "i4", ()).assignValue(1)
        v = d.createVariable("Band1", "f4", ("lat", "lon"), fill_value=-9999.0)
        v.units = "m2"; v[:] = np.arange(400 * 800, dtype="f4").reshape(400, 800)
        w = d.createVariable("lai", "f4", ("time", "lat", "lon"), fill_value=-1.0)
        w[:] = np.arange(3 * 400 * 800, dtype="f4").reshape(3, 400, 800)
    return lat, lon


def test_cut_matches_slice_and_keeps_metadata(tmp_path):
    lat, lon = make(tmp_path / "g.nc")
    n_lat, n_lon = cut_file(tmp_path / "g.nc", tmp_path / "c.nc", (80.0, 85.0, -150.0, -140.0))
    li = np.where((lat >= 80) & (lat <= 85))[0]; lo = np.where((lon >= -150) & (lon <= -140))[0]
    assert (n_lat, n_lon) == (len(li), len(lo))
    with Dataset(tmp_path / "g.nc") as s, Dataset(tmp_path / "c.nc") as c:
        assert c.title == "global" and c["Band1"].units == "m2"
        assert c["Band1"]._FillValue == -9999.0 and c["crs"][...] == 1
        assert np.array_equal(c["Band1"][:], s["Band1"][li.min():li.max() + 1, lo.min():lo.max() + 1])
        assert np.array_equal(c["lai"][2], s["lai"][2, li.min():li.max() + 1, lo.min():lo.max() + 1])
        assert np.allclose(c["lat"][:], lat[li]) and c["lai"].shape[0] == 3
