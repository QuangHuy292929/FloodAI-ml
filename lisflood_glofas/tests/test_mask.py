import json

import numpy as np
from netCDF4 import Dataset

from lisflood_glofas.mask import catchment_mask, check_grid, write_mask


def test_mask_strict():
    ldd = np.full((3, 3), 6.0); ldd[:, 2] = 2.0; ldd[2, 2] = 5.0
    lat = np.array([2.0, 1.0, 0.0])
    m = catchment_mask(ldd, lat, [(2, 2)])
    assert m.all()  # cửa ra ở pit: mọi ô đều đổ vào
    m = catchment_mask(ldd, lat, [(1, 2)])
    assert m[0].all() and m[1].all() and not m[2].any()


def test_check_grid_flags_wrong_cell(tmp_path):
    lat = np.array([15.775, 15.725]); lon = np.array([108.025, 108.075])
    d = tmp_path / "Catchments_morphology_and_river_network"; d.mkdir()
    with Dataset(d / "upArea_repaired.nc", "w") as ds:
        ds.createDimension("lat", 2); ds.createDimension("lon", 2)
        ds.createVariable("lat", "f8", ("lat",))[:] = lat; ds.createVariable("lon", "f8", ("lon",))[:] = lon
        ds.createVariable("Band1", "f4", ("lat", "lon"))[:] = np.array([[1e9, 5e8], [3.3e9, 2e8]])
    reg = tmp_path / "r.json"
    reg.write_text(json.dumps({"locations": [
        {"code": "a", "grid": {"latitude": 15.725, "longitude": 108.025, "upstreamAreaKm2": 3296.6}},
        {"code": "b", "grid": {"latitude": 15.775, "longitude": 108.025, "upstreamAreaKm2": 3296.6}}]}))
    rows = {r["station"]: r for r in check_grid(tmp_path, reg, ["a", "b"])}
    assert rows["a"]["ok"] and not rows["b"]["ok"]
    write_mask(np.ones((2, 2), bool), lat, lon, tmp_path / "m.nc")
