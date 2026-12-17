"""LISFLOOD giả: đọc settings, ghi dis.nc (= lưu lượng tỷ lệ với mưa) và tệp trạng thái cuối."""
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

root = ET.parse(sys.argv[1]).getroot()
tv = {e.get("name"): e.get("value") for e in root.iter("textvar")}
opt = {e.get("name"): e.get("choice") for e in root.iter("setoption")}
f = "%d/%m/%Y %H:%M"
n = (datetime.strptime(tv["StepEnd"], f) - datetime.strptime(tv["StepStart"], f)).days + 1
if opt["InitLisflood"] == "0" and not (Path(tv["PathInit"]) / "lz.end.nc").exists():
    sys.exit(3)
with Dataset(Path(tv["PathMeteo"]) / "pr.nc") as ds:
    pr = np.asarray(ds["pr"][:])
    lat, lon = np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:])
assert pr.shape[0] == n, (pr.shape, n)
out = Path(tv["PathOut"])
with Dataset(out / "dis.nc", "w") as ds:
    ds.createDimension("time", n); ds.createDimension("lat", len(lat)); ds.createDimension("lon", len(lon))
    ds.createVariable("lat", "f8", ("lat",))[:] = lat
    ds.createVariable("lon", "f8", ("lon",))[:] = lon
    ds.createVariable("dis", "f4", ("time", "lat", "lon"))[:] = pr * 10 + 1
with Dataset(out / "lz.end.nc", "w") as ds:
    ds.createDimension("x", 1)
    ds.createVariable("lz", "f4", ("x",))[:] = [1.0]
