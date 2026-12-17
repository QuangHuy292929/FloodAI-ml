import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from lisflood_glofas.config import ConfigError, load_config
from lisflood_glofas.forcing import ForcingError, cell_centers, fetch_daily
from lisflood_glofas.runner import RunError, forecast, warmup
from lisflood_glofas.service import create_app
from lisflood_glofas.config import Grid, RainConfig

TODAY = date(2026, 12, 17)
SETTINGS = """<lisfloodSettings><lfuser>
<textvar name="StepStart" value="x"/><textvar name="StepEnd" value="x"/>
<textvar name="PathMeteo" value="x"/><textvar name="PathOut" value="x"/><textvar name="PathInit" value="x"/>
</lfuser><lfoptions><setoption name="InitLisflood" choice="1"/>
<setoption name="repDischargeMaps" choice="0"/></lfoptions></lisfloodSettings>"""


def mock_open_meteo(request: httpx.Request) -> httpx.Response:
    q = request.url.params
    lats, lons = q["latitude"].split(","), q["longitude"].split(",")
    start, end = date.fromisoformat(q["start_date"]), date.fromisoformat(q["end_date"])
    n = (end - start).days + 1
    items = [{"daily": {"time": [str(start)] * n, "precipitation_sum": [5.0] * n,
                        "temperature_2m_mean": [25.0] * n, "et0_fao_evapotranspiration": [4.0] * n}}
             for _ in lats]
    return httpx.Response(200, json=items if len(items) > 1 else items[0])


@pytest.fixture
def cfg(tmp_path):
    (tmp_path / "base.xml").write_text(SETTINGS)
    (tmp_path / "config.json").write_text(json.dumps({
        "workdir": "work", "results_dir": "results",
        "lisflood_command": [sys.executable, str(Path(__file__).with_name("fake_lisflood.py"))],
        "catchments": [{"name": "c1", "base_settings": "base.xml",
                        "grid": {"lat_min": 15.5, "lat_max": 16.0, "lon_min": 107.5, "lon_max": 108.1, "step": 0.05},
                        "stations": [{"code": "nong_son", "latitude": 15.725, "longitude": 108.025}],
                        "state_variables": ["lz"], "step_time_of_day": "06:00"}]}))
    return load_config(tmp_path / "config.json")


@pytest.fixture
def client():
    with httpx.Client(transport=httpx.MockTransport(mock_open_meteo)) as c:
        yield c


def test_cell_centers_match_glofas_grid():
    lats, lons = cell_centers(Grid(15.5, 16.0, 107.5, 108.1))
    assert 15.725 in lats and 108.025 in lons and lats[0] > lats[-1]


def test_missing_forcing_is_rejected_not_filled():
    def handler(request):
        return httpx.Response(200, json={"daily": {"time": ["2026-12-17"], "precipitation_sum": [None],
                                                   "temperature_2m_mean": [1], "et0_fao_evapotranspiration": [1]}})
    with httpx.Client(transport=httpx.MockTransport(handler)) as c, pytest.raises(ForcingError):
        fetch_daily(c, RainConfig(), np.array([15.7]), np.array([108.0]), TODAY, TODAY, TODAY)


def test_forecast_requires_warmup(cfg, client):
    with pytest.raises(RunError, match="warmup"):
        forecast(cfg, cfg.catchments[0], client, TODAY)


def test_warmup_catchup_forecast_and_service(cfg, client):
    c = cfg.catchments[0]
    warmup(cfg, c, client, date(2026, 12, 1), date(2026, 12, 15))  # trạng thái đến 14/12
    now = datetime(2026, 12, 17, 3, tzinfo=timezone.utc)
    paths = forecast(cfg, c, client, TODAY, now)  # bắt kịp 15–16/12 rồi dự báo 17–24/12
    body = json.loads(paths["nong_son"].read_text())
    assert body["daily"]["time"][0] == "2026-12-17" and len(body["daily"]["river_discharge"]) == 8
    assert body["daily"]["river_discharge"][0] == pytest.approx(51.0)
    assert body["daily_units"]["river_discharge"] == "m³/s" and body["utc_offset_seconds"] == 0

    api = TestClient(create_app(cfg, clock=lambda: now))
    ok = api.get("/v1/flood", params={"latitude": 15.725, "longitude": 108.025})
    assert ok.status_code == 200 and ok.json() == body
    assert api.get("/v1/flood", params={"latitude": 10, "longitude": 100}).status_code == 404
    meta = api.get("/data/glofas_forecast_v4/static/meta.json").json()
    assert meta["last_run_initialisation_time"] <= meta["last_run_availability_time"]
    stale = TestClient(create_app(cfg, clock=lambda: datetime(2026, 12, 18, 1, tzinfo=timezone.utc)))
    assert stale.get("/v1/flood", params={"latitude": 15.725, "longitude": 108.025}).status_code == 503


def test_config_rejects_station_outside_grid(tmp_path):
    (tmp_path / "base.xml").write_text(SETTINGS)
    (tmp_path / "c.json").write_text(json.dumps({"catchments": [{
        "name": "x", "base_settings": "base.xml",
        "grid": {"lat_min": 1, "lat_max": 2, "lon_min": 1, "lon_max": 2},
        "stations": [{"code": "s", "latitude": 9, "longitude": 1.5}]}]}))
    with pytest.raises(ConfigError):
        load_config(tmp_path / "c.json")


def test_render_overrides_every_duplicate_textvar(tmp_path):
    import xml.etree.ElementTree as ET
    from lisflood_glofas.settings import render
    xml = ("<lisfloodSettings><lfoptions><setoption name='InitLisflood' choice='1'/>"
           "<setoption name='repDischargeMaps' choice='0'/></lfoptions>"
           "<lfuser><textvar name='StepStart' value='a'/><textvar name='StepEnd' value='a'/>"
           "<textvar name='PathMeteo' value='a'/><textvar name='PathOut' value='a'/></lfuser>"
           "<lfbinding><textvar name='StepStart' value='$(StepStart)'/></lfbinding></lfisfloodSettings>"
           ).replace("lfisfloodSettings", "lisfloodSettings")
    (tmp_path / "b.xml").write_text(xml)
    (tmp_path / "c.json").write_text(json.dumps({"catchments": [{
        "name": "x", "base_settings": "b.xml",
        "grid": {"lat_min": 1, "lat_max": 2, "lon_min": 1, "lon_max": 2},
        "stations": [{"code": "s", "latitude": 1.5, "longitude": 1.5}]}]}))
    c = load_config(tmp_path / "c.json").catchments[0]
    from lisflood_glofas.settings import render as r
    out = r(c, tmp_path / "o.xml", date(2026, 1, 2), date(2026, 1, 9), tmp_path / "m", tmp_path / "out", None, False)
    values = [e.get("value") for e in ET.parse(out).getroot().iter("textvar") if e.get("name") == "StepStart"]
    assert values == ["02/01/2026 00:00"] * 2
