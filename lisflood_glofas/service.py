"""Máy chủ chỉ đọc: giả lập hai endpoint Open-Meteo mà backend .NET đang gọi."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .config import Config


def create_app(cfg: Config, clock=lambda: datetime.now(timezone.utc)) -> FastAPI:
    app = FastAPI(title="LISFLOOD local flood API", docs_url=None, redoc_url=None)

    def error(status: int, reason: str) -> JSONResponse:
        return JSONResponse({"error": True, "reason": reason}, status_code=status)

    @app.get("/v1/flood")
    def flood(latitude: float, longitude: float):
        match = cfg.catchment_of(latitude, longitude)
        if match is None:
            return error(404, "Không có trạm LISFLOOD tại tọa độ này.")
        path = cfg.results_dir / f"{match[1].code}.json"
        if not path.exists():
            return error(503, "Chưa có kết quả LISFLOOD.")
        body = json.loads(path.read_text(encoding="utf-8"))
        if body["daily"]["time"][0] != clock().date().isoformat():
            return error(503, "Kết quả LISFLOOD không phải của ngày UTC hiện tại.")
        return body

    @app.get("/data/glofas_forecast_v4/static/meta.json")
    def meta():
        path = cfg.results_dir / "meta.json"
        if not path.exists():
            return error(503, "Chưa có metadata.")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.get("/healthz")
    def health():
        return {"status": "ok"}

    return app
