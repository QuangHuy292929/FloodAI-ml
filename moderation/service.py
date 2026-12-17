"""Dịch vụ kiểm duyệt: POST /moderate. Chạy: uvicorn service:app --host 127.0.0.1 --port 8100"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from moderate import Moderator

app = FastAPI(title="FloodAI content moderation (prototype)", docs_url=None, redoc_url=None)
_moderator = Moderator(Path(__file__).parent / "model")


class ModerateRequest(BaseModel):
    text: str = Field(default="", max_length=10000)


@app.post("/moderate")
def moderate(request: ModerateRequest) -> dict:
    return _moderator.assess(request.text)


@app.get("/healthz")
def health() -> dict:
    return {"status": "ok"}
