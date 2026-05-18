"""FastAPI entrypoint for Turbo Meta Picker."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from project2.app.recommendation_service import RecommendationService
from project2.app.schemas import HealthResponse, RecommendRequest

APP_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_DIR = APP_DIR / "artifacts"
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="Turbo Meta Picker",
    description="Dota 2 Turbo quick-pick recommendation app backed by gold meta tables.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@lru_cache(maxsize=1)
def get_service() -> RecommendationService:
    artifact_dir = Path(os.environ.get("TURBO_META_ARTIFACT_DIR", str(DEFAULT_ARTIFACT_DIR)))
    return RecommendationService(artifact_dir)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
def health() -> dict:
    return get_service().health()


@app.get("/api/meta")
def meta() -> dict:
    return get_service().meta()


@app.post("/api/recommend")
def recommend(payload: RecommendRequest) -> dict:
    return get_service().recommend(payload)

