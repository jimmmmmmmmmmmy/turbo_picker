"""API schemas for Turbo Meta Picker."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RecommendRequest(BaseModel):
    rank_band: str = Field(default="all")
    lane_style: str = Field(default="flex")
    hero_search: str = Field(default="", max_length=64)
    ally_heroes: list[int] = Field(default_factory=list, max_length=5)
    ally_positions: dict[int, str] = Field(default_factory=dict)
    excluded_heroes: list[int] = Field(default_factory=list, max_length=20)
    top_k: int = Field(default=10, ge=1, le=10)


class HealthResponse(BaseModel):
    status: str
    model_name: str
    artifact_dir: str
    hero_count: int
    data_window: dict
