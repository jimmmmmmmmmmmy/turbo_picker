"""Application service wrapper around the recommendation engine."""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException

from project2.app.schemas import RecommendRequest
from project2.model.scorer import RecommendationEngine, RecommendationRequest


class RecommendationService:
    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = artifact_dir
        self.engine = RecommendationEngine.from_artifact_dir(artifact_dir)

    def health(self) -> dict:
        meta = self.engine.metadata()
        return {
            "status": "ok",
            "model_name": self.engine.model_name,
            "artifact_dir": str(self.artifact_dir),
            "hero_count": len(meta["heroes"]),
            "data_window": meta["data_window"],
        }

    def meta(self) -> dict:
        return self.engine.metadata()

    def recommend(self, payload: RecommendRequest) -> dict:
        unknown_heroes = self.engine.validate_hero_ids(
            payload.ally_heroes + payload.excluded_heroes + list(payload.ally_positions)
        )
        if unknown_heroes:
            raise HTTPException(
                status_code=400,
                detail={"message": "Unknown hero IDs in request.", "unknown_hero_ids": unknown_heroes},
            )
        return self.engine.recommend(
            RecommendationRequest(
                rank_band=payload.rank_band,
                lane_style=payload.lane_style,
                hero_search=payload.hero_search,
                ally_heroes=tuple(payload.ally_heroes),
                ally_positions=dict(payload.ally_positions),
                excluded_heroes=tuple(payload.excluded_heroes),
                top_k=payload.top_k,
            )
        )
