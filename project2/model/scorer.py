"""Recommendation scorer for Turbo Meta Picker."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LANE_STYLE_ALIASES = {
    "carry": "position_1",
    "safe_lane": "position_1",
    "safelane": "position_1",
    "mid": "position_2",
    "mid_lane": "position_2",
    "offlane": "position_3",
    "off_lane": "position_3",
    "roam": "position_4",
    "soft_support": "position_4",
    "position4": "position_4",
    "support": "position_5",
    "hard_support": "position_5",
    "position5": "position_5",
}

LANE_STYLE_LABELS = {
    "flex": "Flex",
    "position_1": "Position 1",
    "position_2": "Position 2",
    "position_3": "Position 3",
    "position_4": "Position 4",
    "position_5": "Position 5",
}

POSITION_STYLES = tuple(f"position_{index}" for index in range(1, 6))


@dataclass(frozen=True)
class RecommendationRequest:
    rank_band: str = "all"
    lane_style: str = "flex"
    hero_search: str = ""
    ally_heroes: tuple[int, ...] = ()
    ally_positions: dict[int, str] = field(default_factory=dict)
    excluded_heroes: tuple[int, ...] = ()
    top_k: int = 10


class RecommendationEngine:
    def __init__(
        self,
        *,
        hero_meta: pd.DataFrame,
        pair_synergy: pd.DataFrame,
        lane_style_tags: pd.DataFrame,
        hero_lookup: dict[int, str],
        model_config: dict[str, Any],
    ) -> None:
        self.hero_meta = hero_meta.copy()
        self.pair_synergy = pair_synergy.copy()
        self.lane_style_tags = lane_style_tags.copy()
        self.hero_lookup = hero_lookup
        self.model_config = model_config
        self.model_name = str(model_config.get("model_name", "turbo_meta_picker_v1"))
        self.rank_bands = sorted(set(self.hero_meta["rank_band"].astype(str)))
        self.lane_styles = sorted(set(self.lane_style_tags["lane_style"].astype(str)))
        configured_labels = model_config.get("lane_style_labels", {})
        self.lane_style_labels = {**LANE_STYLE_LABELS, **configured_labels}
        self.hero_ids = sorted(int(hero_id) for hero_id in self.hero_lookup)
        self.minimum_pair_support = int(model_config.get("minimum_pair_support", 15))
        self.all_band_pair_minimum_support = int(
            model_config.get("all_band_pair_minimum_support", max(30, self.minimum_pair_support))
        )
        self.hero_rank_fallback_prior = float(model_config.get("hero_rank_fallback_prior", 150.0))

        self.hero_meta["hero_id"] = self.hero_meta["hero_id"].astype(int)
        self.pair_synergy["hero_id_1"] = self.pair_synergy["hero_id_1"].astype(int)
        self.pair_synergy["hero_id_2"] = self.pair_synergy["hero_id_2"].astype(int)
        self.lane_style_tags["hero_id"] = self.lane_style_tags["hero_id"].astype(int)
        self._prepare_optional_columns()
        self._pair_lookup = self._build_pair_lookup()
        self._primary_position_lookup = self._build_primary_position_lookup()

    @classmethod
    def from_artifact_dir(cls, artifact_dir: Path) -> "RecommendationEngine":
        hero_meta = pd.read_csv(artifact_dir / "hero_meta.csv")
        pair_synergy = pd.read_csv(artifact_dir / "hero_pair_synergy.csv")
        lane_style_tags = pd.read_csv(artifact_dir / "hero_lane_style_tags.csv")
        raw_lookup = json.loads((artifact_dir / "hero_lookup.json").read_text(encoding="utf-8"))
        model_config = json.loads((artifact_dir / "recommendation_model.json").read_text(encoding="utf-8"))
        hero_lookup = {int(hero_id): str(name) for hero_id, name in raw_lookup.items()}
        return cls(
            hero_meta=hero_meta,
            pair_synergy=pair_synergy,
            lane_style_tags=lane_style_tags,
            hero_lookup=hero_lookup,
            model_config=model_config,
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "rank_bands": self.rank_bands,
            "lane_styles": self.lane_styles,
            "lane_style_labels": {
                style: self.lane_style_labels.get(style, style.replace("_", " "))
                for style in self.lane_styles
            },
            "heroes": [
                {"hero_id": hero_id, "hero_name": self.hero_lookup[hero_id]}
                for hero_id in self.hero_ids
            ],
            "data_window": self.model_config.get("data_window", {}),
        }

    def validate_hero_ids(self, hero_ids: list[int]) -> list[int]:
        valid = set(self.hero_ids)
        return [hero_id for hero_id in hero_ids if hero_id not in valid]

    def recommend(self, request: RecommendationRequest) -> dict[str, Any]:
        rank_band = request.rank_band if request.rank_band in self.rank_bands else "all"
        lane_style = self._normalize_lane_style(request.lane_style)
        max_team_heroes = int(self.model_config.get("max_team_heroes", 5))
        top_k = min(max(int(request.top_k), 1), 10)
        hero_search = str(request.hero_search or "").strip().lower()
        excluded = set(int(hero_id) for hero_id in request.excluded_heroes)
        allies = tuple(dict.fromkeys(int(hero_id) for hero_id in request.ally_heroes))[:max_team_heroes]
        assigned_positions = {
            int(hero_id): str(lane_style)
            for hero_id, lane_style in (request.ally_positions or {}).items()
            if int(hero_id) in allies and str(lane_style) in POSITION_STYLES
        }

        weights = self.model_config.get("weights", {})
        hero_strength_weight = float(weights.get("hero_strength", 0.45))
        trend_weight = float(weights.get("recent_trend", 0.10))
        lane_weight = float(weights.get("lane_style_fit", 0.05))
        ally_weight = float(weights.get("ally_synergy", 0.15))
        scales = self.model_config.get("component_scales", {})
        hero_scale = float(scales.get("hero_strength_pp", 8.0))
        trend_scale = float(scales.get("recent_trend_pp", 5.0))
        ally_scale = float(scales.get("ally_synergy_pp", 5.0))
        score_center = float(self.model_config.get("score_center", 0.50))
        score_spread = float(self.model_config.get("score_spread", 0.10))
        team_weights = self.model_config.get("team_context_sort_weights", {})
        team_synergy_weight = float(team_weights.get("ally_synergy", 0.60))
        team_strength_weight = float(team_weights.get("hero_strength", 0.30))
        team_trend_weight = float(team_weights.get("recent_trend", 0.10))
        team_lane_weight = float(team_weights.get("lane_style_fit", 0.0))

        heroes = self.hero_meta[self.hero_meta["rank_band"] == rank_band].copy()
        if heroes.empty:
            rank_band = "all"
            heroes = self.hero_meta[self.hero_meta["rank_band"] == rank_band].copy()
        team_feature_lookup = self._team_feature_lookup(rank_band, hero_scale, trend_scale)
        current_team_comp = self._team_comp_summary(
            allies,
            rank_band,
            feature_lookup=team_feature_lookup,
            ally_scale=ally_scale,
            score_center=score_center,
            score_spread=score_spread,
            team_synergy_weight=team_synergy_weight,
            team_strength_weight=team_strength_weight,
            team_trend_weight=team_trend_weight,
            team_lane_weight=team_lane_weight,
            assigned_positions=assigned_positions,
        )
        occupied_positions = {
            str(position)
            for position in current_team_comp.get("team_comp_position_counts", {})
            if str(position) in POSITION_STYLES
        }
        if len(allies) >= max_team_heroes:
            return {
                "model_name": self.model_name,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "data_window": self.model_config.get("data_window", {}),
                "team_comp": current_team_comp,
                "request": {
                    "rank_band": rank_band,
                    "lane_style": lane_style,
                    "hero_search": hero_search,
                    "ally_heroes": list(allies),
                    "ally_positions": assigned_positions,
                    "excluded_heroes": sorted(excluded),
                    "top_k": top_k,
                    "position_significant_pool": False,
                    "sort_metric": "team_comp_score",
                    "team_positive_pool": False,
                    "team_synergy_positive_count": 0,
                    "team_full": True,
                    "max_team_heroes": max_team_heroes,
                    "team_occupied_positions": sorted(occupied_positions),
                },
                "recommendations": [],
            }
        heroes = heroes[~heroes["hero_id"].isin(excluded | set(allies))].copy()
        if allies and occupied_positions:
            heroes = heroes[
                heroes["hero_id"].apply(
                    lambda hero_id: self._candidate_position_available(int(hero_id), rank_band, occupied_positions)
                )
            ].copy()
        if hero_search:
            heroes = heroes[
                heroes["hero_name"].astype(str).str.lower().str.contains(hero_search, regex=False)
            ].copy()
        if heroes.empty:
            return {
                "model_name": self.model_name,
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "data_window": self.model_config.get("data_window", {}),
                "team_comp": current_team_comp,
                "request": {
                    "rank_band": rank_band,
                    "lane_style": lane_style,
                    "hero_search": hero_search,
                    "ally_heroes": list(allies),
                    "ally_positions": assigned_positions,
                    "excluded_heroes": sorted(excluded),
                    "top_k": top_k,
                    "position_significant_pool": False,
                    "sort_metric": "team_comp_score" if allies else "recommendation_win_rate",
                    "team_positive_pool": False,
                    "team_synergy_positive_count": 0,
                    "team_full": False,
                    "max_team_heroes": max_team_heroes,
                    "team_occupied_positions": sorted(occupied_positions),
                },
                "recommendations": [],
            }
        heroes = self._add_rank_fallback_features(heroes, rank_band)

        lane_columns = [
            "hero_id",
            "fit_score",
            "source",
            "observed_matches",
            "observed_win_rate",
            "observed_smoothed_win_rate",
            "observed_style_baseline_win_rate",
            "observed_pick_share",
            "observed_position_delta_pp",
            "observed_position_lcb_delta_pp",
            "observed_position_ci_low",
            "observed_position_ci_high",
            "observed_position_p_value",
            "observed_position_bh_fdr_p_value",
            "observed_position_bonferroni_p_value",
            "observed_position_signal",
            "lane_style_confidence",
        ]
        lane_columns = [column for column in lane_columns if column in self.lane_style_tags.columns]
        lane_fit = self._lane_fit_for_request(lane_style, rank_band, lane_columns).rename(
            columns={"source": "lane_style_source"}
        )
        heroes = heroes.merge(lane_fit, on="hero_id", how="left")
        heroes["fit_score"] = heroes["fit_score"].fillna(0.50)
        heroes["lane_style_source"] = heroes["lane_style_source"].fillna("default")
        if "observed_matches" not in heroes.columns:
            heroes["observed_matches"] = 0
        if "observed_win_rate" not in heroes.columns:
            heroes["observed_win_rate"] = np.nan
        if "observed_smoothed_win_rate" not in heroes.columns:
            heroes["observed_smoothed_win_rate"] = heroes["observed_win_rate"]
        if "observed_pick_share" not in heroes.columns:
            heroes["observed_pick_share"] = 0.0
        if "lane_style_confidence" not in heroes.columns:
            heroes["lane_style_confidence"] = "metadata"
        heroes["observed_matches"] = pd.to_numeric(heroes["observed_matches"], errors="coerce").fillna(0)
        heroes["observed_win_rate"] = pd.to_numeric(heroes["observed_win_rate"], errors="coerce")
        heroes["observed_smoothed_win_rate"] = pd.to_numeric(
            heroes["observed_smoothed_win_rate"], errors="coerce"
        ).fillna(heroes["observed_win_rate"])
        if "observed_style_baseline_win_rate" not in heroes.columns:
            heroes["observed_style_baseline_win_rate"] = np.nan
        heroes["observed_style_baseline_win_rate"] = pd.to_numeric(
            heroes["observed_style_baseline_win_rate"], errors="coerce"
        ).fillna(heroes["effective_baseline_win_rate"])
        heroes["observed_pick_share"] = pd.to_numeric(heroes["observed_pick_share"], errors="coerce").fillna(0)
        numeric_position_columns = [
            "observed_position_delta_pp",
            "observed_position_lcb_delta_pp",
            "observed_position_ci_low",
            "observed_position_ci_high",
            "observed_position_p_value",
            "observed_position_bh_fdr_p_value",
            "observed_position_bonferroni_p_value",
        ]
        for column in numeric_position_columns:
            if column not in heroes.columns:
                heroes[column] = np.nan
            heroes[column] = pd.to_numeric(heroes[column], errors="coerce")
        if "observed_position_signal" not in heroes.columns:
            heroes["observed_position_signal"] = "not_observed"
        heroes["observed_position_signal"] = heroes["observed_position_signal"].fillna("not_observed").astype(str)
        heroes["lane_style_confidence"] = heroes["lane_style_confidence"].fillna("metadata")
        heroes["position_fit_penalty"] = self._position_fit_penalty(heroes, lane_style)

        synergy_rows = heroes["hero_id"].apply(
            lambda candidate_id: self._average_ally_synergy_stats(candidate_id, allies, rank_band)
        )
        synergy_df = pd.DataFrame(list(synergy_rows), index=heroes.index)
        heroes = pd.concat([heroes, synergy_df], axis=1)
        ally_count = max(len(allies), 1)
        heroes["ally_synergy_coverage"] = (
            pd.to_numeric(heroes["ally_synergy_pairs"], errors="coerce").fillna(0.0) / ally_count
        ).clip(0.0, 1.0)
        heroes["low_sample_penalty"] = heroes["matches"].apply(
            lambda matches: max(0.0, (50.0 - float(matches)) / 50.0) * 0.02
        )

        heroes["hero_strength_delta_pp"] = (
            heroes["effective_smoothed_win_rate"] - heroes["effective_baseline_win_rate"]
        ) * 100.0
        heroes["strength_component"] = (heroes["hero_strength_delta_pp"].clip(-hero_scale, hero_scale) / hero_scale)
        heroes["position_strength_delta_pp"] = (
            heroes["observed_smoothed_win_rate"] - heroes["observed_style_baseline_win_rate"]
        ) * 100.0
        heroes["position_strength_component"] = (
            heroes["position_strength_delta_pp"].clip(-hero_scale, hero_scale) / hero_scale
        ).fillna(0.0)
        heroes["position_support_weight"] = self._position_support_weight(heroes, lane_style)
        heroes["position_stat_eligible"] = self._position_stat_eligible(heroes, lane_style)
        position_signal_required = bool(self.model_config.get("position_signal_required_for_positive_boost", True))
        if position_signal_required:
            heroes["position_strength_component_for_score"] = np.where(
                heroes["position_stat_eligible"],
                heroes["position_strength_component"],
                np.minimum(heroes["position_strength_component"], 0.0),
            )
        else:
            heroes["position_strength_component_for_score"] = heroes["position_strength_component"]
        heroes["position_stat_penalty"] = self._position_stat_penalty(heroes, lane_style)
        global_discount = float(self.model_config.get("position_view_global_strength_discount", 0.65))
        effective_global_weight = 1.0 - global_discount * heroes["position_support_weight"]
        heroes["blended_strength_component"] = (
            effective_global_weight * heroes["strength_component"]
            + (1.0 - effective_global_weight) * heroes["position_strength_component_for_score"]
        )
        heroes["trend_component"] = (heroes["effective_trend_pp"].clip(-trend_scale, trend_scale) / trend_scale)
        heroes["lane_component"] = ((heroes["fit_score"] - 0.50) / 0.40).clip(-1.0, 1.0)
        heroes["ally_component"] = (heroes["ally_synergy_delta_pp"].clip(-ally_scale, ally_scale) / ally_scale)
        heroes["team_synergy_sort_delta_pp"] = heroes["ally_synergy_delta_pp"] * heroes["ally_synergy_coverage"]
        heroes["team_synergy_component"] = (
            heroes["team_synergy_sort_delta_pp"].clip(-ally_scale, ally_scale) / ally_scale
        )
        heroes["raw_score_index"] = (
            hero_strength_weight * heroes["blended_strength_component"]
            + trend_weight * heroes["trend_component"]
            + lane_weight * heroes["lane_component"]
            + ally_weight * heroes["ally_component"]
        )
        heroes["team_context_score"] = (
            team_synergy_weight * heroes["team_synergy_component"]
            + team_strength_weight * heroes["blended_strength_component"]
            + team_trend_weight * heroes["trend_component"]
            + team_lane_weight * heroes["lane_component"]
        )
        team_comp_rows = [
            self._team_comp_summary(
                (*allies, int(row.hero_id)),
                rank_band,
                feature_lookup=team_feature_lookup,
                ally_scale=ally_scale,
                score_center=score_center,
                score_spread=score_spread,
                team_synergy_weight=team_synergy_weight,
                team_strength_weight=team_strength_weight,
                team_trend_weight=team_trend_weight,
                team_lane_weight=team_lane_weight,
                candidate_hero_id=int(row.hero_id),
                candidate_lane_style=lane_style if lane_style in POSITION_STYLES else None,
                candidate_strength_component=float(row.blended_strength_component),
                candidate_trend_component=float(row.trend_component),
                candidate_lane_component=float(row.lane_component),
                assigned_positions=assigned_positions,
            )
            for row in heroes.itertuples(index=False)
        ]
        heroes = pd.concat([heroes, pd.DataFrame(team_comp_rows, index=heroes.index)], axis=1)
        heroes["team_comp_score_delta"] = heroes["team_comp_score"] - float(current_team_comp["team_comp_score"])
        heroes["score"] = (
            score_center
            + score_spread * heroes["raw_score_index"]
            - heroes["low_sample_penalty"]
            - heroes["position_fit_penalty"]
            - heroes["position_stat_penalty"]
        ).clip(0.0, 1.0)
        heroes["position_estimate_weight"] = np.where(
            heroes["position_stat_eligible"],
            heroes["position_support_weight"],
            0.0,
        )
        heroes["estimated_win_rate"] = (
            (
                heroes["position_estimate_weight"]
                * heroes["observed_smoothed_win_rate"].fillna(heroes["effective_smoothed_win_rate"])
                + (1.0 - heroes["position_estimate_weight"]) * heroes["effective_smoothed_win_rate"]
            )
            + (heroes["ally_synergy_delta_pp"].fillna(0.0) / 100.0) * 0.15
            + (heroes["effective_trend_pp"].fillna(0.0) / 100.0) * 0.10
        ).clip(0.0, 1.0)
        position_min_support = float(self.model_config.get("observed_position_min_support", 30))
        position_win_rate_available = (
            (lane_style != "flex")
            & heroes["observed_matches"].ge(position_min_support)
            & heroes["observed_win_rate"].notna()
        )
        heroes["recommendation_win_rate"] = np.where(
            position_win_rate_available,
            heroes["observed_win_rate"],
            heroes["win_rate"],
        )
        heroes["recommendation_win_rate_source"] = np.where(
            position_win_rate_available,
            "observed_position_win_rate",
            "rank_band_win_rate",
        )

        position_significant_pool = bool(heroes["position_stat_eligible"].any())
        if position_significant_pool:
            heroes = heroes[heroes["position_stat_eligible"]].copy()

        sort_metric = "team_comp_score" if allies else "recommendation_win_rate"
        team_positive_pool = False
        team_synergy_positive_count = 0
        if allies:
            positive_threshold = float(self.model_config.get("minimum_positive_team_synergy_pp", 0.25))
            heroes["team_synergy_positive"] = (
                (heroes["team_synergy_sort_delta_pp"] > positive_threshold)
                & (heroes["ally_synergy_coverage"] > 0.0)
                & (heroes["effective_smoothed_win_rate"] >= heroes["effective_baseline_win_rate"])
            )
            team_synergy_positive_count = int(heroes["team_synergy_positive"].sum())
            team_positive_pool = team_synergy_positive_count > 0
        else:
            heroes["team_synergy_positive"] = False
        sort_columns = [
            sort_metric,
            "team_synergy_sort_delta_pp",
            "recommendation_win_rate",
            "estimated_win_rate",
            "matches",
            "score",
        ]
        if sort_metric == "recommendation_win_rate":
            sort_columns = ["recommendation_win_rate", "matches", "score"]
        elif allies:
            sort_columns = [
                "team_synergy_positive",
                "team_comp_score",
                "team_synergy_sort_delta_pp",
                "team_context_score",
                "recommendation_win_rate",
                "matches",
                "score",
            ]
        heroes = heroes.sort_values(
            sort_columns,
            ascending=[False] * len(sort_columns),
        ).head(top_k)
        recommendations = [self._format_recommendation(row, lane_style) for row in heroes.itertuples(index=False)]
        return {
            "model_name": self.model_name,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_window": self.model_config.get("data_window", {}),
            "team_comp": current_team_comp,
            "request": {
                "rank_band": rank_band,
                "lane_style": lane_style,
                "hero_search": hero_search,
                "ally_heroes": list(allies),
                "ally_positions": assigned_positions,
                "excluded_heroes": sorted(excluded),
                "top_k": top_k,
                "position_significant_pool": position_significant_pool,
                "sort_metric": sort_metric,
                "team_positive_pool": team_positive_pool,
                "team_synergy_positive_count": team_synergy_positive_count,
                "team_full": False,
                "max_team_heroes": max_team_heroes,
                "team_occupied_positions": sorted(occupied_positions),
            },
            "recommendations": recommendations,
        }

    def _lane_fit_for_request(self, lane_style: str, rank_band: str, columns: list[str]) -> pd.DataFrame:
        lane_fit = self.lane_style_tags[self.lane_style_tags["lane_style"] == lane_style].copy()
        if "rank_band" not in lane_fit.columns:
            return lane_fit[columns]

        requested = lane_fit[lane_fit["rank_band"].astype(str) == str(rank_band)].copy()
        fallback = lane_fit[lane_fit["rank_band"].astype(str) == "all"].copy()
        if requested.empty:
            selected = fallback
        else:
            requested["_rank_priority"] = 0
            fallback["_rank_priority"] = 1
            selected = (
                pd.concat([requested, fallback], ignore_index=True)
                .sort_values(["hero_id", "_rank_priority"])
                .drop_duplicates(subset=["hero_id"], keep="first")
                .drop(columns=["_rank_priority"])
            )
        selected_columns = [column for column in columns if column in selected.columns]
        return selected[selected_columns]

    def _normalize_lane_style(self, requested: str) -> str:
        requested_style = str(requested or "flex")
        if requested_style in self.lane_styles:
            return requested_style
        alias = LANE_STYLE_ALIASES.get(requested_style)
        if alias in self.lane_styles:
            return alias
        return "flex" if "flex" in self.lane_styles else self.lane_styles[0]

    def _prepare_optional_columns(self) -> None:
        if "shrunk_trend_pp" not in self.hero_meta.columns:
            prior_strength = float(self.model_config.get("prior_strength", 50.0))
            recent_matches = pd.to_numeric(self.hero_meta.get("recent_matches", 0), errors="coerce").fillna(0.0)
            trend_pp = pd.to_numeric(self.hero_meta.get("trend_pp", 0.0), errors="coerce").fillna(0.0)
            self.hero_meta["trend_sample_weight"] = recent_matches / (recent_matches + prior_strength)
            self.hero_meta["shrunk_trend_pp"] = trend_pp * self.hero_meta["trend_sample_weight"]
        if "pair_matches" in self.pair_synergy.columns:
            pair_matches = pd.to_numeric(self.pair_synergy["pair_matches"], errors="coerce").fillna(0).astype(int)
        else:
            pair_matches = pd.Series(0, index=self.pair_synergy.index)
            self.pair_synergy["pair_matches"] = pair_matches
        if "meets_minimum_support" not in self.pair_synergy.columns:
            self.pair_synergy["meets_minimum_support"] = pair_matches >= self.minimum_pair_support
        if "pair_confidence" not in self.pair_synergy.columns:
            self.pair_synergy["pair_confidence"] = np.select(
                [pair_matches >= 100, pair_matches >= 40, pair_matches >= self.minimum_pair_support],
                ["high", "medium", "low"],
                default="thin",
            )
        if "pair_support_weight" not in self.pair_synergy.columns:
            pair_prior = float(self.model_config.get("pair_shrinkage_prior", 100.0))
            self.pair_synergy["pair_support_weight"] = pair_matches / (pair_matches + pair_prior)
        if "unshrunk_synergy_delta_pp" not in self.pair_synergy.columns:
            self.pair_synergy["unshrunk_synergy_delta_pp"] = self.pair_synergy.get("synergy_delta_pp", 0.0)
        optional_hero_defaults = {
            "win_rate_delta_pp": (self.hero_meta["win_rate"] - self.hero_meta["baseline_win_rate"]) * 100.0,
            "win_rate_ci_low": np.nan,
            "win_rate_ci_high": np.nan,
            "p_value_vs_baseline": np.nan,
            "p_value_two_sided_vs_baseline": np.nan,
            "p_value_bonferroni_rank_band": np.nan,
            "p_value_bh_fdr_rank_band": np.nan,
            "statistical_signal": "not_available",
        }
        for column, default in optional_hero_defaults.items():
            if column not in self.hero_meta.columns:
                self.hero_meta[column] = default

    def _build_pair_lookup(self) -> dict[tuple[str, int, int], dict[str, Any]]:
        lookup: dict[tuple[str, int, int], dict[str, Any]] = {}
        for row in self.pair_synergy.itertuples(index=False):
            low, high = sorted((int(row.hero_id_1), int(row.hero_id_2)))
            support_flag = row.meets_minimum_support
            if isinstance(support_flag, str):
                meets_minimum_support = support_flag.strip().lower() in {"true", "1", "yes"}
            else:
                meets_minimum_support = bool(support_flag)
            lookup[(str(row.rank_band), low, high)] = {
                "synergy_delta_pp": float(row.synergy_delta_pp),
                "pair_matches": int(row.pair_matches),
                "pair_confidence": str(row.pair_confidence),
                "meets_minimum_support": meets_minimum_support,
            }
        return lookup

    def _add_rank_fallback_features(self, heroes: pd.DataFrame, rank_band: str) -> pd.DataFrame:
        all_heroes = self.hero_meta[self.hero_meta["rank_band"] == "all"][
            ["hero_id", "matches", "smoothed_win_rate", "baseline_win_rate", "shrunk_trend_pp"]
        ].rename(
            columns={
                "matches": "all_matches",
                "smoothed_win_rate": "all_smoothed_win_rate",
                "baseline_win_rate": "all_baseline_win_rate",
                "shrunk_trend_pp": "all_shrunk_trend_pp",
            }
        )
        heroes = heroes.merge(all_heroes, on="hero_id", how="left")
        for column in ["all_smoothed_win_rate", "all_baseline_win_rate", "all_shrunk_trend_pp"]:
            fallback_column = column.replace("all_", "")
            if fallback_column in heroes.columns:
                heroes[column] = heroes[column].fillna(heroes[fallback_column])
        heroes["all_matches"] = heroes["all_matches"].fillna(heroes["matches"]).astype(float)
        if rank_band == "all":
            heroes["rank_sample_weight"] = 1.0
        else:
            matches = pd.to_numeric(heroes["matches"], errors="coerce").fillna(0.0)
            heroes["rank_sample_weight"] = matches / (matches + self.hero_rank_fallback_prior)
        heroes["effective_smoothed_win_rate"] = (
            heroes["rank_sample_weight"] * heroes["smoothed_win_rate"]
            + (1.0 - heroes["rank_sample_weight"]) * heroes["all_smoothed_win_rate"]
        )
        heroes["effective_baseline_win_rate"] = (
            heroes["rank_sample_weight"] * heroes["baseline_win_rate"]
            + (1.0 - heroes["rank_sample_weight"]) * heroes["all_baseline_win_rate"]
        )
        heroes["effective_trend_pp"] = (
            heroes["rank_sample_weight"] * heroes["shrunk_trend_pp"]
            + (1.0 - heroes["rank_sample_weight"]) * heroes["all_shrunk_trend_pp"]
        )
        return heroes

    def _team_feature_lookup(self, rank_band: str, hero_scale: float, trend_scale: float) -> dict[int, dict[str, float]]:
        feature_rows = self.hero_meta[self.hero_meta["rank_band"] == rank_band].copy()
        if feature_rows.empty:
            feature_rows = self.hero_meta[self.hero_meta["rank_band"] == "all"].copy()
        if feature_rows.empty:
            return {}
        feature_rows = self._add_rank_fallback_features(feature_rows, rank_band)
        feature_rows["team_strength_component"] = (
            ((feature_rows["effective_smoothed_win_rate"] - feature_rows["effective_baseline_win_rate"]) * 100.0)
            .clip(-hero_scale, hero_scale)
            / hero_scale
        )
        feature_rows["team_trend_component"] = (
            pd.to_numeric(feature_rows["effective_trend_pp"], errors="coerce").fillna(0.0)
            .clip(-trend_scale, trend_scale)
            / trend_scale
        )
        feature_rows["team_hero_observations"] = pd.to_numeric(feature_rows["matches"], errors="coerce").fillna(0.0)
        return {
            int(row.hero_id): {
                "strength_component": float(row.team_strength_component),
                "trend_component": float(row.team_trend_component),
                "hero_observations": float(row.team_hero_observations),
            }
            for row in feature_rows.itertuples(index=False)
        }

    def _build_primary_position_lookup(self) -> dict[tuple[str, int], dict[str, Any]]:
        if "lane_style" not in self.lane_style_tags.columns:
            return {}

        position_rows = self.lane_style_tags[
            self.lane_style_tags["lane_style"].astype(str).isin(POSITION_STYLES)
        ].copy()
        if position_rows.empty:
            return {}
        if "rank_band" not in position_rows.columns:
            position_rows["rank_band"] = "all"
        for column in ["observed_matches", "observed_pick_share", "fit_score"]:
            if column not in position_rows.columns:
                position_rows[column] = 0.0
            position_rows[column] = pd.to_numeric(position_rows[column], errors="coerce").fillna(0.0)
        position_rows["source"] = position_rows.get("source", "unknown")
        selected = (
            position_rows.sort_values(
                ["rank_band", "hero_id", "observed_matches", "observed_pick_share", "fit_score"],
                ascending=[True, True, False, False, False],
            )
            .drop_duplicates(subset=["rank_band", "hero_id"], keep="first")
            .copy()
        )
        lookup: dict[tuple[str, int], dict[str, Any]] = {}
        for row in selected.itertuples(index=False):
            lookup[(str(row.rank_band), int(row.hero_id))] = {
                "lane_style": str(row.lane_style),
                "label": self.lane_style_labels.get(str(row.lane_style), str(row.lane_style).replace("_", " ")),
                "observed_matches": int(row.observed_matches),
                "observed_pick_share": float(row.observed_pick_share),
                "source": str(row.source),
                "rank_band": str(row.rank_band),
            }
        return lookup

    def _primary_position_for_hero(self, hero_id: int, rank_band: str) -> dict[str, Any] | None:
        hero_id = int(hero_id)
        position = self._primary_position_lookup.get((str(rank_band), hero_id))
        if position is not None:
            return position
        if rank_band != "all":
            return self._primary_position_lookup.get(("all", hero_id))
        return None

    def _candidate_position_available(self, hero_id: int, rank_band: str, occupied_positions: set[str]) -> bool:
        position = self._primary_position_for_hero(hero_id, rank_band)
        if position is None:
            return False
        lane_style = str(position.get("lane_style", "unknown"))
        return lane_style in POSITION_STYLES and lane_style not in occupied_positions

    def _position_evidence_for_hero(self, hero_id: int, rank_band: str, lane_style: str) -> dict[str, Any] | None:
        if "lane_style" not in self.lane_style_tags.columns:
            return None
        rows = self.lane_style_tags[
            (self.lane_style_tags["hero_id"].astype(int) == int(hero_id))
            & (self.lane_style_tags["lane_style"].astype(str) == str(lane_style))
        ].copy()
        if rows.empty:
            return None
        if "rank_band" in rows.columns:
            requested = rows[rows["rank_band"].astype(str) == str(rank_band)].copy()
            fallback = rows[rows["rank_band"].astype(str) == "all"].copy()
            rows = requested if not requested.empty else fallback
        if rows.empty:
            return None
        for column in ["observed_matches", "observed_pick_share", "fit_score"]:
            if column not in rows.columns:
                rows[column] = 0.0
            rows[column] = pd.to_numeric(rows[column], errors="coerce").fillna(0.0)
        row = rows.sort_values(["observed_matches", "observed_pick_share", "fit_score"], ascending=False).iloc[0]
        rank_value = row.get("rank_band", rank_band) if hasattr(row, "get") else rank_band
        return {
            "observed_matches": int(row.get("observed_matches", 0)),
            "observed_pick_share": float(row.get("observed_pick_share", 0.0)),
            "source": str(row.get("source", "assigned_position")),
            "rank_band": str(rank_value),
        }

    def _team_comp_summary(
        self,
        hero_ids: tuple[int, ...],
        rank_band: str,
        *,
        feature_lookup: dict[int, dict[str, float]],
        ally_scale: float,
        score_center: float,
        score_spread: float,
        team_synergy_weight: float,
        team_strength_weight: float,
        team_trend_weight: float,
        team_lane_weight: float,
        candidate_hero_id: int | None = None,
        candidate_lane_style: str | None = None,
        candidate_strength_component: float | None = None,
        candidate_trend_component: float | None = None,
        candidate_lane_component: float = 0.0,
        assigned_positions: dict[int, str] | None = None,
    ) -> dict[str, Any]:
        assigned_positions = assigned_positions or {}
        lineup: list[int] = []
        for hero_id in hero_ids:
            normalized = int(hero_id)
            if normalized in self.hero_lookup and normalized not in lineup:
                lineup.append(normalized)

        strength_components: list[float] = []
        trend_components: list[float] = []
        hero_observations = 0.0
        for hero_id in lineup:
            features = feature_lookup.get(hero_id)
            if features is None:
                continue
            if candidate_hero_id == hero_id and candidate_strength_component is not None:
                strength_components.append(float(candidate_strength_component))
            else:
                strength_components.append(float(features["strength_component"]))
            if candidate_hero_id == hero_id and candidate_trend_component is not None:
                trend_components.append(float(candidate_trend_component))
            else:
                trend_components.append(float(features["trend_component"]))
            hero_observations += float(features["hero_observations"])

        total_pairs = 0
        supported_pairs = 0
        rank_band_pairs = 0
        all_rank_fallback_pairs = 0
        pair_observations = 0
        weighted_pair_delta = 0.0
        for hero_id_1, hero_id_2 in combinations(lineup, 2):
            total_pairs += 1
            low, high = sorted((int(hero_id_1), int(hero_id_2)))
            pair = self._supported_pair(rank_band, low, high)
            pair_source = rank_band
            if pair is None and rank_band != "all":
                pair = self._supported_pair("all", low, high, minimum_support=self.all_band_pair_minimum_support)
                pair_source = "all"
            if pair is None:
                continue
            support = max(1, int(pair["pair_matches"]))
            supported_pairs += 1
            if pair_source == rank_band:
                rank_band_pairs += 1
            else:
                all_rank_fallback_pairs += 1
            pair_observations += support
            weighted_pair_delta += float(pair["synergy_delta_pp"]) * support

        primary_positions: list[dict[str, Any]] = []
        position_counts: dict[str, int] = {}
        unknown_positions = 0
        for hero_id in lineup:
            assigned_lane_style = None
            if candidate_hero_id == hero_id and candidate_lane_style in POSITION_STYLES:
                assigned_lane_style = candidate_lane_style
            elif assigned_positions.get(hero_id) in POSITION_STYLES:
                assigned_lane_style = assigned_positions[hero_id]

            if assigned_lane_style is not None:
                evidence = self._position_evidence_for_hero(hero_id, rank_band, assigned_lane_style) or {}
                position_counts[assigned_lane_style] = position_counts.get(assigned_lane_style, 0) + 1
                primary_positions.append(
                    {
                        "hero_id": int(hero_id),
                        "hero_name": self.hero_lookup.get(int(hero_id), str(hero_id)),
                        "lane_style": assigned_lane_style,
                        "label": self.lane_style_labels.get(
                            assigned_lane_style,
                            assigned_lane_style.replace("_", " "),
                        ),
                        "observed_matches": int(evidence.get("observed_matches", 0)),
                        "observed_pick_share": round(float(evidence.get("observed_pick_share", 0.0)), 4),
                        "source": str(evidence.get("source", "assigned_position")),
                        "rank_band": str(evidence.get("rank_band", rank_band)),
                    }
                )
                continue

            position = self._primary_position_for_hero(hero_id, rank_band)
            if position is None:
                unknown_positions += 1
                primary_positions.append(
                    {
                        "hero_id": int(hero_id),
                        "hero_name": self.hero_lookup.get(int(hero_id), str(hero_id)),
                        "lane_style": "unknown",
                        "label": "Unknown",
                        "observed_matches": 0,
                        "observed_pick_share": 0.0,
                        "source": "not_available",
                        "rank_band": str(rank_band),
                    }
                )
                continue
            lane_style = str(position["lane_style"])
            position_counts[lane_style] = position_counts.get(lane_style, 0) + 1
            primary_positions.append(
                {
                    "hero_id": int(hero_id),
                    "hero_name": self.hero_lookup.get(int(hero_id), str(hero_id)),
                    "lane_style": lane_style,
                    "label": str(position["label"]),
                    "observed_matches": int(position["observed_matches"]),
                    "observed_pick_share": round(float(position["observed_pick_share"]), 4),
                    "source": str(position["source"]),
                    "rank_band": str(position["rank_band"]),
                }
            )
        duplicate_positions = sum(max(0, count - 1) for count in position_counts.values())
        duplicate_penalty = float(self.model_config.get("team_position_duplicate_penalty", 0.025))
        max_position_penalty = float(self.model_config.get("team_position_max_penalty", 0.10))
        position_penalty = min(max_position_penalty, duplicate_positions * duplicate_penalty)

        pair_coverage = supported_pairs / total_pairs if total_pairs else 0.0
        synergy_delta_pp = weighted_pair_delta / pair_observations if pair_observations else 0.0
        coverage_adjusted_synergy_pp = synergy_delta_pp * pair_coverage
        synergy_component = float(np.clip(coverage_adjusted_synergy_pp, -ally_scale, ally_scale) / ally_scale)
        strength_component = float(np.mean(strength_components)) if strength_components else 0.0
        trend_component = float(np.mean(trend_components)) if trend_components else 0.0
        lane_component = float(candidate_lane_component or 0.0)
        raw_score = (
            team_synergy_weight * synergy_component
            + team_strength_weight * strength_component
            + team_trend_weight * trend_component
            + team_lane_weight * lane_component
        )
        pre_balance_score = float(np.clip(score_center + score_spread * raw_score, 0.0, 1.0))
        score = float(np.clip(pre_balance_score - position_penalty, 0.0, 1.0))
        avg_pair_support = pair_observations / supported_pairs if supported_pairs else 0.0
        confidence = "high" if avg_pair_support >= 100 else "medium" if avg_pair_support >= 40 else "low"
        if not supported_pairs:
            confidence = "none"
        if len(lineup) < 2:
            balance_label = "incomplete"
        elif unknown_positions == len(lineup):
            balance_label = "unknown"
        elif duplicate_positions == 0:
            balance_label = "balanced"
        elif duplicate_positions <= 1:
            balance_label = "minor overlap"
        elif duplicate_positions <= 2:
            balance_label = "stacked positions"
        else:
            balance_label = "heavily stacked positions"

        team_dynamics = self._team_dynamics_labels(
            lineup=lineup,
            rank_band=rank_band,
            primary_positions=primary_positions,
            position_counts=position_counts,
            strength_components=strength_components,
            feature_lookup=feature_lookup,
            supported_pairs=supported_pairs,
            total_pairs=total_pairs,
            rank_band_pairs=rank_band_pairs,
            all_rank_fallback_pairs=all_rank_fallback_pairs,
            synergy_delta_pp=synergy_delta_pp,
            coverage_adjusted_synergy_pp=coverage_adjusted_synergy_pp,
            duplicate_positions=duplicate_positions,
            unknown_positions=unknown_positions,
        )

        return {
            "team_comp_score": round(score, 4),
            "team_comp_pre_balance_score": round(pre_balance_score, 4),
            "team_comp_hero_count": len(lineup),
            "team_comp_rank_band": str(rank_band),
            "team_comp_strength_component": round(strength_component, 4),
            "team_comp_trend_component": round(trend_component, 4),
            "team_comp_synergy_delta_pp": round(synergy_delta_pp, 2),
            "team_comp_coverage_adjusted_synergy_pp": round(coverage_adjusted_synergy_pp, 2),
            "team_comp_supported_pairs": supported_pairs,
            "team_comp_total_pairs": total_pairs,
            "team_comp_rank_band_pairs": rank_band_pairs,
            "team_comp_all_rank_fallback_pairs": all_rank_fallback_pairs,
            "team_comp_pair_coverage": round(pair_coverage, 3),
            "team_comp_pair_observations": int(pair_observations),
            "team_comp_hero_observations": int(hero_observations),
            "team_comp_confidence": confidence,
            "team_comp_primary_positions": primary_positions,
            "team_comp_position_counts": position_counts,
            "team_comp_unknown_positions": unknown_positions,
            "team_comp_duplicate_positions": duplicate_positions,
            "team_comp_position_penalty": round(position_penalty, 4),
            "team_comp_balance_label": balance_label,
            "team_dynamics": team_dynamics,
            "team_shape_label": team_dynamics["team_shape"],
            "strongest_lane_label": team_dynamics["strongest_lane"],
            "farm_profile_label": team_dynamics["farm_profile"],
            "team_risk_label": team_dynamics["risk"],
        }

    def _team_dynamics_labels(
        self,
        *,
        lineup: list[int],
        rank_band: str,
        primary_positions: list[dict[str, Any]],
        position_counts: dict[str, int],
        strength_components: list[float],
        feature_lookup: dict[int, dict[str, float]],
        supported_pairs: int,
        total_pairs: int,
        rank_band_pairs: int,
        all_rank_fallback_pairs: int,
        synergy_delta_pp: float,
        coverage_adjusted_synergy_pp: float,
        duplicate_positions: int,
        unknown_positions: int,
    ) -> dict[str, str]:
        pair_coverage = supported_pairs / total_pairs if total_pairs else 0.0
        strength_array = np.asarray(strength_components, dtype=float) if strength_components else np.asarray([0.0])
        strength_spread = float(strength_array.max() - strength_array.mean())
        strength_std = float(strength_array.std())
        dynamics_config = self.model_config.get("team_dynamics_thresholds", {})
        cohesive_synergy_pp = float(dynamics_config.get("cohesive_synergy_pp", 4.85))
        low_synergy_pp = float(dynamics_config.get("low_synergy_pp", -0.25))
        star_strength_spread = float(dynamics_config.get("star_strength_spread", 0.30))
        star_strength_std = float(dynamics_config.get("star_strength_std", 0.20))
        star_low_synergy_strength_spread = float(dynamics_config.get("star_low_synergy_strength_spread", 0.25))
        star_synergy_ceiling_pp = float(dynamics_config.get("star_synergy_ceiling_pp", 4.0))
        rank_shift_pp = self._rank_specific_pair_shift_pp(lineup, rank_band)
        rank_shift_threshold_pp = float(dynamics_config.get("rank_shift_threshold_pp", 1.25))

        star_strength_profile = strength_spread >= star_strength_spread and strength_std >= star_strength_std

        if supported_pairs >= 5 and pair_coverage >= 0.50 and coverage_adjusted_synergy_pp <= low_synergy_pp:
            team_shape = "Low synergy"
        elif (
            supported_pairs >= min(8, total_pairs)
            and pair_coverage >= 0.85
            and coverage_adjusted_synergy_pp >= cohesive_synergy_pp
            and not star_strength_profile
        ):
            team_shape = "Cohesive"
        elif star_strength_profile or (
            strength_spread >= star_low_synergy_strength_spread
            and coverage_adjusted_synergy_pp < star_synergy_ceiling_pp
        ):
            team_shape = "Star-driven"
        else:
            team_shape = "Balanced"

        strongest_lane = self._strongest_lane_label(primary_positions, feature_lookup, rank_band)
        farm_profile = self._farm_profile_label(primary_positions, position_counts, rank_band, duplicate_positions)

        fallback_share = all_rank_fallback_pairs / supported_pairs if supported_pairs else 0.0
        rank_pair_share = rank_band_pairs / supported_pairs if supported_pairs else 0.0
        thin_rank_evidence = pair_coverage < 0.85 or fallback_share >= 0.25 or rank_pair_share <= 0.55
        if farm_profile in {"Farm hungry", "Greedy"} or duplicate_positions > 0 or unknown_positions > 0:
            risk = "Role stress"
        elif team_shape == "Low synergy" or (team_shape == "Star-driven" and coverage_adjusted_synergy_pp < star_synergy_ceiling_pp):
            risk = "Low synergy"
        elif rank_band != "all" and (thin_rank_evidence or rank_shift_pp >= rank_shift_threshold_pp):
            risk = "Rank-specific"
        else:
            risk = "Unclear"

        return {
            "team_shape": team_shape,
            "strongest_lane": strongest_lane,
            "farm_profile": farm_profile,
            "risk": risk,
        }

    def _strongest_lane_label(
        self,
        primary_positions: list[dict[str, Any]],
        feature_lookup: dict[int, dict[str, float]],
        rank_band: str,
    ) -> str:
        by_position: dict[str, int] = {}
        for item in primary_positions:
            lane_style = str(item.get("lane_style", "unknown"))
            if lane_style in POSITION_STYLES and lane_style not in by_position:
                by_position[lane_style] = int(item["hero_id"])

        hero_scale = float(self.model_config.get("component_scales", {}).get("hero_strength_pp", 8.0))

        def hero_strength_pp(hero_id: int) -> float:
            return float(feature_lookup.get(int(hero_id), {}).get("strength_component", 0.0)) * hero_scale

        def pair_delta_pp(hero_id_1: int, hero_id_2: int) -> float:
            low, high = sorted((int(hero_id_1), int(hero_id_2)))
            pair = self._supported_pair(rank_band, low, high)
            if pair is None and rank_band != "all":
                pair = self._supported_pair("all", low, high, minimum_support=self.all_band_pair_minimum_support)
            return 0.0 if pair is None else float(pair["synergy_delta_pp"])

        scores: dict[str, float] = {}
        if "position_1" in by_position and "position_5" in by_position:
            safe_heroes = [by_position["position_1"], by_position["position_5"]]
            scores["Safe lane"] = float(np.mean([hero_strength_pp(hero_id) for hero_id in safe_heroes])) + 0.5 * pair_delta_pp(
                safe_heroes[0], safe_heroes[1]
            )
        if "position_3" in by_position and "position_4" in by_position:
            off_heroes = [by_position["position_3"], by_position["position_4"]]
            scores["Off lane"] = float(np.mean([hero_strength_pp(hero_id) for hero_id in off_heroes])) + 0.5 * pair_delta_pp(
                off_heroes[0], off_heroes[1]
            )
        if "position_2" in by_position:
            scores["Mid-led"] = hero_strength_pp(by_position["position_2"])

        if len(scores) < 2:
            return next(iter(scores), "Even lanes")
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if ordered[0][1] - ordered[1][1] < 0.75:
            return "Even lanes"
        return ordered[0][0]

    def _farm_profile_label(
        self,
        primary_positions: list[dict[str, Any]],
        position_counts: dict[str, int],
        rank_band: str,
        duplicate_positions: int,
    ) -> str:
        core_slots = sum(position_counts.get(position, 0) for position in ("position_1", "position_2", "position_3"))
        support_slots = sum(position_counts.get(position, 0) for position in ("position_4", "position_5"))
        core_duplicate_positions = sum(
            max(0, position_counts.get(position, 0) - 1) for position in ("position_1", "position_2", "position_3")
        )
        support_flex_stress = 0
        for item in primary_positions:
            assigned_style = str(item.get("lane_style", "unknown"))
            if assigned_style not in {"position_4", "position_5"}:
                continue
            pick_share = float(item.get("observed_pick_share", 0.0))
            natural = self._primary_position_for_hero(int(item["hero_id"]), rank_band)
            natural_style = str(natural.get("lane_style", "unknown")) if natural else "unknown"
            if natural_style in {"position_1", "position_2", "position_3"} or pick_share < 0.10:
                support_flex_stress += 1

        if core_duplicate_positions >= 2 or core_slots >= 4 or support_flex_stress >= 2:
            return "Greedy"
        if core_duplicate_positions == 1 or support_flex_stress == 1:
            return "Farm hungry"
        if core_slots <= 2 and support_slots >= 3:
            return "Low greed"
        return "Balanced farm"

    def _rank_specific_pair_shift_pp(self, lineup: list[int], rank_band: str) -> float:
        if rank_band == "all" or len(lineup) < 2:
            return 0.0

        weighted_shift = 0.0
        total_support = 0
        for hero_id_1, hero_id_2 in combinations(lineup, 2):
            low, high = sorted((int(hero_id_1), int(hero_id_2)))
            rank_pair = self._supported_pair(rank_band, low, high)
            all_pair = self._supported_pair("all", low, high, minimum_support=self.all_band_pair_minimum_support)
            if rank_pair is None or all_pair is None:
                continue
            support = max(1, int(rank_pair["pair_matches"]))
            shift = abs(float(rank_pair["synergy_delta_pp"]) - float(all_pair["synergy_delta_pp"]))
            weighted_shift += shift * support
            total_support += support
        return weighted_shift / total_support if total_support else 0.0

    def _position_fit_penalty(self, heroes: pd.DataFrame, lane_style: str) -> pd.Series:
        position_styles = {"position_1", "position_2", "position_3", "position_4", "position_5"}
        observed_rows = int(self.model_config.get("observed_position_rows", 0))
        if lane_style not in position_styles or observed_rows <= 0:
            return pd.Series(0.0, index=heroes.index)

        min_support = float(self.model_config.get("observed_position_min_support", 30))
        min_pick_share = float(self.model_config.get("observed_position_min_pick_share", 0.10))
        max_penalty = float(self.model_config.get("observed_position_max_penalty", 0.065))
        support = pd.to_numeric(heroes["observed_matches"], errors="coerce").fillna(0.0)
        pick_share = pd.to_numeric(heroes["observed_pick_share"], errors="coerce").fillna(0.0)
        support_gap = ((min_support - support) / min_support).clip(0.0, 1.0)
        share_gap = ((min_pick_share - pick_share) / min_pick_share).clip(0.0, 1.0)
        return max_penalty * (0.55 * support_gap + 0.45 * share_gap)

    def _position_support_weight(self, heroes: pd.DataFrame, lane_style: str) -> pd.Series:
        position_styles = {"position_1", "position_2", "position_3", "position_4", "position_5"}
        observed_rows = int(self.model_config.get("observed_position_rows", 0))
        if lane_style not in position_styles or observed_rows <= 0:
            return pd.Series(0.0, index=heroes.index)
        min_support = float(self.model_config.get("observed_position_min_support", 30))
        support = pd.to_numeric(heroes["observed_matches"], errors="coerce").fillna(0.0)
        return (support / (support + min_support)).clip(0.0, 1.0)

    def _position_stat_eligible(self, heroes: pd.DataFrame, lane_style: str) -> pd.Series:
        position_styles = {"position_1", "position_2", "position_3", "position_4", "position_5"}
        observed_rows = int(self.model_config.get("observed_position_rows", 0))
        if lane_style not in position_styles or observed_rows <= 0:
            return pd.Series(False, index=heroes.index)
        min_support = float(self.model_config.get("observed_position_min_support", 30))
        fdr_alpha = float(self.model_config.get("observed_position_fdr_alpha", 0.05))
        support = pd.to_numeric(heroes["observed_matches"], errors="coerce").fillna(0.0)
        q_value = pd.to_numeric(heroes["observed_position_bh_fdr_p_value"], errors="coerce").fillna(1.0)
        ci_low = pd.to_numeric(heroes["observed_position_ci_low"], errors="coerce").fillna(0.0)
        baseline = pd.to_numeric(heroes["observed_style_baseline_win_rate"], errors="coerce").fillna(
            heroes["effective_baseline_win_rate"]
        )
        signal = heroes["observed_position_signal"].fillna("not_observed").astype(str)
        return (
            (support >= min_support)
            & (q_value < fdr_alpha)
            & (ci_low > baseline)
            & (signal == "position_adjusted_significant")
        )

    def _position_stat_penalty(self, heroes: pd.DataFrame, lane_style: str) -> pd.Series:
        position_styles = {"position_1", "position_2", "position_3", "position_4", "position_5"}
        observed_rows = int(self.model_config.get("observed_position_rows", 0))
        if lane_style not in position_styles or observed_rows <= 0:
            return pd.Series(0.0, index=heroes.index)
        if not bool(heroes["position_stat_eligible"].any()):
            return pd.Series(0.0, index=heroes.index)
        pool_penalty = float(self.model_config.get("observed_position_non_significant_pool_penalty", 0.08))
        return pd.Series(
            np.where(heroes["position_stat_eligible"], 0.0, pool_penalty),
            index=heroes.index,
            dtype=float,
        )

    def _average_ally_synergy_stats(self, candidate_id: int, allies: tuple[int, ...], rank_band: str) -> dict[str, Any]:
        if not allies:
            return {
                "ally_synergy_delta_pp": 0.0,
                "ally_synergy_matches": 0,
                "ally_synergy_pairs": 0,
                "ally_synergy_confidence": "none",
            }
        weighted_delta = 0.0
        total_support = 0
        used_pairs = 0
        for ally_id in allies:
            low, high = sorted((int(candidate_id), int(ally_id)))
            pair = self._supported_pair(rank_band, low, high)
            if pair is None and rank_band != "all":
                pair = self._supported_pair("all", low, high, minimum_support=self.all_band_pair_minimum_support)
            if pair is None:
                continue
            support = max(1, int(pair["pair_matches"]))
            weighted_delta += float(pair["synergy_delta_pp"]) * support
            total_support += support
            used_pairs += 1
        if not used_pairs:
            return {
                "ally_synergy_delta_pp": 0.0,
                "ally_synergy_matches": 0,
                "ally_synergy_pairs": 0,
                "ally_synergy_confidence": "none",
            }
        avg_support = total_support / used_pairs
        confidence = "high" if avg_support >= 100 else "medium" if avg_support >= 40 else "low"
        return {
            "ally_synergy_delta_pp": weighted_delta / total_support,
            "ally_synergy_matches": total_support,
            "ally_synergy_pairs": used_pairs,
            "ally_synergy_confidence": confidence,
        }

    def _supported_pair(
        self,
        rank_band: str,
        hero_id_1: int,
        hero_id_2: int,
        *,
        minimum_support: int | None = None,
    ) -> dict[str, Any] | None:
        pair = self._pair_lookup.get((rank_band, hero_id_1, hero_id_2))
        if pair is None:
            return None
        threshold = self.minimum_pair_support if minimum_support is None else minimum_support
        if int(pair["pair_matches"]) < threshold:
            return None
        if not bool(pair["meets_minimum_support"]) and threshold <= self.minimum_pair_support:
            return None
        return pair

    def _format_recommendation(self, row: Any, lane_style: str) -> dict[str, Any]:
        why = []
        lane_label = self.lane_style_labels.get(lane_style, lane_style.replace("_", " "))
        rank_band = str(getattr(row, "rank_band", "all"))
        primary_position = self._primary_position_for_hero(int(row.hero_id), rank_band) or {}
        primary_position_style = str(primary_position.get("lane_style", "unknown"))
        primary_position_label = str(
            primary_position.get(
                "label",
                self.lane_style_labels.get(primary_position_style, primary_position_style.replace("_", " ")),
            )
        )
        if float(row.effective_smoothed_win_rate) >= float(row.effective_baseline_win_rate):
            why.append("above-baseline Turbo win rate")
        if float(row.effective_trend_pp) > 0.25:
            why.append("positive recent trend")
        lane_source = str(row.lane_style_source)
        lane_style_observed = lane_source.startswith("observed")
        if bool(row.position_stat_eligible):
            why.append(f"adjusted-significant {lane_label.lower()} evidence")
        elif lane_style != "flex" and not lane_style_observed and float(row.fit_score) >= 0.60:
            why.append("metadata position hint")
        if float(row.ally_synergy_delta_pp) > 0.25:
            why.append("positive ally synergy with selected heroes")
        if not why:
            why.append("solid supported fallback pick")

        return {
            "hero_id": int(row.hero_id),
            "hero_name": str(row.hero_name),
            "score": round(float(row.score), 4),
            "rank_win_rate": round(float(row.win_rate), 4),
            "rank_smoothed_win_rate": round(float(row.effective_smoothed_win_rate), 4),
            "recommendation_win_rate": round(float(row.recommendation_win_rate), 4),
            "recommendation_win_rate_source": str(row.recommendation_win_rate_source),
            "estimated_win_rate": round(float(row.estimated_win_rate), 4),
            "matches": int(row.matches),
            "trend_pp": round(float(row.effective_trend_pp), 2),
            "confidence": str(row.confidence),
            "win_rate_ci_low": None if pd.isna(row.win_rate_ci_low) else round(float(row.win_rate_ci_low), 4),
            "win_rate_ci_high": None if pd.isna(row.win_rate_ci_high) else round(float(row.win_rate_ci_high), 4),
            "p_value_vs_baseline": None if pd.isna(row.p_value_vs_baseline) else round(float(row.p_value_vs_baseline), 6),
            "p_value_bonferroni_rank_band": None
            if pd.isna(row.p_value_bonferroni_rank_band)
            else round(float(row.p_value_bonferroni_rank_band), 6),
            "statistical_signal": str(row.statistical_signal),
            "lane_style_fit": round(float(row.fit_score), 2),
            "lane_style_source": lane_source,
            "lane_style_observed": lane_style_observed,
            "lane_style_label": lane_label,
            "lane_style_confidence": str(row.lane_style_confidence),
            "primary_position_style": primary_position_style,
            "primary_position_label": primary_position_label,
            "primary_position_observed_matches": int(primary_position.get("observed_matches", 0)),
            "primary_position_pick_share": round(float(primary_position.get("observed_pick_share", 0.0)), 4),
            "primary_position_source": str(primary_position.get("source", "not_available")),
            "primary_position_rank_band": str(primary_position.get("rank_band", rank_band)),
            "observed_position_matches": int(row.observed_matches),
            "observed_position_win_rate": None
            if pd.isna(row.observed_win_rate)
            else round(float(row.observed_win_rate), 4),
            "observed_position_smoothed_win_rate": None
            if pd.isna(row.observed_smoothed_win_rate)
            else round(float(row.observed_smoothed_win_rate), 4),
            "observed_position_pick_share": round(float(row.observed_pick_share), 4),
            "position_fit_penalty": round(float(row.position_fit_penalty), 4),
            "position_stat_penalty": round(float(row.position_stat_penalty), 4),
            "position_strength_delta_pp": None
            if pd.isna(row.position_strength_delta_pp)
            else round(float(row.position_strength_delta_pp), 2),
            "position_lcb_delta_pp": None
            if pd.isna(row.observed_position_lcb_delta_pp)
            else round(float(row.observed_position_lcb_delta_pp), 2),
            "position_ci_low": None
            if pd.isna(row.observed_position_ci_low)
            else round(float(row.observed_position_ci_low), 4),
            "position_ci_high": None
            if pd.isna(row.observed_position_ci_high)
            else round(float(row.observed_position_ci_high), 4),
            "position_p_value": None
            if pd.isna(row.observed_position_p_value)
            else round(float(row.observed_position_p_value), 6),
            "position_q_value": None
            if pd.isna(row.observed_position_bh_fdr_p_value)
            else round(float(row.observed_position_bh_fdr_p_value), 6),
            "position_bonferroni_p_value": None
            if pd.isna(row.observed_position_bonferroni_p_value)
            else round(float(row.observed_position_bonferroni_p_value), 6),
            "position_stat_signal": str(row.observed_position_signal),
            "position_stat_eligible": bool(row.position_stat_eligible),
            "position_support_weight": round(float(row.position_support_weight), 3),
            "position_estimate_weight": round(float(row.position_estimate_weight), 3),
            "ally_synergy_delta_pp": round(float(row.ally_synergy_delta_pp), 2),
            "ally_synergy_matches": int(row.ally_synergy_matches),
            "ally_synergy_pairs": int(row.ally_synergy_pairs),
            "ally_synergy_coverage": round(float(row.ally_synergy_coverage), 3),
            "ally_synergy_confidence": str(row.ally_synergy_confidence),
            "team_synergy_sort_delta_pp": round(float(row.team_synergy_sort_delta_pp), 2),
            "team_context_score": round(float(row.team_context_score), 4),
            "team_comp_score": round(float(row.team_comp_score), 4),
            "team_comp_score_delta": round(float(row.team_comp_score_delta), 4),
            "team_comp_pre_balance_score": round(float(row.team_comp_pre_balance_score), 4),
            "team_comp_hero_count": int(row.team_comp_hero_count),
            "team_comp_rank_band": str(row.team_comp_rank_band),
            "team_comp_synergy_delta_pp": round(float(row.team_comp_synergy_delta_pp), 2),
            "team_comp_coverage_adjusted_synergy_pp": round(
                float(row.team_comp_coverage_adjusted_synergy_pp), 2
            ),
            "team_comp_supported_pairs": int(row.team_comp_supported_pairs),
            "team_comp_total_pairs": int(row.team_comp_total_pairs),
            "team_comp_rank_band_pairs": int(row.team_comp_rank_band_pairs),
            "team_comp_all_rank_fallback_pairs": int(row.team_comp_all_rank_fallback_pairs),
            "team_comp_pair_coverage": round(float(row.team_comp_pair_coverage), 3),
            "team_comp_pair_observations": int(row.team_comp_pair_observations),
            "team_comp_hero_observations": int(row.team_comp_hero_observations),
            "team_comp_confidence": str(row.team_comp_confidence),
            "team_comp_primary_positions": row.team_comp_primary_positions,
            "team_comp_position_counts": row.team_comp_position_counts,
            "team_comp_unknown_positions": int(row.team_comp_unknown_positions),
            "team_comp_duplicate_positions": int(row.team_comp_duplicate_positions),
            "team_comp_position_penalty": round(float(row.team_comp_position_penalty), 4),
            "team_comp_balance_label": str(row.team_comp_balance_label),
            "rank_sample_weight": round(float(row.rank_sample_weight), 3),
            "why": why,
        }
