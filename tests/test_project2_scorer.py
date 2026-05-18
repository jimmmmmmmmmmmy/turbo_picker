from pathlib import Path

import pandas as pd

from project2.model.scorer import RecommendationEngine, RecommendationRequest


def test_recommendation_engine_returns_ranked_picks() -> None:
    engine = RecommendationEngine.from_artifact_dir(Path("project2/app/artifacts"))

    result = engine.recommend(
        RecommendationRequest(
            rank_band="legend_ancient",
            lane_style="position_2",
            ally_heroes=(),
            excluded_heroes=(76,),
            top_k=5,
        )
    )

    recommendations = result["recommendations"]
    assert result["model_name"] == "turbo_meta_picker_v1"
    assert 1 <= len(recommendations) <= 5
    assert recommendations[0]["hero_id"] != 76
    assert recommendations[0]["recommendation_win_rate"] >= recommendations[-1]["recommendation_win_rate"]
    assert {
        "hero_id",
        "hero_name",
        "score",
        "recommendation_win_rate",
        "estimated_win_rate",
        "matches",
    } <= set(recommendations[0])


def test_low_support_rank_pair_falls_back_to_all_band_pair() -> None:
    hero_meta = pd.DataFrame(
        [
            {
                "rank_band": rank_band,
                "hero_id": hero_id,
                "hero_name": f"Hero {hero_id}",
                "matches": matches,
                "wins": int(matches * win_rate),
                "win_rate": win_rate,
                "smoothed_win_rate": win_rate,
                "baseline_win_rate": 0.50,
                "recent_matches": matches,
                "recent_wins": int(matches * win_rate),
                "recent_smoothed_win_rate": win_rate,
                "trend_pp": 0.0,
                "shrunk_trend_pp": 0.0,
                "confidence": "high" if matches >= 500 else "low",
            }
            for rank_band, matches in [("all", 1000), ("divine_immortal", 8)]
            for hero_id, win_rate in [(1, 0.52), (2, 0.51), (3, 0.50)]
        ]
    )
    pair_synergy = pd.DataFrame(
        [
            {
                "rank_band": "divine_immortal",
                "hero_id_1": 1,
                "hero_name_1": "Hero 1",
                "hero_id_2": 2,
                "hero_name_2": "Hero 2",
                "pair_matches": 3,
                "pair_wins": 3,
                "pair_win_rate": 1.0,
                "smoothed_pair_win_rate": 0.55,
                "expected_pair_baseline": 0.50,
                "unshrunk_synergy_delta_pp": 5.0,
                "pair_support_weight": 0.03,
                "synergy_delta_pp": 5.0,
                "pair_confidence": "thin",
                "meets_minimum_support": False,
            },
            {
                "rank_band": "all",
                "hero_id_1": 1,
                "hero_name_1": "Hero 1",
                "hero_id_2": 2,
                "hero_name_2": "Hero 2",
                "pair_matches": 80,
                "pair_wins": 44,
                "pair_win_rate": 0.55,
                "smoothed_pair_win_rate": 0.53,
                "expected_pair_baseline": 0.50,
                "unshrunk_synergy_delta_pp": 3.0,
                "pair_support_weight": 0.44,
                "synergy_delta_pp": 1.25,
                "pair_confidence": "medium",
                "meets_minimum_support": True,
            },
        ]
    )
    lane_style_tags = pd.DataFrame(
        [
            {"hero_id": hero_id, "hero_name": f"Hero {hero_id}", "lane_style": "flex", "fit_score": 0.60, "source": "test"}
            for hero_id in [1, 2, 3]
        ]
    )
    engine = RecommendationEngine(
        hero_meta=hero_meta,
        pair_synergy=pair_synergy,
        lane_style_tags=lane_style_tags,
        hero_lookup={1: "Hero 1", 2: "Hero 2", 3: "Hero 3"},
        model_config={
            "model_name": "turbo_meta_picker_v1",
            "minimum_pair_support": 15,
            "all_band_pair_minimum_support": 30,
            "weights": {"hero_strength": 0.55, "recent_trend": 0.10, "lane_style_fit": 0.20, "ally_synergy": 0.15},
        },
    )

    result = engine.recommend(
        RecommendationRequest(rank_band="divine_immortal", lane_style="flex", ally_heroes=(2,), top_k=2)
    )

    hero_1 = next(rec for rec in result["recommendations"] if rec["hero_id"] == 1)
    assert hero_1["ally_synergy_delta_pp"] == 1.25
    assert hero_1["ally_synergy_confidence"] == "medium"


def test_team_context_sorts_by_ally_adjusted_estimate() -> None:
    hero_meta = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": name,
                "matches": 1000,
                "wins": int(1000 * win_rate),
                "win_rate": win_rate,
                "smoothed_win_rate": win_rate,
                "baseline_win_rate": 0.50,
                "recent_matches": 1000,
                "recent_wins": int(1000 * win_rate),
                "recent_smoothed_win_rate": win_rate,
                "trend_pp": 0.0,
                "shrunk_trend_pp": 0.0,
                "confidence": "high",
            }
            for hero_id, name, win_rate in [
                (1, "Solo Strong", 0.550),
                (2, "Ally Fit", 0.540),
                (3, "Existing Ally", 0.500),
                (4, "Mild Fit", 0.530),
            ]
        ]
    )
    pair_synergy = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id_1": 2,
                "hero_name_1": "Ally Fit",
                "hero_id_2": 3,
                "hero_name_2": "Existing Ally",
                "pair_matches": 200,
                "pair_wins": 120,
                "pair_win_rate": 0.60,
                "smoothed_pair_win_rate": 0.58,
                "expected_pair_baseline": 0.50,
                "unshrunk_synergy_delta_pp": 8.0,
                "pair_support_weight": 0.80,
                "synergy_delta_pp": 10.0,
                "pair_confidence": "high",
                "meets_minimum_support": True,
            },
            {
                "rank_band": "all",
                "hero_id_1": 3,
                "hero_name_1": "Existing Ally",
                "hero_id_2": 4,
                "hero_name_2": "Mild Fit",
                "pair_matches": 120,
                "pair_wins": 66,
                "pair_win_rate": 0.55,
                "smoothed_pair_win_rate": 0.54,
                "expected_pair_baseline": 0.50,
                "unshrunk_synergy_delta_pp": 4.0,
                "pair_support_weight": 0.55,
                "synergy_delta_pp": 2.0,
                "pair_confidence": "high",
                "meets_minimum_support": True,
            },
        ]
    )
    lane_style_tags = pd.DataFrame(
        [
            {"hero_id": hero_id, "hero_name": name, "lane_style": "flex", "fit_score": 0.50, "source": "test"}
            for hero_id, name in [(1, "Solo Strong"), (2, "Ally Fit"), (3, "Existing Ally"), (4, "Mild Fit")]
        ]
    )
    engine = RecommendationEngine(
        hero_meta=hero_meta,
        pair_synergy=pair_synergy,
        lane_style_tags=lane_style_tags,
        hero_lookup={1: "Solo Strong", 2: "Ally Fit", 3: "Existing Ally", 4: "Mild Fit"},
        model_config={
            "model_name": "turbo_meta_picker_v1",
            "minimum_pair_support": 15,
            "weights": {"hero_strength": 0.55, "recent_trend": 0.10, "lane_style_fit": 0.20, "ally_synergy": 0.15},
        },
    )

    result = engine.recommend(RecommendationRequest(rank_band="all", lane_style="flex", ally_heroes=(3,), top_k=2))

    assert result["request"]["sort_metric"] == "team_comp_score"
    assert result["request"]["team_positive_pool"] is True
    assert result["request"]["max_team_heroes"] == 5
    assert result["recommendations"][0]["hero_name"] == "Ally Fit"
    assert {rec["hero_name"] for rec in result["recommendations"]} == {"Ally Fit", "Mild Fit"}
    assert result["recommendations"][0]["team_comp_score"] > result["recommendations"][1]["team_comp_score"]
    assert result["recommendations"][0]["team_context_score"] > result["recommendations"][1]["team_context_score"]
    assert result["recommendations"][0]["ally_synergy_coverage"] == 1.0
    assert result["recommendations"][0]["team_comp_hero_count"] == 2
    assert result["recommendations"][0]["team_comp_supported_pairs"] == 1


def test_team_comp_score_uses_all_four_selected_slots_for_fifth_pick() -> None:
    hero_meta = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": f"Hero {hero_id}",
                "matches": 1000,
                "wins": 520,
                "win_rate": 0.52,
                "smoothed_win_rate": 0.52,
                "baseline_win_rate": 0.50,
                "recent_matches": 1000,
                "recent_wins": 520,
                "recent_smoothed_win_rate": 0.52,
                "trend_pp": 0.0,
                "shrunk_trend_pp": 0.0,
                "confidence": "high",
            }
            for hero_id in [1, 2, 3, 4, 5, 6]
        ]
    )
    pair_rows = []
    for ally_id in [1, 2, 3, 4]:
        low, high = sorted((ally_id, 5))
        pair_rows.append(
            {
                "rank_band": "all",
                "hero_id_1": low,
                "hero_name_1": f"Hero {low}",
                "hero_id_2": high,
                "hero_name_2": f"Hero {high}",
                "pair_matches": 100,
                "pair_wins": 58,
                "pair_win_rate": 0.58,
                "smoothed_pair_win_rate": 0.56,
                "expected_pair_baseline": 0.50,
                "unshrunk_synergy_delta_pp": 6.0,
                "pair_support_weight": 0.50,
                "synergy_delta_pp": 4.0,
                "pair_confidence": "high",
                "meets_minimum_support": True,
            }
        )
    lane_style_tags = pd.DataFrame(
        [
            {"hero_id": hero_id, "hero_name": f"Hero {hero_id}", "lane_style": "flex", "fit_score": 0.50, "source": "test"}
            for hero_id in [1, 2, 3, 4, 5, 6]
        ]
    )
    engine = RecommendationEngine(
        hero_meta=hero_meta,
        pair_synergy=pd.DataFrame(pair_rows),
        lane_style_tags=lane_style_tags,
        hero_lookup={hero_id: f"Hero {hero_id}" for hero_id in [1, 2, 3, 4, 5, 6]},
        model_config={"model_name": "turbo_meta_picker_v1", "minimum_pair_support": 15},
    )

    result = engine.recommend(RecommendationRequest(rank_band="all", lane_style="flex", ally_heroes=(1, 2, 3, 4), top_k=2))

    assert result["recommendations"][0]["hero_id"] == 5
    assert result["recommendations"][0]["team_comp_hero_count"] == 5
    assert result["recommendations"][0]["team_comp_total_pairs"] == 10
    assert result["recommendations"][0]["team_comp_supported_pairs"] == 4
    assert result["recommendations"][0]["team_comp_pair_observations"] == 400


def test_full_five_hero_team_returns_team_comp_summary_without_sixth_pick() -> None:
    engine = RecommendationEngine.from_artifact_dir(Path("project2/app/artifacts"))

    hero_ids = tuple(engine.hero_ids[:5])
    result = engine.recommend(RecommendationRequest(rank_band="all", lane_style="flex", ally_heroes=hero_ids, top_k=5))

    assert result["request"]["team_full"] is True
    assert result["team_comp"]["team_comp_hero_count"] == 5
    assert set(result["team_comp"]["team_dynamics"]) == {"team_shape", "strongest_lane", "farm_profile", "risk"}
    assert result["team_comp"]["team_shape_label"] in {"Cohesive", "Balanced", "Star-driven", "Low synergy"}
    assert result["team_comp"]["strongest_lane_label"] in {"Safe lane", "Off lane", "Mid-led", "Even lanes"}
    assert result["team_comp"]["farm_profile_label"] in {"Low greed", "Balanced farm", "Farm hungry", "Greedy"}
    assert result["team_comp"]["team_risk_label"] in {"Role stress", "Low synergy", "Rank-specific", "Unclear"}
    assert result["recommendations"] == []


def test_standard_one_through_five_farm_profile_is_balanced(monkeypatch) -> None:
    engine = RecommendationEngine.from_artifact_dir(Path("project2/app/artifacts"))
    hero_ids = engine.hero_ids[:5]
    natural_positions = {hero_id: f"position_{index}" for index, hero_id in enumerate(hero_ids, start=1)}
    monkeypatch.setattr(
        engine,
        "_primary_position_for_hero",
        lambda hero_id, rank_band: {"lane_style": natural_positions[int(hero_id)]},
    )
    primary_positions = [
        {"hero_id": hero_id, "lane_style": lane_style, "observed_pick_share": 0.50}
        for hero_id, lane_style in natural_positions.items()
    ]

    assert (
        engine._farm_profile_label(
            primary_positions,
            {f"position_{index}": 1 for index in range(1, 6)},
            "all",
            duplicate_positions=0,
        )
        == "Balanced farm"
    )


def test_support_heavy_farm_profile_is_low_greed(monkeypatch) -> None:
    engine = RecommendationEngine.from_artifact_dir(Path("project2/app/artifacts"))
    hero_ids = engine.hero_ids[:5]
    assigned_positions = ["position_1", "position_2", "position_4", "position_4", "position_5"]
    natural_positions = dict(zip(hero_ids, assigned_positions, strict=True))
    monkeypatch.setattr(
        engine,
        "_primary_position_for_hero",
        lambda hero_id, rank_band: {"lane_style": natural_positions[int(hero_id)]},
    )
    primary_positions = [
        {"hero_id": hero_id, "lane_style": lane_style, "observed_pick_share": 0.50}
        for hero_id, lane_style in natural_positions.items()
    ]

    assert (
        engine._farm_profile_label(
            primary_positions,
            {"position_1": 1, "position_2": 1, "position_4": 2, "position_5": 1},
            "all",
            duplicate_positions=1,
        )
        == "Low greed"
    )


def test_team_mode_excludes_already_occupied_primary_positions() -> None:
    hero_meta = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": f"Hero {hero_id}",
                "matches": 1000,
                "wins": int(1000 * win_rate),
                "win_rate": win_rate,
                "smoothed_win_rate": win_rate,
                "baseline_win_rate": 0.50,
                "recent_matches": 1000,
                "recent_wins": int(1000 * win_rate),
                "recent_smoothed_win_rate": win_rate,
                "trend_pp": 0.0,
                "shrunk_trend_pp": 0.0,
                "confidence": "high",
            }
            for hero_id, win_rate in [(1, 0.50), (2, 0.60), (3, 0.52), (4, 0.51)]
        ]
    )
    pair_synergy = pd.DataFrame(
        columns=[
            "rank_band",
            "hero_id_1",
            "hero_name_1",
            "hero_id_2",
            "hero_name_2",
            "pair_matches",
            "pair_wins",
            "pair_win_rate",
            "smoothed_pair_win_rate",
            "expected_pair_baseline",
            "unshrunk_synergy_delta_pp",
            "pair_support_weight",
            "synergy_delta_pp",
            "pair_confidence",
            "meets_minimum_support",
        ]
    )
    lane_style_tags = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": f"Hero {hero_id}",
                "lane_style": lane_style,
                "fit_score": 0.50,
                "source": "observed_position" if lane_style != "flex" else "test",
                "observed_matches": 100,
                "observed_pick_share": 0.50,
            }
            for hero_id, lane_style in [(1, "position_1"), (2, "position_1"), (3, "position_2"), (4, "position_3")]
        ]
        + [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": f"Hero {hero_id}",
                "lane_style": "flex",
                "fit_score": 0.50,
                "source": "test",
                "observed_matches": 0,
                "observed_pick_share": 0.0,
            }
            for hero_id in [1, 2, 3, 4]
        ]
    )
    engine = RecommendationEngine(
        hero_meta=hero_meta,
        pair_synergy=pair_synergy,
        lane_style_tags=lane_style_tags,
        hero_lookup={hero_id: f"Hero {hero_id}" for hero_id in [1, 2, 3, 4]},
        model_config={"model_name": "turbo_meta_picker_v1", "minimum_pair_support": 15},
    )

    result = engine.recommend(RecommendationRequest(rank_band="all", lane_style="flex", ally_heroes=(1,), top_k=3))

    assert result["request"]["team_occupied_positions"] == ["position_1"]
    assert {rec["hero_id"] for rec in result["recommendations"]} == {3, 4}
    assert all(rec["primary_position_style"] != "position_1" for rec in result["recommendations"])


def test_team_comp_score_penalizes_stacked_primary_positions() -> None:
    hero_meta = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": f"Hero {hero_id}",
                "matches": 1000,
                "wins": 520,
                "win_rate": 0.52,
                "smoothed_win_rate": 0.52,
                "baseline_win_rate": 0.50,
                "recent_matches": 1000,
                "recent_wins": 520,
                "recent_smoothed_win_rate": 0.52,
                "trend_pp": 0.0,
                "shrunk_trend_pp": 0.0,
                "confidence": "high",
            }
            for hero_id in [1, 2, 3, 4, 5]
        ]
    )
    pair_synergy = pd.DataFrame(
        columns=[
            "rank_band",
            "hero_id_1",
            "hero_name_1",
            "hero_id_2",
            "hero_name_2",
            "pair_matches",
            "pair_wins",
            "pair_win_rate",
            "smoothed_pair_win_rate",
            "expected_pair_baseline",
            "unshrunk_synergy_delta_pp",
            "pair_support_weight",
            "synergy_delta_pp",
            "pair_confidence",
            "meets_minimum_support",
        ]
    )
    lane_style_tags = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": f"Hero {hero_id}",
                "lane_style": "position_1",
                "fit_score": 0.75,
                "source": "observed_position",
                "observed_matches": 500,
                "observed_pick_share": 0.70,
            }
            for hero_id in [1, 2, 3, 4, 5]
        ]
    )
    engine = RecommendationEngine(
        hero_meta=hero_meta,
        pair_synergy=pair_synergy,
        lane_style_tags=lane_style_tags,
        hero_lookup={hero_id: f"Hero {hero_id}" for hero_id in [1, 2, 3, 4, 5]},
        model_config={
            "model_name": "turbo_meta_picker_v1",
            "minimum_pair_support": 15,
            "team_position_duplicate_penalty": 0.025,
        },
    )

    result = engine.recommend(RecommendationRequest(rank_band="all", lane_style="flex", ally_heroes=(1, 2, 3, 4, 5)))
    summary = result["team_comp"]

    assert summary["team_comp_position_counts"] == {"position_1": 5}
    assert summary["team_comp_duplicate_positions"] == 4
    assert summary["team_comp_balance_label"] == "heavily stacked positions"
    assert summary["team_comp_position_penalty"] == 0.1
    assert summary["team_comp_score"] < summary["team_comp_pre_balance_score"]


def test_observed_position_penalty_demotes_thin_lane_evidence() -> None:
    hero_meta = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": name,
                "matches": 500,
                "wins": wins,
                "win_rate": wins / 500,
                "smoothed_win_rate": wins / 500,
                "baseline_win_rate": 0.50,
                "recent_matches": 500,
                "recent_wins": wins,
                "recent_smoothed_win_rate": wins / 500,
                "trend_pp": 0.0,
                "shrunk_trend_pp": 0.0,
                "confidence": "high",
            }
            for hero_id, name, wins in [(1, "Global Strong", 300), (2, "Observed Mid", 270)]
        ]
    )
    pair_synergy = pd.DataFrame(
        columns=[
            "rank_band",
            "hero_id_1",
            "hero_name_1",
            "hero_id_2",
            "hero_name_2",
            "pair_matches",
            "pair_wins",
            "pair_win_rate",
            "smoothed_pair_win_rate",
            "expected_pair_baseline",
            "unshrunk_synergy_delta_pp",
            "pair_support_weight",
            "synergy_delta_pp",
            "pair_confidence",
            "meets_minimum_support",
        ]
    )
    lane_style_tags = pd.DataFrame(
        [
            {
                "hero_id": 1,
                "hero_name": "Global Strong",
                "lane_style": "position_2",
                "fit_score": 0.50,
                "source": "observed_position_thin",
                "observed_matches": 0,
                "observed_win_rate": None,
                "observed_smoothed_win_rate": None,
                "observed_style_baseline_win_rate": 0.50,
                "observed_pick_share": 0.0,
                "observed_position_ci_low": None,
                "observed_position_ci_high": None,
                "observed_position_p_value": None,
                "observed_position_bh_fdr_p_value": None,
                "observed_position_bonferroni_p_value": None,
                "observed_position_lcb_delta_pp": None,
                "observed_position_signal": "not_observed",
                "lane_style_confidence": "thin",
            },
            {
                "hero_id": 2,
                "hero_name": "Observed Mid",
                "lane_style": "position_2",
                "fit_score": 0.65,
                "source": "observed_position",
                "observed_matches": 120,
                "observed_win_rate": 0.55,
                "observed_smoothed_win_rate": 0.55,
                "observed_style_baseline_win_rate": 0.50,
                "observed_pick_share": 0.60,
                "observed_position_ci_low": 0.51,
                "observed_position_ci_high": 0.64,
                "observed_position_p_value": 0.004,
                "observed_position_bh_fdr_p_value": 0.02,
                "observed_position_bonferroni_p_value": 0.04,
                "observed_position_lcb_delta_pp": 1.0,
                "observed_position_signal": "position_adjusted_significant",
                "lane_style_confidence": "high",
            },
        ]
    )
    engine = RecommendationEngine(
        hero_meta=hero_meta,
        pair_synergy=pair_synergy,
        lane_style_tags=lane_style_tags,
        hero_lookup={1: "Global Strong", 2: "Observed Mid"},
        model_config={
            "model_name": "turbo_meta_picker_v1",
            "observed_position_rows": 1200,
            "observed_position_min_support": 30,
            "observed_position_max_penalty": 0.045,
            "weights": {"hero_strength": 0.65, "recent_trend": 0.10, "lane_style_fit": 0.05, "ally_synergy": 0.20},
        },
    )

    result = engine.recommend(RecommendationRequest(rank_band="all", lane_style="position_2", top_k=2))

    assert result["request"]["position_significant_pool"] is True
    assert len(result["recommendations"]) == 1
    assert result["recommendations"][0]["hero_name"] == "Observed Mid"
    assert result["recommendations"][0]["position_stat_eligible"] is True


def test_legacy_mid_request_aliases_to_position_2() -> None:
    engine = RecommendationEngine.from_artifact_dir(Path("project2/app/artifacts"))

    result = engine.recommend(RecommendationRequest(rank_band="legend_ancient", lane_style="mid", top_k=1))

    assert result["request"]["lane_style"] == "position_2"


def test_flex_recommendations_include_primary_position_label() -> None:
    engine = RecommendationEngine.from_artifact_dir(Path("project2/app/artifacts"))

    result = engine.recommend(RecommendationRequest(rank_band="all", lane_style="flex", top_k=1))
    recommendation = result["recommendations"][0]

    assert recommendation["lane_style_label"] == "Flex"
    assert recommendation["primary_position_style"].startswith("position_")
    assert recommendation["primary_position_label"] != "Flex"
    assert recommendation["primary_position_observed_matches"] > 0


def test_hero_search_filters_candidate_pool_before_ranking() -> None:
    engine = RecommendationEngine.from_artifact_dir(Path("project2/app/artifacts"))

    result = engine.recommend(RecommendationRequest(rank_band="all", lane_style="flex", hero_search="crystal", top_k=10))

    assert result["request"]["hero_search"] == "crystal"
    assert result["recommendations"]
    assert all("crystal" in recommendation["hero_name"].lower() for recommendation in result["recommendations"])


def test_assigned_ally_position_overrides_primary_position_for_team_context() -> None:
    hero_meta = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": name,
                "matches": 1000,
                "wins": int(1000 * win_rate),
                "win_rate": win_rate,
                "smoothed_win_rate": win_rate,
                "baseline_win_rate": 0.50,
                "recent_matches": 1000,
                "recent_wins": int(1000 * win_rate),
                "recent_smoothed_win_rate": win_rate,
                "trend_pp": 0.0,
                "shrunk_trend_pp": 0.0,
                "confidence": "high",
            }
            for hero_id, name, win_rate in [(1, "Flexible Core", 0.56), (2, "Other Mid", 0.52)]
        ]
    )
    pair_synergy = pd.DataFrame(
        columns=[
            "rank_band",
            "hero_id_1",
            "hero_name_1",
            "hero_id_2",
            "hero_name_2",
            "pair_matches",
            "pair_wins",
            "pair_win_rate",
            "smoothed_pair_win_rate",
            "expected_pair_baseline",
            "unshrunk_synergy_delta_pp",
            "pair_support_weight",
            "synergy_delta_pp",
            "pair_confidence",
            "meets_minimum_support",
        ]
    )
    lane_style_tags = pd.DataFrame(
        [
            {
                "rank_band": "all",
                "hero_id": 1,
                "hero_name": "Flexible Core",
                "lane_style": "position_3",
                "fit_score": 0.70,
                "source": "observed_position",
                "observed_matches": 500,
                "observed_pick_share": 0.55,
            },
            {
                "rank_band": "all",
                "hero_id": 1,
                "hero_name": "Flexible Core",
                "lane_style": "position_2",
                "fit_score": 0.65,
                "source": "observed_position",
                "observed_matches": 80,
                "observed_pick_share": 0.20,
            },
            {
                "rank_band": "all",
                "hero_id": 2,
                "hero_name": "Other Mid",
                "lane_style": "position_2",
                "fit_score": 0.65,
                "source": "observed_position",
                "observed_matches": 300,
                "observed_pick_share": 0.50,
            },
        ]
        + [
            {
                "rank_band": "all",
                "hero_id": hero_id,
                "hero_name": name,
                "lane_style": "flex",
                "fit_score": 0.50,
                "source": "test",
                "observed_matches": 0,
                "observed_pick_share": 0.0,
            }
            for hero_id, name in [(1, "Flexible Core"), (2, "Other Mid")]
        ]
    )
    engine = RecommendationEngine(
        hero_meta=hero_meta,
        pair_synergy=pair_synergy,
        lane_style_tags=lane_style_tags,
        hero_lookup={1: "Flexible Core", 2: "Other Mid"},
        model_config={"model_name": "turbo_meta_picker_v1", "minimum_pair_support": 15},
    )

    result = engine.recommend(
        RecommendationRequest(rank_band="all", lane_style="flex", ally_heroes=(1,), ally_positions={1: "position_2"})
    )
    assigned_position = result["team_comp"]["team_comp_primary_positions"][0]

    assert result["request"]["ally_positions"] == {1: "position_2"}
    assert result["request"]["team_occupied_positions"] == ["position_2"]
    assert assigned_position["lane_style"] == "position_2"
    assert assigned_position["observed_matches"] == 80


def test_candidate_team_comp_position_uses_requested_lane_view() -> None:
    engine = RecommendationEngine.from_artifact_dir(Path("project2/app/artifacts"))

    result = engine.recommend(
        RecommendationRequest(rank_band="all", lane_style="position_2", hero_search="primal beast", top_k=1)
    )

    assert result["recommendations"]
    candidate_positions = result["recommendations"][0]["team_comp_primary_positions"]
    assert candidate_positions[0]["lane_style"] == "position_2"
