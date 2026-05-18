"""Build local bronze/silver/gold tables and exported app artifacts.

This pandas implementation mirrors the Databricks Spark medallion logic. For
submission, run the same transforms in Databricks and record the table paths in
`project2/infra_notes/cloud_paths.md`.
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

try:
    from scipy.stats import binomtest
except Exception:  # pragma: no cover - scipy is available in the project env.
    binomtest = None

HEROES_URL = "https://api.opendota.com/api/heroes"
DEFAULT_SOURCE = Path("draft_priors_backfill_since_apr01/od_turbo_public_matches.csv")
DEFAULT_ARTIFACT_DIR = Path("project2/app/artifacts")
DEFAULT_TABLE_DIR = Path("project2/sample_data/medallion")
DEFAULT_PAIR_SHRINKAGE_PRIOR = 100.0
DEFAULT_MINIMUM_PAIR_SUPPORT = 15
DEFAULT_RECENT_FRACTION = 0.33
DEFAULT_STYLE_HINT_WEIGHT = 0.05
DEFAULT_OBSERVED_POSITION_MIN_SUPPORT = 50
DEFAULT_OBSERVED_POSITION_PRIOR = 50.0

LANE_STYLE_TAGS: dict[str, set[int]] = {
    "position_1": {1, 6, 8, 10, 12, 18, 23, 32, 41, 48, 56, 63, 67, 70, 72, 89, 93, 94, 109, 114},
    "position_2": {11, 17, 22, 25, 34, 35, 42, 46, 52, 74, 76, 90, 98, 106, 126, 128, 131},
    "position_3": {2, 3, 16, 19, 21, 28, 29, 33, 36, 47, 49, 60, 65, 69, 83, 99, 107, 129},
    "position_4": {9, 14, 15, 20, 30, 32, 44, 50, 51, 62, 75, 84, 85, 100, 105, 119, 123, 136},
    "position_5": {5, 14, 26, 27, 30, 31, 37, 50, 55, 57, 58, 64, 66, 68, 79, 86, 88, 102, 110, 111, 112, 120},
}

OPENDOTA_ROLE_STYLE_HINTS: dict[str, set[str]] = {
    "position_1": {"Carry"},
    "position_2": {"Carry", "Escape", "Nuker"},
    "position_3": {"Disabler", "Durable", "Initiator"},
    "position_4": {"Disabler", "Escape", "Initiator"},
    "position_5": {"Support"},
}

POSITION_STYLE_MAP = {
    "POSITION_1": "position_1",
    "POSITION_2": "position_2",
    "POSITION_3": "position_3",
    "POSITION_4": "position_4",
    "POSITION_5": "position_5",
}


def parse_team(value: Any) -> list[int]:
    if isinstance(value, list):
        raw = value
    elif isinstance(value, str):
        raw = ast.literal_eval(value)
    else:
        return []
    return [int(hero_id) for hero_id in raw if pd.notna(hero_id) and int(hero_id) > 0]


def rank_band(avg_rank_tier: Any) -> str:
    if pd.isna(avg_rank_tier):
        return "all"
    tier = int(avg_rank_tier)
    if tier < 30:
        return "herald_guardian"
    if tier < 50:
        return "crusader_archon"
    if tier < 70:
        return "legend_ancient"
    return "divine_immortal"


def fetch_hero_metadata() -> dict[int, dict[str, Any]]:
    try:
        response = requests.get(HEROES_URL, timeout=30)
        response.raise_for_status()
        return {
            int(hero["id"]): {
                "hero_name": str(hero["localized_name"]),
                "roles": [str(role) for role in hero.get("roles", [])],
            }
            for hero in response.json()
        }
    except Exception:
        return {}


def fetch_hero_lookup() -> dict[int, str]:
    return {hero_id: str(meta["hero_name"]) for hero_id, meta in fetch_hero_metadata().items()}


def stratz_bracket_rank_band(bracket: Any) -> str:
    if pd.isna(bracket):
        return "all"
    try:
        bracket_id = int(bracket)
    except (TypeError, ValueError):
        return "all"
    if bracket_id <= 2:
        return "herald_guardian"
    if bracket_id <= 4:
        return "crusader_archon"
    if bracket_id <= 6:
        return "legend_ancient"
    return "divine_immortal"


def load_bronze(source: Path) -> pd.DataFrame:
    df = pd.read_csv(source)
    required = {"match_id", "start_time", "avg_rank_tier", "radiant_win", "radiant_team", "dire_team"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required source columns: {sorted(missing)}")
    df = df.drop_duplicates(subset=["match_id"]).copy()
    df["radiant_team"] = df["radiant_team"].apply(parse_team)
    df["dire_team"] = df["dire_team"].apply(parse_team)
    df["radiant_win"] = df["radiant_win"].astype(str).str.lower().isin({"true", "1"})
    df["avg_rank_tier"] = pd.to_numeric(df["avg_rank_tier"], errors="coerce")
    df["start_datetime_utc"] = pd.to_datetime(df["start_time"], unit="s", utc=True)
    df["rank_band"] = df["avg_rank_tier"].apply(rank_band)
    df["ingest_ts_utc"] = datetime.now(timezone.utc).isoformat()
    return df


def normalize_observed_lane_style(position: Any, lane: Any, role: Any, role_basic: Any) -> str | None:
    position_value = str(position) if pd.notna(position) and position else ""
    if position_value in POSITION_STYLE_MAP:
        return POSITION_STYLE_MAP[position_value]

    lane_value = str(lane) if pd.notna(lane) and lane else ""
    role_value = str(role) if pd.notna(role) and role else ""
    role_basic_value = str(role_basic) if pd.notna(role_basic) and role_basic else ""

    if lane_value == "MID_LANE":
        return "position_2"
    if lane_value == "SAFE_LANE" and role_value == "CORE":
        return "position_1"
    if lane_value == "OFF_LANE" and role_value == "CORE":
        return "position_3"
    if lane_value == "OFF_LANE" and role_basic_value == "LIGHT_SUPPORT":
        return "position_4"
    if lane_value == "SAFE_LANE" and role_basic_value == "LIGHT_SUPPORT":
        return "position_5"
    if lane_value == "ROAMING":
        return "position_4"
    return None


def load_observed_position_rows(observed_positions: Path | None) -> pd.DataFrame:
    columns = [
        "match_id",
        "start_time",
        "rank_band",
        "hero_id",
        "team_win",
        "lane",
        "role",
        "role_basic",
        "position",
        "lane_style",
        "source",
    ]
    if observed_positions is None:
        return pd.DataFrame(columns=columns)

    if observed_positions.is_dir():
        rows: list[dict[str, Any]] = []
        for path in sorted(observed_positions.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if payload.get("gameMode") not in {None, "TURBO"}:
                continue
            match_id = payload.get("match_id")
            start_time = payload.get("start_time")
            rank_band = stratz_bracket_rank_band(payload.get("bracket"))
            for player in payload.get("players", []) or []:
                hero_id = player.get("heroId")
                lane_style = normalize_observed_lane_style(
                    player.get("position"),
                    player.get("lane"),
                    player.get("role"),
                    player.get("roleBasic"),
                )
                if not hero_id or lane_style is None:
                    continue
                rows.append(
                    {
                        "match_id": int(match_id),
                        "start_time": start_time,
                        "rank_band": rank_band,
                        "hero_id": int(hero_id),
                        "team_win": int(bool(player.get("isVictory"))),
                        "lane": player.get("lane"),
                        "role": player.get("role"),
                        "role_basic": player.get("roleBasic"),
                        "position": player.get("position"),
                        "lane_style": lane_style,
                        "source": "stratz_player_position",
                    }
                )
        return pd.DataFrame(rows, columns=columns)

    observed_df = pd.read_csv(observed_positions)
    rename_map = {
        "heroId": "hero_id",
        "isVictory": "team_win",
        "roleBasic": "role_basic",
    }
    observed_df = observed_df.rename(columns=rename_map)
    if "lane_style" not in observed_df.columns:
        observed_df["lane_style"] = [
            normalize_observed_lane_style(position, lane, role, role_basic)
            for position, lane, role, role_basic in zip(
                observed_df.get("position", pd.Series(index=observed_df.index)),
                observed_df.get("lane", pd.Series(index=observed_df.index)),
                observed_df.get("role", pd.Series(index=observed_df.index)),
                observed_df.get("role_basic", pd.Series(index=observed_df.index)),
                strict=True,
            )
        ]
    if "rank_band" not in observed_df.columns:
        observed_df["rank_band"] = "all"
    if "source" not in observed_df.columns:
        observed_df["source"] = "observed_player_position"
    observed_df = observed_df[observed_df["lane_style"].notna()].copy()
    observed_df["hero_id"] = pd.to_numeric(observed_df["hero_id"], errors="coerce").astype("Int64")
    observed_df["team_win"] = pd.to_numeric(observed_df["team_win"], errors="coerce").fillna(0).astype(int)
    observed_df = observed_df[observed_df["hero_id"].notna()].copy()
    observed_df["hero_id"] = observed_df["hero_id"].astype(int)
    return observed_df.reindex(columns=columns)


def build_silver(bronze: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    valid = bronze[
        bronze["radiant_team"].apply(lambda heroes: len(set(heroes)) == 5)
        & bronze["dire_team"].apply(lambda heroes: len(set(heroes)) == 5)
    ].copy()

    team_rows: list[dict[str, Any]] = []
    hero_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    for match in valid.itertuples(index=False):
        for side, heroes, team_win in [
            ("radiant", match.radiant_team, bool(match.radiant_win)),
            ("dire", match.dire_team, not bool(match.radiant_win)),
        ]:
            team_id = f"{match.match_id}:{side}"
            team_rows.append(
                {
                    "match_id": int(match.match_id),
                    "team_id": team_id,
                    "start_time": int(match.start_time),
                    "start_datetime_utc": match.start_datetime_utc,
                    "avg_rank_tier": match.avg_rank_tier,
                    "rank_band": match.rank_band,
                    "side": side,
                    "team_win": int(team_win),
                    "hero_ids": heroes,
                }
            )
            for hero_id in heroes:
                hero_rows.append(
                    {
                        "match_id": int(match.match_id),
                        "team_id": team_id,
                        "start_time": int(match.start_time),
                        "rank_band": match.rank_band,
                        "side": side,
                        "team_win": int(team_win),
                        "hero_id": int(hero_id),
                    }
                )
            for hero_id_1, hero_id_2 in itertools.combinations(sorted(heroes), 2):
                pair_rows.append(
                    {
                        "match_id": int(match.match_id),
                        "team_id": team_id,
                        "start_time": int(match.start_time),
                        "rank_band": match.rank_band,
                        "side": side,
                        "team_win": int(team_win),
                        "hero_id_1": int(hero_id_1),
                        "hero_id_2": int(hero_id_2),
                    }
                )

    return valid, pd.DataFrame(team_rows), pd.DataFrame(hero_rows), pd.DataFrame(pair_rows)


def smooth_rate(wins: pd.Series, matches: pd.Series, baseline: float, prior_strength: float) -> pd.Series:
    return (wins + prior_strength * baseline) / (matches + prior_strength)


def wilson_interval(
    wins: pd.Series,
    matches: pd.Series,
    *,
    z_value: float = 1.959963984540054,
) -> tuple[pd.Series, pd.Series]:
    wins_numeric = pd.to_numeric(wins, errors="coerce").fillna(0.0).astype(float)
    matches_numeric = pd.to_numeric(matches, errors="coerce").fillna(0.0).astype(float)
    rate = wins_numeric / matches_numeric.replace(0.0, np.nan)
    z2 = z_value * z_value
    denominator = 1.0 + z2 / matches_numeric.replace(0.0, np.nan)
    center = rate + z2 / (2.0 * matches_numeric.replace(0.0, np.nan))
    radius = z_value * np.sqrt(
        (rate * (1.0 - rate) / matches_numeric.replace(0.0, np.nan))
        + z2 / (4.0 * matches_numeric.replace(0.0, np.nan) ** 2)
    )
    lower = ((center - radius) / denominator).clip(0.0, 1.0).fillna(0.0)
    upper = ((center + radius) / denominator).clip(0.0, 1.0).fillna(1.0)
    return lower, upper


def normal_approx_binomial_p_value(wins: int, matches: int, baseline: float, *, two_sided: bool) -> float:
    if matches <= 0:
        return 1.0
    variance = matches * baseline * (1.0 - baseline)
    if variance <= 0.0:
        return 1.0
    # Continuity-corrected one-sided upper tail for "above baseline" hero strength.
    observed = wins - 0.5
    expected = matches * baseline
    z_score = (observed - expected) / math.sqrt(variance)
    one_sided = 0.5 * math.erfc(z_score / math.sqrt(2.0))
    if two_sided:
        return min(1.0, 2.0 * min(one_sided, 1.0 - one_sided))
    return min(max(one_sided, 0.0), 1.0)


def binomial_p_value(wins: int, matches: int, baseline: float, *, two_sided: bool = False) -> float:
    if matches <= 0:
        return 1.0
    if binomtest is None:
        return normal_approx_binomial_p_value(wins, matches, baseline, two_sided=two_sided)
    alternative = "two-sided" if two_sided else "greater"
    return float(binomtest(int(wins), int(matches), float(baseline), alternative=alternative).pvalue)


def benjamini_hochberg_adjusted_p_values(p_values: pd.Series, *, n_tests: int | None = None) -> pd.Series:
    p_values_numeric = pd.to_numeric(p_values, errors="coerce").fillna(1.0).clip(0.0, 1.0)
    if p_values_numeric.empty:
        return pd.Series(dtype=float, index=p_values.index)
    ordered = p_values_numeric.sort_values()
    test_count = float(max(int(n_tests or len(ordered)), len(ordered)))
    raw_adjusted = ordered.to_numpy(dtype=float) * test_count / np.arange(1, len(ordered) + 1)
    adjusted = np.minimum.accumulate(raw_adjusted[::-1])[::-1].clip(max=1.0)
    result = pd.Series(1.0, index=p_values.index, dtype=float)
    result.loc[ordered.index] = adjusted
    return result


def add_hero_significance(hero_meta: pd.DataFrame) -> pd.DataFrame:
    hero_meta = hero_meta.copy()
    ci_low, ci_high = wilson_interval(hero_meta["wins"], hero_meta["matches"])
    hero_meta["win_rate_ci_low"] = ci_low
    hero_meta["win_rate_ci_high"] = ci_high
    hero_meta["win_rate_delta_pp"] = (hero_meta["win_rate"] - hero_meta["baseline_win_rate"]) * 100.0
    hero_meta["p_value_vs_baseline"] = [
        binomial_p_value(wins, matches, baseline, two_sided=False)
        for wins, matches, baseline in zip(
            hero_meta["wins"],
            hero_meta["matches"],
            hero_meta["baseline_win_rate"],
            strict=True,
        )
    ]
    hero_meta["p_value_two_sided_vs_baseline"] = [
        binomial_p_value(wins, matches, baseline, two_sided=True)
        for wins, matches, baseline in zip(
            hero_meta["wins"],
            hero_meta["matches"],
            hero_meta["baseline_win_rate"],
            strict=True,
        )
    ]
    hero_meta["rank_band_hypotheses"] = hero_meta.groupby("rank_band")["hero_id"].transform("count")
    hero_meta["p_value_bonferroni_rank_band"] = (
        hero_meta["p_value_vs_baseline"] * hero_meta["rank_band_hypotheses"]
    ).clip(upper=1.0)
    hero_meta["p_value_bh_fdr_rank_band"] = 1.0
    for _rank_band, group in hero_meta.groupby("rank_band"):
        hero_meta.loc[group.index, "p_value_bh_fdr_rank_band"] = benjamini_hochberg_adjusted_p_values(
            group["p_value_vs_baseline"]
        )

    hero_meta["statistical_signal"] = np.select(
        [
            (hero_meta["p_value_bonferroni_rank_band"] < 0.05)
            & (hero_meta["win_rate_ci_low"] > hero_meta["baseline_win_rate"]),
            (hero_meta["p_value_vs_baseline"] < 0.05)
            & (hero_meta["win_rate_ci_low"] > hero_meta["baseline_win_rate"]),
        ],
        ["rank_adjusted_significant", "nominal_significant"],
        default="not_significant",
    )
    return hero_meta


def add_all_band(df: pd.DataFrame) -> pd.DataFrame:
    all_band = df.copy()
    all_band["rank_band"] = "all"
    return pd.concat([df, all_band], ignore_index=True)


def recent_cutoff_seconds(start_times: pd.Series, recent_days: int, recent_fraction: float) -> tuple[int, int]:
    max_start = int(start_times.max())
    min_start = int(start_times.min())
    configured_window = int(recent_days * 24 * 60 * 60)
    observed_span = max(0, max_start - min_start)
    if observed_span and observed_span < configured_window:
        fallback_window = int(max(3600, observed_span * recent_fraction))
        recent_window = min(observed_span, fallback_window)
    else:
        recent_window = configured_window
    return max_start - recent_window, recent_window


def build_lane_style_fit(
    hero_ids: list[int],
    hero_lookup: dict[int, str],
    hero_metadata: dict[int, dict[str, Any]],
    observed_positions: pd.DataFrame | None = None,
    *,
    observed_min_support: int = DEFAULT_OBSERVED_POSITION_MIN_SUPPORT,
    observed_prior_strength: float = DEFAULT_OBSERVED_POSITION_PRIOR,
) -> pd.DataFrame:
    lane_rows = []
    styles = ["flex", *LANE_STYLE_TAGS.keys()]
    for hero_id in hero_ids:
        raw_roles = hero_metadata.get(int(hero_id), {}).get("roles", [])
        roles = {str(role) for role in raw_roles}
        for style in styles:
            if style == "flex":
                fit = 0.55
                source = "turbo_flex_default"
            else:
                curated_match = hero_id in LANE_STYLE_TAGS.get(style, set())
                role_match = bool(roles & OPENDOTA_ROLE_STYLE_HINTS.get(style, set()))
                if curated_match and role_match:
                    fit = 0.62
                    source = "curated_tag+opendota_roles"
                elif curated_match:
                    fit = 0.58
                    source = "curated_tag"
                elif role_match:
                    fit = 0.54
                    source = "opendota_roles"
                else:
                    fit = 0.50
                    source = "default"
            lane_rows.append(
                {
                    "hero_id": int(hero_id),
                    "hero_name": hero_lookup.get(int(hero_id), f"Hero {hero_id}"),
                    "lane_style": style,
                    "fit_score": fit,
                    "source": source,
                    "evidence": "|".join(sorted(roles)) if roles else "no_role_metadata",
                    "observed_matches": 0,
                    "observed_wins": 0,
                    "observed_win_rate": np.nan,
                    "observed_smoothed_win_rate": np.nan,
                    "observed_style_baseline_win_rate": np.nan,
                    "observed_pick_share": 0.0,
                    "observed_support_weight": 0.0,
                    "observed_position_delta_pp": np.nan,
                    "observed_position_lcb_delta_pp": np.nan,
                    "observed_position_ci_low": np.nan,
                    "observed_position_ci_high": np.nan,
                    "observed_position_p_value": np.nan,
                    "observed_position_bh_fdr_p_value": np.nan,
                    "observed_position_bonferroni_p_value": np.nan,
                    "observed_position_signal": "not_observed",
                    "lane_style_confidence": "metadata",
                }
            )
    lane_fit = pd.DataFrame(lane_rows)
    if observed_positions is None or observed_positions.empty:
        return lane_fit

    observed = observed_positions[
        observed_positions["lane_style"].isin(POSITION_STYLE_MAP.values())
        & observed_positions["hero_id"].isin(hero_ids)
    ].copy()
    if observed.empty:
        return lane_fit

    hero_totals = observed.groupby("hero_id", as_index=False).agg(
        observed_total_matches=("team_win", "size"),
    )
    style_baseline = observed.groupby("lane_style", as_index=False).agg(
        observed_style_matches=("team_win", "size"),
        observed_style_wins=("team_win", "sum"),
    )
    style_baseline["observed_style_baseline_win_rate"] = (
        style_baseline["observed_style_wins"] / style_baseline["observed_style_matches"]
    )
    observed_meta = observed.groupby(["hero_id", "lane_style"], as_index=False).agg(
        observed_matches=("team_win", "size"),
        observed_wins=("team_win", "sum"),
    )
    observed_meta = observed_meta.merge(hero_totals, on="hero_id", how="left")
    observed_meta = observed_meta.merge(
        style_baseline[["lane_style", "observed_style_baseline_win_rate"]],
        on="lane_style",
        how="left",
    )
    observed_meta["observed_win_rate"] = observed_meta["observed_wins"] / observed_meta["observed_matches"]
    observed_meta["observed_smoothed_win_rate"] = smooth_rate(
        observed_meta["observed_wins"],
        observed_meta["observed_matches"],
        observed_meta["observed_style_baseline_win_rate"],
        observed_prior_strength,
    )
    ci_low, ci_high = wilson_interval(observed_meta["observed_wins"], observed_meta["observed_matches"])
    observed_meta["observed_position_ci_low"] = ci_low
    observed_meta["observed_position_ci_high"] = ci_high
    observed_meta["observed_position_delta_pp"] = (
        observed_meta["observed_smoothed_win_rate"] - observed_meta["observed_style_baseline_win_rate"]
    ) * 100.0
    observed_meta["observed_position_lcb_delta_pp"] = (
        observed_meta["observed_position_ci_low"] - observed_meta["observed_style_baseline_win_rate"]
    ) * 100.0
    observed_meta["observed_position_p_value"] = [
        binomial_p_value(wins, matches, baseline, two_sided=False)
        for wins, matches, baseline in zip(
            observed_meta["observed_wins"],
            observed_meta["observed_matches"],
            observed_meta["observed_style_baseline_win_rate"],
            strict=True,
        )
    ]
    observed_meta["observed_position_bh_fdr_p_value"] = 1.0
    position_hypotheses = len(hero_ids)
    for _lane_style, group in observed_meta.groupby("lane_style"):
        observed_meta.loc[group.index, "observed_position_bh_fdr_p_value"] = benjamini_hochberg_adjusted_p_values(
            group["observed_position_p_value"],
            n_tests=position_hypotheses,
        )
    observed_meta["observed_position_bonferroni_p_value"] = (
        observed_meta["observed_position_p_value"] * position_hypotheses
    ).clip(upper=1.0)
    observed_meta["observed_position_signal"] = np.select(
        [
            observed_meta["observed_matches"] < observed_min_support,
            (observed_meta["observed_position_bh_fdr_p_value"] < 0.05)
            & (observed_meta["observed_position_ci_low"] > observed_meta["observed_style_baseline_win_rate"]),
            (observed_meta["observed_position_p_value"] < 0.05)
            & (observed_meta["observed_position_ci_low"] > observed_meta["observed_style_baseline_win_rate"]),
        ],
        ["thin", "position_adjusted_significant", "position_nominal_significant"],
        default="not_significant",
    )
    observed_meta["observed_pick_share"] = (
        observed_meta["observed_matches"] / observed_meta["observed_total_matches"]
    )
    observed_meta["observed_support_weight"] = (
        observed_meta["observed_matches"] / (observed_meta["observed_matches"] + observed_prior_strength)
    )
    usage_component = (observed_meta["observed_pick_share"] / 0.45).clip(0.0, 1.0)
    win_component = (
        (observed_meta["observed_smoothed_win_rate"] - observed_meta["observed_style_baseline_win_rate"]) / 0.08
    ).clip(-1.0, 1.0)
    observed_meta["observed_fit_score"] = (
        0.50
        + observed_meta["observed_support_weight"] * (0.14 * usage_component + 0.06 * win_component)
    ).clip(0.42, 0.72)
    observed_meta["observed_source"] = np.where(
        observed_meta["observed_matches"] >= observed_min_support,
        "observed_position",
        "observed_position_thin",
    )
    observed_meta["observed_confidence"] = np.select(
        [
            observed_meta["observed_matches"] >= 150,
            observed_meta["observed_matches"] >= observed_min_support,
            observed_meta["observed_matches"] > 0,
        ],
        ["high", "medium", "thin"],
        default="none",
    )

    lane_fit = lane_fit.merge(
        observed_meta[
            [
                "hero_id",
                "lane_style",
                "observed_matches",
                "observed_wins",
                "observed_win_rate",
                "observed_smoothed_win_rate",
                "observed_style_baseline_win_rate",
                "observed_pick_share",
                "observed_support_weight",
                "observed_position_delta_pp",
                "observed_position_lcb_delta_pp",
                "observed_position_ci_low",
                "observed_position_ci_high",
                "observed_position_p_value",
                "observed_position_bh_fdr_p_value",
                "observed_position_bonferroni_p_value",
                "observed_position_signal",
                "observed_fit_score",
                "observed_source",
                "observed_confidence",
            ]
        ],
        on=["hero_id", "lane_style"],
        how="left",
        suffixes=("", "_actual"),
    )
    for column in [
        "observed_matches",
        "observed_wins",
        "observed_win_rate",
        "observed_smoothed_win_rate",
        "observed_style_baseline_win_rate",
        "observed_pick_share",
        "observed_support_weight",
        "observed_position_delta_pp",
        "observed_position_lcb_delta_pp",
        "observed_position_ci_low",
        "observed_position_ci_high",
        "observed_position_p_value",
        "observed_position_bh_fdr_p_value",
        "observed_position_bonferroni_p_value",
        "observed_position_signal",
    ]:
        actual = f"{column}_actual"
        if actual in lane_fit.columns:
            lane_fit[column] = lane_fit[actual].combine_first(lane_fit[column])
            lane_fit = lane_fit.drop(columns=[actual])

    has_observed = lane_fit["observed_fit_score"].notna()
    lane_fit.loc[has_observed, "fit_score"] = lane_fit.loc[has_observed, "observed_fit_score"]
    lane_fit.loc[has_observed, "source"] = lane_fit.loc[has_observed, "observed_source"]
    lane_fit.loc[has_observed, "lane_style_confidence"] = lane_fit.loc[has_observed, "observed_confidence"]
    lane_fit.loc[has_observed, "evidence"] = (
        "observed_player_position:"
        + lane_fit.loc[has_observed, "observed_matches"].fillna(0).astype(int).astype(str)
        + "_matches"
    )
    return lane_fit.drop(columns=["observed_fit_score", "observed_source", "observed_confidence"])


def build_gold(
    hero_matches: pd.DataFrame,
    hero_pairs: pd.DataFrame,
    hero_lookup: dict[int, str],
    *,
    prior_strength: float,
    recent_days: int,
    recent_fraction: float = DEFAULT_RECENT_FRACTION,
    pair_shrinkage_prior: float = DEFAULT_PAIR_SHRINKAGE_PRIOR,
    minimum_pair_support: int = DEFAULT_MINIMUM_PAIR_SUPPORT,
    hero_metadata: dict[int, dict[str, Any]] | None = None,
    observed_positions: pd.DataFrame | None = None,
    observed_position_min_support: int = DEFAULT_OBSERVED_POSITION_MIN_SUPPORT,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    hero_eval = add_all_band(hero_matches)
    recent_cutoff, recent_window_seconds = recent_cutoff_seconds(
        hero_eval["start_time"], recent_days=recent_days, recent_fraction=recent_fraction
    )
    hero_eval["recent_match"] = (hero_eval["start_time"] >= recent_cutoff).astype(int)
    hero_eval["recent_win"] = hero_eval["recent_match"] * hero_eval["team_win"]

    baseline = hero_eval.groupby("rank_band", as_index=False).agg(
        baseline_matches=("team_win", "size"),
        baseline_wins=("team_win", "sum"),
    )
    baseline["baseline_win_rate"] = baseline["baseline_wins"] / baseline["baseline_matches"]

    hero_meta = hero_eval.groupby(["rank_band", "hero_id"], as_index=False).agg(
        matches=("team_win", "size"),
        wins=("team_win", "sum"),
        recent_matches=("recent_match", "sum"),
        recent_wins=("recent_win", "sum"),
    )
    hero_meta = hero_meta.merge(baseline[["rank_band", "baseline_win_rate"]], on="rank_band", how="left")
    hero_meta["win_rate"] = hero_meta["wins"] / hero_meta["matches"]
    hero_meta["smoothed_win_rate"] = smooth_rate(
        hero_meta["wins"], hero_meta["matches"], hero_meta["baseline_win_rate"], prior_strength
    )
    hero_meta["recent_smoothed_win_rate"] = smooth_rate(
        hero_meta["recent_wins"], hero_meta["recent_matches"], hero_meta["baseline_win_rate"], prior_strength
    )
    hero_meta["trend_pp"] = (hero_meta["recent_smoothed_win_rate"] - hero_meta["smoothed_win_rate"]) * 100.0
    hero_meta["trend_sample_weight"] = hero_meta["recent_matches"] / (hero_meta["recent_matches"] + prior_strength)
    hero_meta["shrunk_trend_pp"] = hero_meta["trend_pp"] * hero_meta["trend_sample_weight"]
    hero_meta["hero_name"] = hero_meta["hero_id"].map(hero_lookup).fillna(hero_meta["hero_id"].map(lambda x: f"Hero {x}"))
    hero_meta = add_hero_significance(hero_meta)
    hero_meta["confidence"] = np.select(
        [hero_meta["matches"] >= 500, hero_meta["matches"] >= 150, hero_meta["matches"] >= 50],
        ["high", "medium", "low"],
        default="thin",
    )
    hero_meta = hero_meta[
        [
            "rank_band",
            "hero_id",
            "hero_name",
            "matches",
            "wins",
            "win_rate",
            "win_rate_delta_pp",
            "win_rate_ci_low",
            "win_rate_ci_high",
            "p_value_vs_baseline",
            "p_value_two_sided_vs_baseline",
            "p_value_bonferroni_rank_band",
            "p_value_bh_fdr_rank_band",
            "rank_band_hypotheses",
            "statistical_signal",
            "smoothed_win_rate",
            "baseline_win_rate",
            "recent_matches",
            "recent_wins",
            "recent_smoothed_win_rate",
            "trend_pp",
            "trend_sample_weight",
            "shrunk_trend_pp",
            "confidence",
        ]
    ].sort_values(["rank_band", "smoothed_win_rate"], ascending=[True, False])

    pair_eval = add_all_band(hero_pairs)
    pair_meta = pair_eval.groupby(["rank_band", "hero_id_1", "hero_id_2"], as_index=False).agg(
        pair_matches=("team_win", "size"),
        pair_wins=("team_win", "sum"),
    )
    pair_meta = pair_meta.merge(baseline[["rank_band", "baseline_win_rate"]], on="rank_band", how="left")
    pair_meta["pair_win_rate"] = pair_meta["pair_wins"] / pair_meta["pair_matches"]
    pair_meta["smoothed_pair_win_rate"] = smooth_rate(
        pair_meta["pair_wins"], pair_meta["pair_matches"], pair_meta["baseline_win_rate"], prior_strength
    )
    hero_for_pairs = hero_meta[["rank_band", "hero_id", "smoothed_win_rate"]].rename(
        columns={"hero_id": "hero_id_1", "smoothed_win_rate": "hero_1_win_rate"}
    )
    pair_meta = pair_meta.merge(hero_for_pairs, on=["rank_band", "hero_id_1"], how="left")
    hero_for_pairs = hero_meta[["rank_band", "hero_id", "smoothed_win_rate"]].rename(
        columns={"hero_id": "hero_id_2", "smoothed_win_rate": "hero_2_win_rate"}
    )
    pair_meta = pair_meta.merge(hero_for_pairs, on=["rank_band", "hero_id_2"], how="left")
    pair_meta["expected_pair_baseline"] = pair_meta[["hero_1_win_rate", "hero_2_win_rate"]].mean(axis=1)
    pair_meta["unshrunk_synergy_delta_pp"] = (
        pair_meta["smoothed_pair_win_rate"] - pair_meta["expected_pair_baseline"]
    ) * 100.0
    pair_meta["pair_support_weight"] = pair_meta["pair_matches"] / (
        pair_meta["pair_matches"] + pair_shrinkage_prior
    )
    pair_meta["meets_minimum_support"] = pair_meta["pair_matches"] >= minimum_pair_support
    pair_meta["synergy_delta_pp"] = np.where(
        pair_meta["meets_minimum_support"],
        pair_meta["unshrunk_synergy_delta_pp"] * pair_meta["pair_support_weight"],
        0.0,
    )
    pair_meta["pair_confidence"] = np.select(
        [
            pair_meta["pair_matches"] >= 100,
            pair_meta["pair_matches"] >= 40,
            pair_meta["pair_matches"] >= minimum_pair_support,
        ],
        ["high", "medium", "low"],
        default="thin",
    )
    pair_meta["hero_name_1"] = pair_meta["hero_id_1"].map(hero_lookup).fillna(pair_meta["hero_id_1"].map(lambda x: f"Hero {x}"))
    pair_meta["hero_name_2"] = pair_meta["hero_id_2"].map(hero_lookup).fillna(pair_meta["hero_id_2"].map(lambda x: f"Hero {x}"))
    pair_meta = pair_meta[
        [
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
    ].sort_values(["rank_band", "pair_matches", "synergy_delta_pp"], ascending=[True, False, False])

    hero_ids = sorted(hero_meta["hero_id"].unique())
    lane_style = build_lane_style_fit(
        hero_ids,
        hero_lookup,
        hero_metadata or {},
        observed_positions=observed_positions,
        observed_min_support=observed_position_min_support,
    )
    lane_style.attrs["recent_window_seconds"] = recent_window_seconds

    return hero_meta, pair_meta, lane_style


def write_tables(
    *,
    bronze: pd.DataFrame,
    matches: pd.DataFrame,
    teams: pd.DataFrame,
    heroes: pd.DataFrame,
    pairs: pd.DataFrame,
    hero_meta: pd.DataFrame,
    pair_meta: pd.DataFrame,
    lane_style: pd.DataFrame,
    artifact_dir: Path,
    table_dir: Path,
    source: Path,
    prior_strength: float,
    recent_days: int,
    recent_window_seconds: int,
    pair_shrinkage_prior: float,
    minimum_pair_support: int,
    observed_positions: pd.DataFrame | None = None,
    observed_position_min_support: int = DEFAULT_OBSERVED_POSITION_MIN_SUPPORT,
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    bronze.to_parquet(table_dir / "bronze_opendota_public_turbo_matches.parquet", index=False)
    matches.to_parquet(table_dir / "silver_turbo_matches.parquet", index=False)
    teams.to_parquet(table_dir / "silver_turbo_team_matches.parquet", index=False)
    heroes.to_parquet(table_dir / "silver_turbo_hero_matches.parquet", index=False)
    pairs.to_parquet(table_dir / "silver_turbo_hero_pairs.parquet", index=False)
    hero_meta.to_parquet(table_dir / "gold_hero_meta.parquet", index=False)
    pair_meta.to_parquet(table_dir / "gold_hero_pair_synergy.parquet", index=False)
    lane_style.to_parquet(table_dir / "gold_lane_style_fit.parquet", index=False)

    hero_meta.to_csv(artifact_dir / "hero_meta.csv", index=False)
    pair_meta.to_csv(artifact_dir / "hero_pair_synergy.csv", index=False)
    lane_style.to_csv(artifact_dir / "hero_lane_style_tags.csv", index=False)
    hero_lookup = {
        str(int(row.hero_id)): row.hero_name
        for row in hero_meta[["hero_id", "hero_name"]].drop_duplicates().itertuples(index=False)
    }
    (artifact_dir / "hero_lookup.json").write_text(json.dumps(hero_lookup, indent=2), encoding="utf-8")

    data_start = matches["start_datetime_utc"].min().isoformat()
    data_end = matches["start_datetime_utc"].max().isoformat()
    model_config = {
        "model_name": "turbo_meta_picker_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_window": {
            "start_utc": data_start,
            "end_utc": data_end,
            "matches": int(len(matches)),
            "source": str(source),
        },
        "rank_bands": sorted(hero_meta["rank_band"].unique().tolist()),
        "lane_styles": ["flex", *LANE_STYLE_TAGS.keys()],
        "lane_style_labels": {
            "flex": "Flex",
            "position_1": "Position 1 - safe lane core",
            "position_2": "Position 2 - mid",
            "position_3": "Position 3 - offlane core",
            "position_4": "Position 4 - soft support",
            "position_5": "Position 5 - hard support",
        },
        "weights": {
            "hero_strength": 0.65,
            "recent_trend": 0.10,
            "lane_style_fit": DEFAULT_STYLE_HINT_WEIGHT,
            "ally_synergy": 0.20,
        },
        "component_scales": {
            "hero_strength_pp": 8.0,
            "recent_trend_pp": 5.0,
            "ally_synergy_pp": 5.0,
        },
        "score_center": 0.50,
        "score_spread": 0.10,
        "hero_rank_fallback_prior": 150.0,
        "prior_strength": prior_strength,
        "recent_window_days": recent_days,
        "recent_window_seconds": recent_window_seconds,
        "recent_window_method": "configured_days_or_latest_fraction_when_pull_is_shorter",
        "pair_shrinkage_prior": pair_shrinkage_prior,
        "minimum_pair_support": minimum_pair_support,
        "all_band_pair_minimum_support": max(30, minimum_pair_support),
        "observed_position_rows": int(0 if observed_positions is None else len(observed_positions)),
        "observed_position_matches": int(
            0 if observed_positions is None or observed_positions.empty else observed_positions["match_id"].nunique()
        ),
        "observed_position_min_support": observed_position_min_support,
        "observed_position_min_pick_share": 0.10,
        "observed_position_max_penalty": 0.065,
        "observed_position_strength_scale_pp": 8.0,
        "observed_position_fdr_alpha": 0.05,
        "observed_position_nominal_alpha": 0.05,
        "observed_position_non_significant_pool_penalty": 0.08,
        "position_signal_required_for_positive_boost": True,
        "position_view_global_strength_discount": 0.65,
        "score_formula": "position_significance_gated_additive_v3",
    }
    (artifact_dir / "recommendation_model.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    model_card = {
        "name": "Turbo Meta Picker",
        "framing": "Quick-pick Turbo hero recommendation, not a draft assistant.",
        "data_source": "OpenDota public Turbo match rows",
        "database_layer": "S3 bronze plus Databricks Delta/Parquet medallion tables; local artifact bundle is read-only serving cache.",
        "row_counts": {
            "bronze_matches": int(len(bronze)),
            "silver_matches": int(len(matches)),
            "silver_team_rows": int(len(teams)),
            "silver_hero_rows": int(len(heroes)),
            "silver_pair_rows": int(len(pairs)),
            "observed_position_player_rows": int(0 if observed_positions is None else len(observed_positions)),
            "observed_position_matches": int(
                0 if observed_positions is None or observed_positions.empty else observed_positions["match_id"].nunique()
            ),
            "gold_hero_rows": int(len(hero_meta)),
            "gold_pair_rows": int(len(pair_meta)),
        },
        "limitations": [
            "Farm-position fit uses observed player position rows when supplied; otherwise it falls back to a low-weight metadata hint from curated tags and OpenDota hero roles.",
            "Observed position rows are match-derived player lane/position labels, but they may be a smaller side sample than the full OpenDota hero-strength pull.",
            "Positive farm-position score boosts require position-specific FDR-adjusted significance; non-significant position rows are shown only when no adjusted-significant pool exists for the selected position.",
            "Hero-rank support includes Wilson confidence intervals and p-values against the rank-band baseline, adjusted within rank band.",
            "Ally-pair effects are support-thresholded and shrunk toward zero; thin rank bands fall back to all-rank public evidence.",
            "The served score is a ranking index for quick picks, not a calibrated single-match win probability.",
            "Recommendations are meta estimates from public matches, not guarantees for a single lobby.",
        ],
    }
    (artifact_dir / "model_card.json").write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    (artifact_dir / "sample_recommend_request.json").write_text(
        json.dumps(
            {
                "rank_band": "legend_ancient",
                "lane_style": "position_2",
                "ally_heroes": [20, 53],
                "excluded_heroes": [76],
                "top_k": 8,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Turbo Meta Picker medallion tables and app artifacts.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--table-dir", type=Path, default=DEFAULT_TABLE_DIR)
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--recent-days", type=int, default=7)
    parser.add_argument("--recent-fraction", type=float, default=DEFAULT_RECENT_FRACTION)
    parser.add_argument("--pair-shrinkage-prior", type=float, default=DEFAULT_PAIR_SHRINKAGE_PRIOR)
    parser.add_argument("--minimum-pair-support", type=int, default=DEFAULT_MINIMUM_PAIR_SUPPORT)
    parser.add_argument(
        "--observed-positions",
        type=Path,
        default=None,
        help="Optional directory of STRATZ public-state JSON files or CSV with observed player lane/position rows.",
    )
    parser.add_argument(
        "--observed-position-min-support",
        type=int,
        default=DEFAULT_OBSERVED_POSITION_MIN_SUPPORT,
    )
    args = parser.parse_args()

    bronze = load_bronze(args.source)
    matches, teams, heroes, pairs = build_silver(bronze)
    observed_positions = load_observed_position_rows(args.observed_positions)
    hero_metadata = fetch_hero_metadata()
    hero_lookup = {hero_id: str(meta["hero_name"]) for hero_id, meta in hero_metadata.items()}
    hero_meta, pair_meta, lane_style = build_gold(
        heroes,
        pairs,
        hero_lookup,
        prior_strength=args.prior_strength,
        recent_days=args.recent_days,
        recent_fraction=args.recent_fraction,
        pair_shrinkage_prior=args.pair_shrinkage_prior,
        minimum_pair_support=args.minimum_pair_support,
        hero_metadata=hero_metadata,
        observed_positions=observed_positions,
        observed_position_min_support=args.observed_position_min_support,
    )
    write_tables(
        bronze=bronze,
        matches=matches,
        teams=teams,
        heroes=heroes,
        pairs=pairs,
        hero_meta=hero_meta,
        pair_meta=pair_meta,
        lane_style=lane_style,
        artifact_dir=args.artifact_dir,
        table_dir=args.table_dir,
        source=args.source,
        prior_strength=args.prior_strength,
        recent_days=args.recent_days,
        recent_window_seconds=int(lane_style.attrs.get("recent_window_seconds", args.recent_days * 24 * 60 * 60)),
        pair_shrinkage_prior=args.pair_shrinkage_prior,
        minimum_pair_support=args.minimum_pair_support,
        observed_positions=observed_positions,
        observed_position_min_support=args.observed_position_min_support,
    )
    print(
        json.dumps(
            {
                "bronze_matches": int(len(bronze)),
                "silver_matches": int(len(matches)),
                "silver_team_rows": int(len(teams)),
                "silver_hero_rows": int(len(heroes)),
                "silver_pair_rows": int(len(pairs)),
                "gold_hero_rows": int(len(hero_meta)),
                "gold_pair_rows": int(len(pair_meta)),
                "observed_position_rows": int(len(observed_positions)),
                "observed_position_matches": int(
                    0 if observed_positions.empty else observed_positions["match_id"].nunique()
                ),
                "artifact_dir": str(args.artifact_dir),
                "table_dir": str(args.table_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
