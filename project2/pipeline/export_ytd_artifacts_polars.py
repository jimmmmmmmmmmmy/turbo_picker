"""Export YTD parquet-backed Databricks gold tables into app artifacts.

The serving app intentionally reads a frozen CSV/JSON bundle. This script keeps
that API/runtime contract while rebuilding the bundle from the S3/Databricks
parquet pipeline and doing the final small-table statistical enrichment in
Polars.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import requests

from project2.pipeline.build_turbo_meta_tables import (
    DEFAULT_MINIMUM_PAIR_SUPPORT,
    DEFAULT_OBSERVED_POSITION_MIN_SUPPORT,
    DEFAULT_PAIR_SHRINKAGE_PRIOR,
    DEFAULT_STYLE_HINT_WEIGHT,
    LANE_STYLE_TAGS,
    OPENDOTA_ROLE_STYLE_HINTS,
    binomial_p_value,
    fetch_hero_metadata,
)

POSITION_STYLES = ["position_1", "position_2", "position_3", "position_4", "position_5"]
LANE_STYLES = ["flex", *POSITION_STYLES]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def databricks_statement_frame(
    statement: str,
    *,
    host: str,
    token: str,
    warehouse_id: str,
    wait_timeout_seconds: int = 30,
) -> pl.DataFrame:
    host = host.rstrip("/")
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    response = requests.post(
        f"{host}/api/2.0/sql/statements/",
        headers=headers,
        json={
            "warehouse_id": warehouse_id,
            "statement": statement,
            "wait_timeout": f"{wait_timeout_seconds}s",
            "on_wait_timeout": "CONTINUE",
            "format": "JSON_ARRAY",
            "disposition": "INLINE",
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    statement_id = payload["statement_id"]
    while payload["status"]["state"] in {"PENDING", "RUNNING"}:
        time.sleep(3)
        payload = requests.get(
            f"{host}/api/2.0/sql/statements/{statement_id}",
            headers=headers,
            timeout=60,
        ).json()

    state = payload["status"]["state"]
    if state != "SUCCEEDED":
        raise RuntimeError(f"Databricks SQL statement failed: {payload['status']}")

    columns = [column["name"] for column in payload["manifest"]["schema"]["columns"]]
    result = payload.get("result", {})
    rows = list(result.get("data_array") or [])
    next_link = result.get("next_chunk_internal_link")
    while next_link:
        chunk_url = f"{host}{next_link}" if next_link.startswith("/") else next_link
        chunk = requests.get(chunk_url, headers=headers, timeout=60)
        chunk.raise_for_status()
        chunk_payload = chunk.json()
        chunk_result = chunk_payload.get("result", chunk_payload)
        rows.extend(chunk_result.get("data_array") or [])
        next_link = chunk_result.get("next_chunk_internal_link")

    return pl.DataFrame(rows, schema=columns, orient="row", infer_schema_length=None)


def cast_columns(frame: pl.DataFrame, casts: dict[str, pl.DataType]) -> pl.DataFrame:
    expressions = []
    for column, dtype in casts.items():
        if column in frame.columns:
            expressions.append(pl.col(column).cast(dtype, strict=False))
    return frame.with_columns(expressions) if expressions else frame


def hero_lookup_from_metadata(artifact_dir: Path) -> tuple[dict[int, str], dict[int, set[str]]]:
    metadata = fetch_hero_metadata()
    if metadata:
        return (
            {int(hero_id): str(meta["hero_name"]) for hero_id, meta in metadata.items()},
            {int(hero_id): {str(role) for role in meta.get("roles", [])} for hero_id, meta in metadata.items()},
        )

    fallback_path = artifact_dir / "hero_lookup.json"
    if fallback_path.exists():
        fallback = json.loads(fallback_path.read_text(encoding="utf-8"))
        return {int(hero_id): str(name) for hero_id, name in fallback.items()}, {}
    return {}, {}


def with_hero_names(frame: pl.DataFrame, hero_lookup: dict[int, str], *, id_column: str, name_column: str) -> pl.DataFrame:
    lookup_frame = pl.DataFrame(
        {
            id_column: list(hero_lookup.keys()),
            name_column: list(hero_lookup.values()),
        },
        schema={id_column: pl.Int64, name_column: pl.String},
    )
    return frame.join(lookup_frame, on=id_column, how="left").with_columns(
        pl.coalesce([pl.col(name_column), pl.lit("Hero ") + pl.col(id_column).cast(pl.String)]).alias(name_column)
    )


def add_wilson_interval(frame: pl.DataFrame, *, wins: str, matches: str, low: str, high: str) -> pl.DataFrame:
    z = 1.959963984540054
    z2 = z * z
    n = pl.col(matches).cast(pl.Float64)
    w = pl.col(wins).cast(pl.Float64)
    rate = w / n
    denominator = 1.0 + z2 / n
    center = rate + z2 / (2.0 * n)
    radius = z * ((rate * (1.0 - rate) / n) + z2 / (4.0 * n * n)).sqrt()
    return frame.with_columns(
        ((center - radius) / denominator).clip(0.0, 1.0).fill_nan(0.0).fill_null(0.0).alias(low),
        ((center + radius) / denominator).clip(0.0, 1.0).fill_nan(1.0).fill_null(1.0).alias(high),
    )


def add_binomial_p_values(
    frame: pl.DataFrame,
    *,
    wins: str,
    matches: str,
    baseline: str,
    output: str,
    two_sided: bool = False,
) -> pl.DataFrame:
    return frame.with_columns(
        pl.struct([wins, matches, baseline])
        .map_elements(
            lambda row: binomial_p_value(
                int(row[wins] or 0),
                int(row[matches] or 0),
                float(row[baseline] or 0.5),
                two_sided=two_sided,
            ),
            return_dtype=pl.Float64,
        )
        .alias(output)
    )


def add_group_bh(
    frame: pl.DataFrame,
    *,
    p_value_column: str,
    group_columns: list[str],
    output_column: str,
    n_tests: int | None = None,
) -> pl.DataFrame:
    indexed = frame.with_row_index("_row_id")
    adjusted_parts: list[pl.DataFrame] = []
    for group in indexed.partition_by(group_columns, maintain_order=False):
        p_values = group[p_value_column].fill_null(1.0).to_numpy().astype(float)
        order = np.argsort(p_values)
        test_count = float(max(int(n_tests or len(p_values)), len(p_values)))
        raw = p_values[order] * test_count / np.arange(1, len(p_values) + 1)
        adjusted_ordered = np.minimum.accumulate(raw[::-1])[::-1].clip(max=1.0)
        adjusted = np.empty_like(adjusted_ordered)
        adjusted[order] = adjusted_ordered
        adjusted_parts.append(pl.DataFrame({"_row_id": group["_row_id"], output_column: adjusted}))
    return indexed.join(pl.concat(adjusted_parts), on="_row_id", how="left").drop("_row_id")


def build_hero_meta(raw_hero: pl.DataFrame, hero_lookup: dict[int, str], *, prior_strength: float) -> pl.DataFrame:
    hero = cast_columns(
        raw_hero,
        {
            "rank_band": pl.String,
            "hero_id": pl.Int64,
            "matches": pl.Int64,
            "wins": pl.Int64,
            "recent_matches": pl.Int64,
            "recent_wins": pl.Int64,
            "baseline_win_rate": pl.Float64,
            "win_rate": pl.Float64,
            "smoothed_win_rate": pl.Float64,
            "recent_smoothed_win_rate": pl.Float64,
            "trend_pp": pl.Float64,
            "confidence": pl.String,
        },
    )
    hero = with_hero_names(hero, hero_lookup, id_column="hero_id", name_column="hero_name")
    hero = hero.with_columns(
        ((pl.col("win_rate") - pl.col("baseline_win_rate")) * 100.0).alias("win_rate_delta_pp"),
        (pl.col("recent_matches") / (pl.col("recent_matches") + prior_strength)).alias("trend_sample_weight"),
    ).with_columns((pl.col("trend_pp") * pl.col("trend_sample_weight")).alias("shrunk_trend_pp"))
    hero = add_wilson_interval(hero, wins="wins", matches="matches", low="win_rate_ci_low", high="win_rate_ci_high")
    hero = add_binomial_p_values(
        hero,
        wins="wins",
        matches="matches",
        baseline="baseline_win_rate",
        output="p_value_vs_baseline",
        two_sided=False,
    )
    hero = add_binomial_p_values(
        hero,
        wins="wins",
        matches="matches",
        baseline="baseline_win_rate",
        output="p_value_two_sided_vs_baseline",
        two_sided=True,
    )
    hero = hero.with_columns(pl.len().over("rank_band").alias("rank_band_hypotheses"))
    hero = add_group_bh(
        hero,
        p_value_column="p_value_vs_baseline",
        group_columns=["rank_band"],
        output_column="p_value_bh_fdr_rank_band",
    )
    hero = hero.with_columns(
        (pl.col("p_value_vs_baseline") * pl.col("rank_band_hypotheses")).clip(upper_bound=1.0).alias(
            "p_value_bonferroni_rank_band"
        )
    )
    hero = hero.with_columns(
        pl.when(
            (pl.col("p_value_bonferroni_rank_band") < 0.05)
            & (pl.col("win_rate_ci_low") > pl.col("baseline_win_rate"))
        )
        .then(pl.lit("rank_adjusted_significant"))
        .when((pl.col("p_value_vs_baseline") < 0.05) & (pl.col("win_rate_ci_low") > pl.col("baseline_win_rate")))
        .then(pl.lit("nominal_significant"))
        .otherwise(pl.lit("not_significant"))
        .alias("statistical_signal")
    )
    return hero.select(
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
    ).sort(["rank_band", "smoothed_win_rate"], descending=[False, True])


def build_pair_meta(
    raw_pair: pl.DataFrame,
    hero_lookup: dict[int, str],
    *,
    pair_shrinkage_prior: float,
    minimum_pair_support: int,
) -> pl.DataFrame:
    pair = cast_columns(
        raw_pair,
        {
            "rank_band": pl.String,
            "hero_id_1": pl.Int64,
            "hero_id_2": pl.Int64,
            "pair_matches": pl.Int64,
            "pair_wins": pl.Int64,
            "pair_win_rate": pl.Float64,
            "smoothed_pair_win_rate": pl.Float64,
            "expected_pair_baseline": pl.Float64,
            "synergy_delta_pp": pl.Float64,
        },
    )
    pair = pair.with_columns(
        pl.min_horizontal("hero_id_1", "hero_id_2").alias("_hero_id_1"),
        pl.max_horizontal("hero_id_1", "hero_id_2").alias("_hero_id_2"),
    ).with_columns(
        pl.col("_hero_id_1").alias("hero_id_1"),
        pl.col("_hero_id_2").alias("hero_id_2"),
        pl.col("synergy_delta_pp").alias("unshrunk_synergy_delta_pp"),
        (pl.col("pair_matches") / (pl.col("pair_matches") + pair_shrinkage_prior)).alias("pair_support_weight"),
        (pl.col("pair_matches") >= minimum_pair_support).alias("meets_minimum_support"),
    )
    pair = pair.with_columns(
        pl.when(pl.col("meets_minimum_support"))
        .then(pl.col("unshrunk_synergy_delta_pp") * pl.col("pair_support_weight"))
        .otherwise(0.0)
        .alias("synergy_delta_pp"),
        pl.when(pl.col("pair_matches") >= 100)
        .then(pl.lit("high"))
        .when(pl.col("pair_matches") >= 40)
        .then(pl.lit("medium"))
        .when(pl.col("pair_matches") >= minimum_pair_support)
        .then(pl.lit("low"))
        .otherwise(pl.lit("thin"))
        .alias("pair_confidence"),
    ).drop(["_hero_id_1", "_hero_id_2"])
    pair = with_hero_names(pair, hero_lookup, id_column="hero_id_1", name_column="hero_name_1")
    pair = with_hero_names(pair, hero_lookup, id_column="hero_id_2", name_column="hero_name_2")
    return pair.select(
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
    ).sort(["rank_band", "pair_matches", "synergy_delta_pp"], descending=[False, True, True])


def default_lane_rows(
    hero_meta: pl.DataFrame,
    hero_lookup: dict[int, str],
    hero_roles: dict[int, set[str]],
) -> pl.DataFrame:
    rank_bands = sorted(hero_meta["rank_band"].unique().to_list())
    hero_ids = sorted(int(hero_id) for hero_id in hero_meta["hero_id"].unique().to_list())
    rows: list[dict[str, Any]] = []
    for rank_band in rank_bands:
        for hero_id in hero_ids:
            roles = hero_roles.get(hero_id, set())
            for style in LANE_STYLES:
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
                rows.append(
                    {
                        "rank_band": rank_band,
                        "hero_id": hero_id,
                        "hero_name": hero_lookup.get(hero_id, f"Hero {hero_id}"),
                        "lane_style": style,
                        "fit_score": fit,
                        "source": source,
                        "evidence": "|".join(sorted(roles)) if roles else "no_role_metadata",
                        "observed_matches": 0,
                        "observed_wins": 0,
                        "observed_win_rate": None,
                        "observed_smoothed_win_rate": None,
                        "observed_style_baseline_win_rate": None,
                        "observed_pick_share": 0.0,
                        "observed_support_weight": 0.0,
                        "observed_position_delta_pp": None,
                        "observed_position_lcb_delta_pp": None,
                        "observed_position_ci_low": None,
                        "observed_position_ci_high": None,
                        "observed_position_p_value": None,
                        "observed_position_bh_fdr_p_value": None,
                        "observed_position_bonferroni_p_value": None,
                        "observed_position_signal": "not_observed",
                        "lane_style_confidence": "metadata",
                    }
                )
    return pl.DataFrame(rows)


def build_lane_style(
    hero_meta: pl.DataFrame,
    raw_observed: pl.DataFrame,
    hero_lookup: dict[int, str],
    hero_roles: dict[int, set[str]],
    *,
    observed_position_min_support: int,
    observed_prior_strength: float,
) -> pl.DataFrame:
    lane_fit = default_lane_rows(hero_meta, hero_lookup, hero_roles)
    if raw_observed.is_empty():
        return lane_fit

    observed = cast_columns(
        raw_observed,
        {
            "rank_band": pl.String,
            "hero_id": pl.Int64,
            "lane_style": pl.String,
            "observed_matches": pl.Int64,
            "observed_wins": pl.Int64,
            "style_baseline_win_rate": pl.Float64,
            "hero_observed_rows": pl.Int64,
            "observed_win_rate": pl.Float64,
            "observed_smoothed_win_rate": pl.Float64,
            "observed_pick_share": pl.Float64,
            "observed_position_delta_pp": pl.Float64,
            "lane_style_confidence": pl.String,
        },
    ).rename({"style_baseline_win_rate": "observed_style_baseline_win_rate"})
    observed = add_wilson_interval(
        observed,
        wins="observed_wins",
        matches="observed_matches",
        low="observed_position_ci_low",
        high="observed_position_ci_high",
    )
    observed = add_binomial_p_values(
        observed,
        wins="observed_wins",
        matches="observed_matches",
        baseline="observed_style_baseline_win_rate",
        output="observed_position_p_value",
        two_sided=False,
    )
    hero_count = int(hero_meta["hero_id"].n_unique())
    observed = add_group_bh(
        observed,
        p_value_column="observed_position_p_value",
        group_columns=["rank_band", "lane_style"],
        output_column="observed_position_bh_fdr_p_value",
        n_tests=hero_count,
    )
    observed = observed.with_columns(
        (pl.col("observed_position_p_value") * hero_count).clip(upper_bound=1.0).alias(
            "observed_position_bonferroni_p_value"
        ),
        (
            (pl.col("observed_position_ci_low") - pl.col("observed_style_baseline_win_rate")) * 100.0
        ).alias("observed_position_lcb_delta_pp"),
        (pl.col("observed_matches") / (pl.col("observed_matches") + observed_prior_strength)).alias(
            "observed_support_weight"
        ),
    )
    observed = observed.with_columns(
        pl.when(pl.col("observed_matches") < observed_position_min_support)
        .then(pl.lit("thin"))
        .when(
            (pl.col("observed_position_bh_fdr_p_value") < 0.05)
            & (pl.col("observed_position_ci_low") > pl.col("observed_style_baseline_win_rate"))
        )
        .then(pl.lit("position_adjusted_significant"))
        .when(
            (pl.col("observed_position_p_value") < 0.05)
            & (pl.col("observed_position_ci_low") > pl.col("observed_style_baseline_win_rate"))
        )
        .then(pl.lit("position_nominal_significant"))
        .otherwise(pl.lit("not_significant"))
        .alias("observed_position_signal")
    )
    usage_component = (pl.col("observed_pick_share") / 0.45).clip(0.0, 1.0)
    win_component = (
        (pl.col("observed_smoothed_win_rate") - pl.col("observed_style_baseline_win_rate")) / 0.08
    ).clip(-1.0, 1.0)
    observed = observed.with_columns(
        (
            0.50
            + pl.col("observed_support_weight") * (0.14 * usage_component + 0.06 * win_component)
        )
        .clip(0.42, 0.72)
        .alias("observed_fit_score"),
        pl.when(pl.col("observed_matches") >= observed_position_min_support)
        .then(pl.lit("observed_position"))
        .otherwise(pl.lit("observed_position_thin"))
        .alias("observed_source"),
        pl.when(pl.col("observed_matches") >= 150)
        .then(pl.lit("high"))
        .when(pl.col("observed_matches") >= observed_position_min_support)
        .then(pl.lit("medium"))
        .when(pl.col("observed_matches") > 0)
        .then(pl.lit("thin"))
        .otherwise(pl.lit("none"))
        .alias("observed_confidence"),
    )

    observed_columns = [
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
    ]
    join_columns = ["rank_band", "hero_id", "lane_style"]
    lane_fit = lane_fit.join(
        observed.select(
            join_columns + observed_columns + ["observed_fit_score", "observed_source", "observed_confidence"]
        ),
        on=join_columns,
        how="left",
        suffix="_actual",
    )
    updates = []
    for column in observed_columns:
        actual = f"{column}_actual"
        if actual in lane_fit.columns:
            updates.append(pl.coalesce([pl.col(actual), pl.col(column)]).alias(column))
    if updates:
        lane_fit = lane_fit.with_columns(updates).drop([f"{column}_actual" for column in observed_columns])

    has_observed = pl.col("observed_fit_score").is_not_null()
    lane_fit = lane_fit.with_columns(
        pl.when(has_observed).then(pl.col("observed_fit_score")).otherwise(pl.col("fit_score")).alias("fit_score"),
        pl.when(has_observed).then(pl.col("observed_source")).otherwise(pl.col("source")).alias("source"),
        pl.when(has_observed)
        .then(pl.col("observed_confidence"))
        .otherwise(pl.col("lane_style_confidence"))
        .alias("lane_style_confidence"),
        pl.when(has_observed)
        .then(
            pl.lit("observed_player_position:")
            + pl.col("observed_matches").fill_null(0).cast(pl.Int64).cast(pl.String)
            + pl.lit("_matches")
        )
        .otherwise(pl.col("evidence"))
        .alias("evidence"),
    ).drop(["observed_fit_score", "observed_source", "observed_confidence"])
    return lane_fit.sort(["rank_band", "hero_id", "lane_style"])


def rank_band_expr() -> pl.Expr:
    return (
        pl.when(pl.col("avg_rank_tier").is_null())
        .then(pl.lit("all"))
        .when(pl.col("avg_rank_tier") < 30)
        .then(pl.lit("herald_guardian"))
        .when(pl.col("avg_rank_tier") < 50)
        .then(pl.lit("crusader_archon"))
        .when(pl.col("avg_rank_tier") < 70)
        .then(pl.lit("legend_ancient"))
        .otherwise(pl.lit("divine_immortal"))
    )


def build_observed_from_player_rows(
    *,
    player_parquet_dir: Path,
    bronze_parquet_dir: Path,
    prior_strength: float,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Build observed position gold rows from lean STRATZ player-result parquet."""

    player_glob = str(player_parquet_dir / "**" / "*.parquet")
    players = (
        pl.scan_parquet(player_glob)
        .select(
            pl.col("match_id").cast(pl.Int64),
            pl.col("hero_id").cast(pl.Int64),
            pl.col("win").cast(pl.Int64).alias("team_win"),
            pl.col("farm_position").cast(pl.Int64),
        )
        .filter(
            pl.col("match_id").is_not_null()
            & pl.col("hero_id").is_not_null()
            & pl.col("team_win").is_not_null()
            & pl.col("farm_position").is_between(1, 5)
        )
        .with_columns((pl.lit("position_") + pl.col("farm_position").cast(pl.String)).alias("lane_style"))
    )

    if bronze_parquet_dir.exists():
        rank_lookup = (
            pl.scan_parquet(str(bronze_parquet_dir / "**" / "*.parquet"))
            .select(
                pl.col("match_id").cast(pl.Int64),
                pl.col("avg_rank_tier").cast(pl.Float64, strict=False),
            )
            .unique(subset=["match_id"])
            .with_columns(rank_band_expr().alias("source_rank_band"))
            .select("match_id", "source_rank_band")
        )
        observed_positions = players.join(rank_lookup, on="match_id", how="left").with_columns(
            pl.coalesce([pl.col("source_rank_band"), pl.lit("all")]).alias("rank_band")
        )
    else:
        observed_positions = players.with_columns(pl.lit("all").alias("rank_band"))

    observed_positions = observed_positions.select(
        "match_id",
        "rank_band",
        "hero_id",
        "team_win",
        "lane_style",
    )
    observed_counts = observed_positions.select(
        pl.len().alias("observed_position_player_rows"),
        pl.col("match_id").n_unique().alias("observed_position_matches"),
    ).collect()

    observed_eval = pl.concat(
        [
            observed_positions,
            observed_positions.with_columns(pl.lit("all").alias("rank_band")),
        ]
    ).unique(subset=["match_id", "rank_band", "hero_id", "lane_style"])

    style_baseline = observed_eval.group_by("rank_band", "lane_style").agg(
        pl.len().alias("style_rows"),
        pl.col("team_win").sum().alias("style_wins"),
    ).with_columns((pl.col("style_wins") / pl.col("style_rows")).alias("style_baseline_win_rate"))
    hero_totals = observed_eval.group_by("rank_band", "hero_id").agg(pl.len().alias("hero_observed_rows"))
    observed_fit = (
        observed_eval.group_by("rank_band", "hero_id", "lane_style")
        .agg(
            pl.len().alias("observed_matches"),
            pl.col("team_win").sum().alias("observed_wins"),
        )
        .join(style_baseline.select("rank_band", "lane_style", "style_baseline_win_rate"), on=["rank_band", "lane_style"])
        .join(hero_totals, on=["rank_band", "hero_id"])
        .with_columns(
            (pl.col("observed_wins") / pl.col("observed_matches")).alias("observed_win_rate"),
            (
                (pl.col("observed_wins") + prior_strength * pl.col("style_baseline_win_rate"))
                / (pl.col("observed_matches") + prior_strength)
            ).alias("observed_smoothed_win_rate"),
            (pl.col("observed_matches") / pl.col("hero_observed_rows")).alias("observed_pick_share"),
        )
        .with_columns(
            ((pl.col("observed_smoothed_win_rate") - pl.col("style_baseline_win_rate")) * 100.0).alias(
                "observed_position_delta_pp"
            ),
            pl.when(pl.col("observed_matches") >= 250)
            .then(pl.lit("high"))
            .when(pl.col("observed_matches") >= 100)
            .then(pl.lit("medium"))
            .when(pl.col("observed_matches") >= 40)
            .then(pl.lit("low"))
            .otherwise(pl.lit("thin"))
            .alias("lane_style_confidence"),
        )
        .collect()
    )
    counts = {
        "observed_position_player_rows": int(observed_counts["observed_position_player_rows"][0]),
        "observed_position_matches": int(observed_counts["observed_position_matches"][0]),
    }
    return observed_fit, counts


def build_validation_team_sample(
    *,
    bronze_parquet_dir: Path,
    output_path: Path,
    match_limit: int,
) -> dict[str, Any]:
    parquet_glob = str(bronze_parquet_dir / "**" / "*.parquet")
    valid_matches = (
        pl.scan_parquet(parquet_glob)
        .unique(subset=["match_id"])
        .with_columns(
            pl.col("radiant_team").str.json_decode(pl.List(pl.Int64)).alias("radiant_team_ids"),
            pl.col("dire_team").str.json_decode(pl.List(pl.Int64)).alias("dire_team_ids"),
            pl.col("avg_rank_tier").cast(pl.Float64, strict=False),
            rank_band_expr().alias("rank_band"),
            pl.col("match_id").hash(seed=42).alias("_sample_hash"),
        )
        .filter(
            (pl.col("radiant_team_ids").list.len() == 5)
            & (pl.col("dire_team_ids").list.len() == 5)
            & (pl.col("radiant_team_ids").list.n_unique() == 5)
            & (pl.col("dire_team_ids").list.n_unique() == 5)
        )
        .sort("_sample_hash")
        .limit(match_limit)
        .collect()
        .drop("_sample_hash")
    )
    radiant = valid_matches.select(
        pl.col("match_id"),
        (pl.col("match_id").cast(pl.String) + pl.lit(":radiant")).alias("team_id"),
        pl.col("start_time"),
        pl.col("avg_rank_tier"),
        pl.col("rank_band"),
        pl.lit("radiant").alias("side"),
        pl.col("radiant_win").cast(pl.Int64).alias("team_win"),
        pl.col("radiant_team_ids").alias("hero_ids"),
    )
    dire = valid_matches.select(
        pl.col("match_id"),
        (pl.col("match_id").cast(pl.String) + pl.lit(":dire")).alias("team_id"),
        pl.col("start_time"),
        pl.col("avg_rank_tier"),
        pl.col("rank_band"),
        pl.lit("dire").alias("side"),
        (~pl.col("radiant_win")).cast(pl.Int64).alias("team_win"),
        pl.col("dire_team_ids").alias("hero_ids"),
    )
    teams = pl.concat([radiant, dire]).sort(["match_id", "side"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    teams.write_parquet(output_path)
    return {
        "validation_team_table": str(output_path),
        "sample_matches": int(valid_matches.height),
        "sample_team_rows": int(teams.height),
    }


def export_artifacts(
    *,
    hero_meta: pl.DataFrame,
    pair_meta: pl.DataFrame,
    lane_style: pl.DataFrame,
    artifact_dir: Path,
    table_dir: Path,
    hero_lookup: dict[int, str],
    counts: dict[str, int],
    data_window: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    hero_meta.write_parquet(table_dir / "gold_hero_meta.parquet")
    pair_meta.write_parquet(table_dir / "gold_hero_pair_synergy.parquet")
    lane_style.write_parquet(table_dir / "gold_lane_style_fit.parquet")
    hero_meta.write_csv(artifact_dir / "hero_meta.csv")
    pair_meta.write_csv(artifact_dir / "hero_pair_synergy.csv")
    lane_style.write_csv(artifact_dir / "hero_lane_style_tags.csv")
    write_json(
        artifact_dir / "hero_lookup.json",
        {
            str(int(row["hero_id"])): str(row["hero_name"])
            for row in hero_meta.select(["hero_id", "hero_name"]).unique().to_dicts()
        },
    )

    model_config = {
        "model_name": "turbo_meta_picker_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_window": data_window,
        "rank_bands": sorted(hero_meta["rank_band"].unique().to_list()),
        "lane_styles": LANE_STYLES,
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
        "team_context_sort_weights": {
            "ally_synergy": 0.75,
            "hero_strength": 0.20,
            "recent_trend": 0.05,
            "lane_style_fit": 0.0,
        },
        "minimum_positive_team_synergy_pp": 0.25,
        "component_scales": {
            "hero_strength_pp": 8.0,
            "recent_trend_pp": 5.0,
            "ally_synergy_pp": 5.0,
        },
        "score_center": 0.50,
        "score_spread": 0.10,
        "hero_rank_fallback_prior": 150.0,
        "prior_strength": args.prior_strength,
        "recent_window_days": args.recent_days,
        "recent_window_seconds": args.recent_days * 24 * 60 * 60,
        "recent_window_method": "databricks_gold_recent_days",
        "pair_shrinkage_prior": args.pair_shrinkage_prior,
        "minimum_pair_support": args.minimum_pair_support,
        "all_band_pair_minimum_support": max(30, args.minimum_pair_support),
        "observed_position_rows": counts.get("observed_position_player_rows", 0),
        "observed_position_matches": counts.get("observed_position_matches", 0),
        "observed_position_min_support": args.observed_position_min_support,
        "observed_position_min_pick_share": 0.10,
        "observed_position_max_penalty": 0.065,
        "observed_position_strength_scale_pp": 8.0,
        "observed_position_fdr_alpha": 0.05,
        "observed_position_nominal_alpha": 0.05,
        "observed_position_non_significant_pool_penalty": 0.08,
        "position_signal_required_for_positive_boost": True,
        "position_view_global_strength_discount": 0.65,
        "score_formula": "rank_aware_position_significance_gated_additive_v4",
        "team_context_sort_formula": "supported_positive_pair_synergy_first_v2",
    }
    write_json(artifact_dir / "recommendation_model.json", model_config)

    model_card = {
        "name": "Turbo Meta Picker",
        "framing": "Quick-pick Turbo hero recommendation, not a draft assistant.",
        "data_source": "S3 parquet OpenDota public Turbo seed plus STRATZ observed-position parquet, transformed through Databricks/local artifact export.",
        "database_layer": "S3 bronze parquet plus Databricks Delta/Parquet medallion tables; local artifact bundle is read-only serving cache.",
        "row_counts": {
            "bronze_matches": counts.get("bronze_matches", 0),
            "silver_matches": counts.get("silver_matches", 0),
            "silver_team_rows": counts.get("silver_team_rows", 0),
            "silver_hero_rows": counts.get("silver_hero_rows", 0),
            "silver_pair_rows": counts.get("silver_pair_rows", 0),
            "observed_position_player_rows": counts.get("observed_position_player_rows", 0),
            "observed_position_matches": counts.get("observed_position_matches", 0),
            "gold_hero_rows": int(hero_meta.height),
            "gold_pair_rows": int(pair_meta.height),
            "gold_lane_style_rows": int(lane_style.height),
        },
        "limitations": [
            "The current STRATZ observed-position evidence covers the completed May player-result enrichment, excluding any permanent no-payload STRATZ match IDs.",
            "The current parquet seed spans the observed May OpenDota window in the backfill summary; it should not be described as complete YTD coverage until the January-April backfill finishes.",
            "Farm-position fit uses observed STRATZ player position rows by rank band when available, with all-rank fallback.",
            "Positive farm-position score boosts require one-sided binomial significance against the farm-position baseline after BH FDR correction within rank band and position.",
            "Hero-rank support includes Wilson confidence intervals and p-values against the rank-band baseline, adjusted within rank band.",
            "Ally-pair effects are support-thresholded and shrunk toward zero; team-comp mode sorts supported positive synergy ahead of generic solo strength.",
            "The served score is a ranking index for quick picks, not a calibrated single-match win probability.",
            "Recommendations are public-meta estimates from recent public Turbo matches, not guarantees for a single lobby.",
        ],
    }
    write_json(artifact_dir / "model_card.json", model_card)
    write_json(
        artifact_dir / "sample_recommend_request.json",
        {
            "rank_band": "legend_ancient",
            "lane_style": "position_2",
            "ally_heroes": [20, 53],
            "excluded_heroes": [76],
            "top_k": 10,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YTD Project 2 artifacts with Polars.")
    parser.add_argument("--artifact-dir", type=Path, default=Path("project2/app/artifacts"))
    parser.add_argument("--table-dir", type=Path, default=Path("project2/sample_data/medallion_ytd"))
    parser.add_argument("--catalog", default="workspace")
    parser.add_argument("--schema", default="turbo_meta_picker")
    parser.add_argument("--warehouse-id", default="0801c31361edadce")
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--recent-days", type=int, default=7)
    parser.add_argument("--pair-shrinkage-prior", type=float, default=DEFAULT_PAIR_SHRINKAGE_PRIOR)
    parser.add_argument("--minimum-pair-support", type=int, default=DEFAULT_MINIMUM_PAIR_SUPPORT)
    parser.add_argument("--observed-position-min-support", type=int, default=DEFAULT_OBSERVED_POSITION_MIN_SUPPORT)
    parser.add_argument(
        "--backfill-summary",
        type=Path,
        default=Path("project2/sample_data/stratz_ytd_backfill/backfill_final_summary.json"),
    )
    parser.add_argument(
        "--bronze-parquet-dir",
        type=Path,
        default=Path("project2/sample_data/stratz_ytd_backfill/opendota_turbo_ytd_matches_parquet"),
    )
    parser.add_argument(
        "--observed-player-parquet-dir",
        type=Path,
        default=None,
        help="Optional lean STRATZ player-result parquet dir. When present, overrides Databricks observed-position gold.",
    )
    parser.add_argument(
        "--validation-team-table",
        type=Path,
        default=Path("project2/sample_data/medallion_ytd/silver_turbo_team_matches_sample.parquet"),
    )
    parser.add_argument("--validation-match-limit", type=int, default=160000)
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("project2/infra_notes/ytd_artifact_rebuild_summary.json"),
    )
    args = parser.parse_args()

    host = os.environ.get("DATABRICKS_HOST", "")
    token = os.environ.get("DATABRICKS_TOKEN", "")
    if not host or not token:
        raise RuntimeError("DATABRICKS_HOST and DATABRICKS_TOKEN are required.")

    table_prefix = f"{args.catalog}.{args.schema}"
    hero_lookup, hero_roles = hero_lookup_from_metadata(args.artifact_dir)
    raw_hero = databricks_statement_frame(
        f"SELECT * FROM {table_prefix}.gold_hero_meta",
        host=host,
        token=token,
        warehouse_id=args.warehouse_id,
    )
    raw_pair = databricks_statement_frame(
        f"SELECT * FROM {table_prefix}.gold_hero_pair_synergy",
        host=host,
        token=token,
        warehouse_id=args.warehouse_id,
    )
    raw_observed = databricks_statement_frame(
        f"SELECT * FROM {table_prefix}.gold_observed_position_fit",
        host=host,
        token=token,
        warehouse_id=args.warehouse_id,
    )
    count_rows = databricks_statement_frame(
        f"""
        SELECT
          (SELECT COUNT(*) FROM {table_prefix}.bronze_opendota_public_turbo_matches) AS bronze_matches,
          (SELECT COUNT(*) FROM {table_prefix}.silver_turbo_matches) AS silver_matches,
          (SELECT COUNT(*) FROM {table_prefix}.silver_turbo_team_matches) AS silver_team_rows,
          (SELECT COUNT(*) FROM {table_prefix}.silver_turbo_hero_matches) AS silver_hero_rows,
          (SELECT COUNT(*) FROM {table_prefix}.silver_turbo_hero_pairs) AS silver_pair_rows,
          (SELECT COUNT(*) FROM {table_prefix}.bronze_stratz_observed_positions) AS observed_position_player_rows,
          (SELECT COUNT(DISTINCT match_id) FROM {table_prefix}.bronze_stratz_observed_positions) AS observed_position_matches,
          (SELECT MIN(start_time) FROM {table_prefix}.bronze_opendota_public_turbo_matches) AS min_start_time,
          (SELECT MAX(start_time) FROM {table_prefix}.bronze_opendota_public_turbo_matches) AS max_start_time
        """,
        host=host,
        token=token,
        warehouse_id=args.warehouse_id,
    )
    counts_record = count_rows.to_dicts()[0]
    counts = {
        key: int(counts_record[key])
        for key in [
            "bronze_matches",
            "silver_matches",
            "silver_team_rows",
            "silver_hero_rows",
            "silver_pair_rows",
            "observed_position_player_rows",
            "observed_position_matches",
        ]
    }
    observed_source = f"{table_prefix} gold tables from S3 parquet STRATZ/OpenDota backfill"
    if args.observed_player_parquet_dir and args.observed_player_parquet_dir.exists():
        raw_observed, observed_counts = build_observed_from_player_rows(
            player_parquet_dir=args.observed_player_parquet_dir,
            bronze_parquet_dir=args.bronze_parquet_dir,
            prior_strength=args.prior_strength,
        )
        counts.update(observed_counts)
        observed_source = (
            f"{table_prefix} hero/pair gold plus local STRATZ player-result parquet observed-position export"
        )
    min_start = int(counts_record["min_start_time"])
    max_start = int(counts_record["max_start_time"])
    backfill_summary = read_json_if_exists(args.backfill_summary)
    data_window = {
        "start_utc": datetime.fromtimestamp(min_start, tz=timezone.utc).isoformat(),
        "end_utc": datetime.fromtimestamp(max_start, tz=timezone.utc).isoformat(),
        "matches": counts["bronze_matches"],
        "source": observed_source,
        "databricks_run_id": backfill_summary.get("databricks_submission", {}).get("run_id"),
        "backfill_summary": str(args.backfill_summary),
    }

    hero_meta = build_hero_meta(raw_hero, hero_lookup, prior_strength=args.prior_strength)
    pair_meta = build_pair_meta(
        raw_pair,
        hero_lookup,
        pair_shrinkage_prior=args.pair_shrinkage_prior,
        minimum_pair_support=args.minimum_pair_support,
    )
    lane_style = build_lane_style(
        hero_meta,
        raw_observed,
        hero_lookup,
        hero_roles,
        observed_position_min_support=args.observed_position_min_support,
        observed_prior_strength=args.prior_strength,
    )
    export_artifacts(
        hero_meta=hero_meta,
        pair_meta=pair_meta,
        lane_style=lane_style,
        artifact_dir=args.artifact_dir,
        table_dir=args.table_dir,
        hero_lookup=hero_lookup,
        counts=counts,
        data_window=data_window,
        args=args,
    )

    validation_summary = {}
    if args.bronze_parquet_dir.exists() and args.validation_match_limit > 0:
        validation_summary = build_validation_team_sample(
            bronze_parquet_dir=args.bronze_parquet_dir,
            output_path=args.validation_team_table,
            match_limit=args.validation_match_limit,
        )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_dir": str(args.artifact_dir),
        "table_dir": str(args.table_dir),
        "counts": counts,
        "data_window": data_window,
        "gold_outputs": {
            "hero_meta_rows": int(hero_meta.height),
            "pair_meta_rows": int(pair_meta.height),
            "lane_style_rows": int(lane_style.height),
            "position_adjusted_significant_rows": int(
                lane_style.filter(pl.col("observed_position_signal") == "position_adjusted_significant").height
            ),
        },
        "validation_sample": validation_summary,
    }
    write_json(args.summary_output, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
