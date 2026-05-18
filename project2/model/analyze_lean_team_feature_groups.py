"""Evaluate lean-data team model feature groups for Turbo Meta Picker.

This script uses the 2.6M-match lean parquet dataset:

- match_id
- start_time
- avg_rank_tier / rank band
- radiant/dire hero IDs
- match winner

It intentionally avoids richer timeline fields. The goal is to test which
team-dynamics signals are defensible from lean composition data alone before
adding any player-facing labels to the app.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


RANK_BANDS = ("all", "herald_guardian", "crusader_archon", "legend_ancient", "divine_immortal")
POSITION_STYLES = ("position_1", "position_2", "position_3", "position_4", "position_5")


@dataclass(frozen=True)
class TeamArrays:
    match_ids: np.ndarray
    team_ids: np.ndarray
    start_time: np.ndarray
    rank_idx: np.ndarray
    side: np.ndarray
    y: np.ndarray
    heroes: np.ndarray


@dataclass(frozen=True)
class Priors:
    hero_delta_pp: np.ndarray
    pair_synergy_pp: np.ndarray
    pair_count: np.ndarray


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


def load_team_arrays(parquet_dir: Path, *, max_matches: int = 0) -> TeamArrays:
    paths = sorted(parquet_dir.glob("dt=*/part-*.parquet"))
    if not paths:
        raise SystemExit(f"No parquet files found under {parquet_dir}")

    lf = (
        pl.scan_parquet([str(path) for path in paths])
        .select(
            pl.col("match_id").cast(pl.Int64),
            pl.col("start_time").cast(pl.Int64),
            pl.col("avg_rank_tier").cast(pl.Float64),
            pl.col("radiant_win").cast(pl.Boolean),
            pl.col("radiant_team").str.json_decode(pl.List(pl.Int64)).alias("radiant_team"),
            pl.col("dire_team").str.json_decode(pl.List(pl.Int64)).alias("dire_team"),
        )
        .drop_nulls(["match_id", "radiant_win", "radiant_team", "dire_team"])
        .unique(subset=["match_id"], keep="first")
        .with_columns(rank_band_expr().alias("rank_band"))
        .sort("match_id")
    )
    if max_matches > 0:
        lf = lf.head(max_matches)
    matches = lf.collect()
    if matches.is_empty():
        raise SystemExit("No usable lean match rows after parsing parquet.")

    rank_map = {rank: index for index, rank in enumerate(RANK_BANDS)}
    n = matches.height
    radiant_heroes = np.asarray(matches["radiant_team"].to_list(), dtype=np.int16)
    dire_heroes = np.asarray(matches["dire_team"].to_list(), dtype=np.int16)
    if radiant_heroes.shape != (n, 5) or dire_heroes.shape != (n, 5):
        raise SystemExit(
            f"Expected 5 heroes per side; got radiant {radiant_heroes.shape}, dire {dire_heroes.shape}"
        )

    match_ids_one_side = matches["match_id"].to_numpy().astype(np.int64)
    start_time_one_side = matches["start_time"].to_numpy().astype(np.int64)
    radiant_win = matches["radiant_win"].to_numpy().astype(bool)
    rank_one_side = np.asarray([rank_map[str(rank)] for rank in matches["rank_band"].to_list()], dtype=np.int8)

    match_ids = np.concatenate([match_ids_one_side, match_ids_one_side])
    team_ids = np.concatenate([match_ids_one_side * 2, match_ids_one_side * 2 + 1])
    start_time = np.concatenate([start_time_one_side, start_time_one_side])
    rank_idx = np.concatenate([rank_one_side, rank_one_side])
    side = np.concatenate([np.ones(n, dtype=np.int8), np.zeros(n, dtype=np.int8)])
    y = np.concatenate([radiant_win.astype(np.int8), (~radiant_win).astype(np.int8)])
    heroes = np.vstack([radiant_heroes, dire_heroes]).astype(np.int16)
    return TeamArrays(
        match_ids=match_ids,
        team_ids=team_ids,
        start_time=start_time,
        rank_idx=rank_idx,
        side=side,
        y=y,
        heroes=heroes,
    )


def split_by_match_id(match_ids: np.ndarray, *, test_modulus: int, test_remainder: int) -> tuple[np.ndarray, np.ndarray]:
    test_mask = (match_ids % test_modulus) == test_remainder
    return ~test_mask, test_mask


def load_position_profiles(artifact_dir: Path, hero_ids: np.ndarray) -> dict[str, np.ndarray]:
    lane = pd.read_csv(artifact_dir / "hero_lane_style_tags.csv")
    lane = lane[(lane["rank_band"].astype(str) == "all") & (lane["lane_style"].isin(POSITION_STYLES))].copy()
    lane["observed_matches"] = pd.to_numeric(lane["observed_matches"], errors="coerce").fillna(0.0)
    lane["observed_pick_share"] = pd.to_numeric(lane["observed_pick_share"], errors="coerce").fillna(0.0)
    lane["observed_support_weight"] = pd.to_numeric(lane["observed_support_weight"], errors="coerce").fillna(0.0)

    max_hero_id = int(max(hero_ids.max(), lane["hero_id"].max())) + 1
    primary_position = np.zeros(max_hero_id, dtype=np.int8)
    primary_pick_share = np.zeros(max_hero_id, dtype=np.float32)
    position_entropy = np.zeros(max_hero_id, dtype=np.float32)
    position_coverage = np.zeros(max_hero_id, dtype=np.float32)
    position_support = np.zeros(max_hero_id, dtype=np.float32)

    for hero_id, rows in lane.groupby("hero_id"):
        by_position = rows.set_index("lane_style")
        shares = np.asarray([float(by_position.get("observed_pick_share", {}).get(pos, 0.0)) for pos in POSITION_STYLES])
        supports = np.asarray([float(by_position.get("observed_support_weight", {}).get(pos, 0.0)) for pos in POSITION_STYLES])
        matches = np.asarray([float(by_position.get("observed_matches", {}).get(pos, 0.0)) for pos in POSITION_STYLES])
        if matches.sum() <= 0:
            continue
        best = int(matches.argmax())
        primary_position[int(hero_id)] = best + 1
        primary_pick_share[int(hero_id)] = float(shares[best])
        position_support[int(hero_id)] = float(supports[best])
        total = shares.sum()
        if total > 0:
            probs = shares / total
            probs = probs[probs > 0]
            position_entropy[int(hero_id)] = float(-(probs * np.log(probs)).sum() / np.log(len(POSITION_STYLES)))
            position_coverage[int(hero_id)] = float((shares >= 0.10).sum())

    return {
        "primary_position": primary_position,
        "primary_pick_share": primary_pick_share,
        "position_entropy": position_entropy,
        "position_coverage": position_coverage,
        "position_support": position_support,
    }


def build_train_priors(
    arrays: TeamArrays,
    train_mask: np.ndarray,
    *,
    max_hero_id: int,
    prior_strength: float,
    pair_shrinkage_prior: float,
) -> Priors:
    rank_count = len(RANK_BANDS)
    hero_count = np.zeros((rank_count, max_hero_id), dtype=np.float64)
    hero_wins = np.zeros((rank_count, max_hero_id), dtype=np.float64)
    pair_count = np.zeros((rank_count, max_hero_id, max_hero_id), dtype=np.float64)
    pair_wins = np.zeros((rank_count, max_hero_id, max_hero_id), dtype=np.float64)
    baseline = np.zeros(rank_count, dtype=np.float64)
    baseline_count = np.zeros(rank_count, dtype=np.float64)

    train_indices = np.flatnonzero(train_mask)
    for idx in train_indices:
        ranks = (0, int(arrays.rank_idx[idx]))
        heroes = [int(hero_id) for hero_id in arrays.heroes[idx]]
        win = float(arrays.y[idx])
        for rank in ranks:
            baseline[rank] += win
            baseline_count[rank] += 1.0
            for hero_id in heroes:
                hero_count[rank, hero_id] += 1.0
                hero_wins[rank, hero_id] += win
            for left_index in range(4):
                hero_id_1 = heroes[left_index]
                for right_index in range(left_index + 1, 5):
                    hero_id_2 = heroes[right_index]
                    low, high = sorted((hero_id_1, hero_id_2))
                    pair_count[rank, low, high] += 1.0
                    pair_wins[rank, low, high] += win

    baseline = np.divide(baseline, baseline_count, out=np.full_like(baseline, 0.5), where=baseline_count > 0)
    hero_rate = (hero_wins + prior_strength * baseline[:, None]) / (hero_count + prior_strength)
    hero_delta_pp = (hero_rate - baseline[:, None]) * 100.0
    pair_rate = (pair_wins + prior_strength * baseline[:, None, None]) / (pair_count + prior_strength)
    expected_pair = (hero_rate[:, :, None] + hero_rate[:, None, :]) / 2.0
    raw_pair_delta = (pair_rate - expected_pair) * 100.0
    pair_weight = pair_count / (pair_count + pair_shrinkage_prior)
    pair_synergy_pp = raw_pair_delta * pair_weight
    return Priors(hero_delta_pp=hero_delta_pp, pair_synergy_pp=pair_synergy_pp, pair_count=pair_count)


def hero_sparse(heroes: np.ndarray, *, max_hero_id: int) -> sparse.csr_matrix:
    n = heroes.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int32), 5)
    cols = heroes.reshape(-1).astype(np.int32)
    data = np.ones(rows.shape[0], dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, max_hero_id), dtype=np.float32)


def hero_rank_sparse(heroes: np.ndarray, rank_idx: np.ndarray, *, max_hero_id: int) -> sparse.csr_matrix:
    n = heroes.shape[0]
    rows = np.repeat(np.arange(n, dtype=np.int32), 5)
    cols = (np.repeat(rank_idx.astype(np.int32), 5) * max_hero_id) + heroes.reshape(-1).astype(np.int32)
    data = np.ones(rows.shape[0], dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, len(RANK_BANDS) * max_hero_id), dtype=np.float32)


def side_sparse(side: np.ndarray) -> sparse.csr_matrix:
    return sparse.csr_matrix(side.astype(np.float32).reshape(-1, 1))


def rank_sparse(rank_idx: np.ndarray) -> sparse.csr_matrix:
    n = rank_idx.shape[0]
    rows = np.arange(n, dtype=np.int32)
    cols = rank_idx.astype(np.int32)
    data = np.ones(n, dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, len(RANK_BANDS)), dtype=np.float32)


def build_position_features(heroes: np.ndarray, profiles: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
    primary = profiles["primary_position"][heroes]
    pick_share = profiles["primary_pick_share"][heroes]
    entropy = profiles["position_entropy"][heroes]
    support = profiles["position_support"][heroes]
    coverage = profiles["position_coverage"][heroes]

    counts = np.column_stack([(primary == index).sum(axis=1) for index in range(1, 6)]).astype(np.float32)
    duplicate_positions = np.maximum(counts - 1.0, 0.0).sum(axis=1).astype(np.float32)
    missing_positions = (counts == 0).sum(axis=1).astype(np.float32)
    core_count = counts[:, :3].sum(axis=1).astype(np.float32)
    support_count = counts[:, 3:].sum(axis=1).astype(np.float32)
    features = np.column_stack(
        [
            counts,
            duplicate_positions,
            missing_positions,
            core_count,
            support_count,
            pick_share.mean(axis=1),
            pick_share.min(axis=1),
            entropy.mean(axis=1),
            coverage.mean(axis=1),
            support.mean(axis=1),
        ]
    ).astype(np.float32)
    names = [
        *[f"primary_{position}_count" for position in POSITION_STYLES],
        "duplicate_primary_positions",
        "missing_primary_positions",
        "core_primary_count",
        "support_primary_count",
        "avg_primary_pick_share",
        "min_primary_pick_share",
        "avg_position_entropy",
        "avg_position_coverage",
        "avg_position_support",
    ]
    return features, names


def lookup_pair(
    priors: Priors,
    rank: int,
    hero_id_1: int,
    hero_id_2: int,
    *,
    minimum_support: int,
    rank_aware: bool,
) -> tuple[float, float]:
    low, high = sorted((int(hero_id_1), int(hero_id_2)))
    if rank_aware and priors.pair_count[rank, low, high] >= minimum_support:
        return float(priors.pair_synergy_pp[rank, low, high]), float(priors.pair_count[rank, low, high])
    if priors.pair_count[0, low, high] >= minimum_support:
        return float(priors.pair_synergy_pp[0, low, high]), float(priors.pair_count[0, low, high])
    return 0.0, 0.0


def build_pair_features(
    arrays: TeamArrays,
    priors: Priors,
    profiles: dict[str, np.ndarray],
    *,
    minimum_support: int,
    rank_aware: bool,
) -> tuple[np.ndarray, list[str]]:
    heroes = arrays.heroes
    primary = profiles["primary_position"][heroes]
    n = heroes.shape[0]
    output = np.zeros((n, 13), dtype=np.float32)
    for idx in range(n):
        rank = int(arrays.rank_idx[idx]) if rank_aware else 0
        row_heroes = [int(hero_id) for hero_id in heroes[idx]]
        deltas: list[float] = []
        supports: list[float] = []
        for left in range(4):
            for right in range(left + 1, 5):
                delta, support = lookup_pair(
                    priors,
                    rank,
                    row_heroes[left],
                    row_heroes[right],
                    minimum_support=minimum_support,
                    rank_aware=rank_aware,
                )
                if support <= 0:
                    continue
                deltas.append(delta)
                supports.append(support)
        if deltas:
            deltas_array = np.asarray(deltas, dtype=np.float32)
            supports_array = np.asarray(supports, dtype=np.float32)
            output[idx, 0] = float(np.average(deltas_array, weights=supports_array))
            output[idx, 1] = float(deltas_array.max())
            output[idx, 2] = float(deltas_array.min())
            output[idx, 3] = float((deltas_array > 0).mean())
            output[idx, 4] = float(len(deltas))
            output[idx, 5] = float(len(deltas) / 10.0)

        # Lane-pair features from observed primary positions.
        position_to_hero: dict[int, int] = {}
        for hero_id, position in zip(row_heroes, primary[idx], strict=False):
            if int(position) in range(1, 6) and int(position) not in position_to_hero:
                position_to_hero[int(position)] = int(hero_id)

        safe_delta, safe_support = (0.0, 0.0)
        if 1 in position_to_hero and 5 in position_to_hero:
            safe_delta, safe_support = lookup_pair(
                priors,
                rank,
                position_to_hero[1],
                position_to_hero[5],
                minimum_support=minimum_support,
                rank_aware=rank_aware,
            )
        off_delta, off_support = (0.0, 0.0)
        if 3 in position_to_hero and 4 in position_to_hero:
            off_delta, off_support = lookup_pair(
                priors,
                rank,
                position_to_hero[3],
                position_to_hero[4],
                minimum_support=minimum_support,
                rank_aware=rank_aware,
            )
        mid_strength = 0.0
        if 2 in position_to_hero:
            mid_strength = float(priors.hero_delta_pp[rank, position_to_hero[2]])

        output[idx, 6] = safe_delta
        output[idx, 7] = float(safe_support > 0)
        output[idx, 8] = off_delta
        output[idx, 9] = float(off_support > 0)
        output[idx, 10] = mid_strength
        output[idx, 11] = float(len(position_to_hero))
        output[idx, 12] = float(len(position_to_hero) == 5)
    names = [
        "avg_pair_synergy_pp",
        "max_pair_synergy_pp",
        "min_pair_synergy_pp",
        "positive_pair_share",
        "supported_pair_count",
        "pair_coverage",
        "safe_lane_pair_synergy_pp",
        "safe_lane_pair_supported",
        "off_lane_pair_synergy_pp",
        "off_lane_pair_supported",
        "mid_primary_hero_strength_pp",
        "observed_primary_position_coverage",
        "clean_primary_position_layout",
    ]
    return output, names


def numeric_sparse(features: np.ndarray, train_mask: np.ndarray) -> sparse.csr_matrix:
    x = features.astype(np.float32, copy=True)
    means = x[train_mask].mean(axis=0)
    stds = x[train_mask].std(axis=0)
    stds[stds < 1e-6] = 1.0
    x = (x - means) / stds
    return sparse.csr_matrix(x.astype(np.float32))


def train_eval_variant(
    name: str,
    blocks: list[sparse.csr_matrix],
    y: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    seed: int,
) -> dict[str, Any]:
    x = sparse.hstack(blocks, format="csr", dtype=np.float32)
    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-5,
        max_iter=8,
        tol=1e-3,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(x[train_mask], y[train_mask])
    train_proba = model.predict_proba(x[train_mask])[:, 1]
    calibration_alpha, train_calibrated_log_loss = learn_probability_shrinkage(y[train_mask], train_proba)
    proba = model.predict_proba(x[test_mask])[:, 1]
    proba = 0.5 + calibration_alpha * (proba - 0.5)
    proba = np.clip(proba, 1e-6, 1 - 1e-6)
    y_test = y[test_mask]
    return {
        "name": name,
        "features": int(x.shape[1]),
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "log_loss": float(log_loss(y_test, proba)),
        "brier": float(brier_score_loss(y_test, proba)),
        "calibration_alpha": float(calibration_alpha),
        "train_calibrated_log_loss": float(train_calibrated_log_loss),
        "decile_lift": decile_lift(y_test, proba),
    }


def learn_probability_shrinkage(y_true: np.ndarray, raw_proba: np.ndarray) -> tuple[float, float]:
    raw_proba = np.clip(raw_proba, 1e-6, 1 - 1e-6)
    best_alpha = 0.0
    best_loss = float("inf")
    for alpha in np.linspace(0.0, 1.0, 101):
        proba = 0.5 + float(alpha) * (raw_proba - 0.5)
        candidate = float(log_loss(y_true, np.clip(proba, 1e-6, 1 - 1e-6)))
        if candidate < best_loss:
            best_alpha = float(alpha)
            best_loss = candidate
    return best_alpha, best_loss


def decile_lift(y_true: np.ndarray, score: np.ndarray) -> dict[str, Any]:
    frame = pd.DataFrame({"y": y_true.astype(int), "score": score.astype(float)})
    frame["decile"] = pd.qcut(frame["score"].rank(method="first"), 10, labels=False) + 1
    by_decile = frame.groupby("decile", as_index=False).agg(
        rows=("y", "size"),
        win_rate=("y", "mean"),
        mean_score=("score", "mean"),
    )
    top = by_decile.loc[by_decile["decile"] == 10].iloc[0]
    bottom = by_decile.loc[by_decile["decile"] == 1].iloc[0]
    overall = float(frame["y"].mean())
    return {
        "overall_win_rate": overall,
        "top_decile_win_rate": float(top.win_rate),
        "bottom_decile_win_rate": float(bottom.win_rate),
        "top_decile_lift_pp": float((top.win_rate - overall) * 100.0),
        "top_minus_bottom_pp": float((top.win_rate - bottom.win_rate) * 100.0),
        "deciles": by_decile.round(6).to_dict(orient="records"),
    }


def write_report(path: Path, metrics: dict[str, Any]) -> None:
    lines = [
        "# Lean Team Feature Group EDA",
        "",
        "This validates what can be learned from lean match composition data without richer timeline fields.",
        "",
        "## Data",
        "",
        f"- Matches: {metrics['matches']:,}",
        f"- Team rows: {metrics['team_rows']:,}",
        f"- Train rows: {metrics['train_rows']:,}",
        f"- Test rows: {metrics['test_rows']:,}",
        f"- Duration available: {metrics['duration_available']}",
        "",
        "All variants include side as a control. Rank-interaction variant adds hero x rank-band features.",
        "",
        "## Metrics",
        "",
        "| Variant | Features | ROC AUC | Log loss | Top-bottom lift |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for result in metrics["variants"]:
        lines.append(
            "| {name} | {features:,} | {roc_auc:.4f} | {log_loss:.4f} | {lift:.2f} pp |".format(
                name=result["name"],
                features=result["features"],
                roc_auc=result["roc_auc"],
                log_loss=result["log_loss"],
                lift=result["decile_lift"]["top_minus_bottom_pp"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- This lean dataset can validate composition strength, role stress, lane-pair shape, pair synergy, and rank interaction effects.",
            "- It cannot validate true early/mid/late timing unless duration is added to the full lean table.",
            "- Observed-position features in this script use distribution/support only, not observed position win rates, to avoid outcome leakage.",
            "- Pair synergy features are trained from the training split only, then scored on held-out matches.",
            "",
            "## Player-Facing Candidates From Lean Data",
            "",
            "- Team shape: Cohesive / Balanced / Star-driven / Low synergy.",
            "- Strongest lane: Safe lane / Off lane / Mid-led / Even lanes.",
            "- Farm profile: Low greed / Balanced farm / Farm hungry / Greedy.",
            "- Risk: Role stress / Low synergy / Rank-specific / Unclear.",
            "",
            "Do not add Best window or early/mid/late labels until duration exists at full scale.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate lean team model feature groups.")
    parser.add_argument(
        "--match-parquet-dir",
        type=Path,
        default=Path("project2/sample_data/stratz_ytd_backfill/opendota_turbo_ytd_matches_parquet"),
    )
    parser.add_argument("--artifact-dir", type=Path, default=Path("project2/app/artifacts"))
    parser.add_argument("--output-dir", type=Path, default=Path("project2/sample_data/lean_team_model_eda"))
    parser.add_argument("--max-matches", type=int, default=0)
    parser.add_argument("--test-modulus", type=int, default=5)
    parser.add_argument("--test-remainder", type=int, default=0)
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--pair-shrinkage-prior", type=float, default=100.0)
    parser.add_argument("--minimum-pair-support", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    arrays = load_team_arrays(args.match_parquet_dir, max_matches=args.max_matches)
    train_mask, test_mask = split_by_match_id(
        arrays.match_ids,
        test_modulus=args.test_modulus,
        test_remainder=args.test_remainder,
    )
    max_hero_id = int(arrays.heroes.max()) + 1

    position_profiles = load_position_profiles(args.artifact_dir, arrays.heroes.reshape(-1))
    priors = build_train_priors(
        arrays,
        train_mask,
        max_hero_id=max_hero_id,
        prior_strength=args.prior_strength,
        pair_shrinkage_prior=args.pair_shrinkage_prior,
    )

    side_block = side_sparse(arrays.side)
    rank_block = rank_sparse(arrays.rank_idx)
    hero_block = hero_sparse(arrays.heroes, max_hero_id=max_hero_id)
    hero_rank_block = hero_rank_sparse(arrays.heroes, arrays.rank_idx, max_hero_id=max_hero_id)
    position_features, position_feature_names = build_position_features(arrays.heroes, position_profiles)
    pair_features_all, pair_feature_names = build_pair_features(
        arrays,
        priors,
        position_profiles,
        minimum_support=args.minimum_pair_support,
        rank_aware=False,
    )
    pair_features_rank, _pair_feature_names_rank = build_pair_features(
        arrays,
        priors,
        position_profiles,
        minimum_support=args.minimum_pair_support,
        rank_aware=True,
    )

    position_block = numeric_sparse(position_features, train_mask)
    pair_block_all = numeric_sparse(pair_features_all, train_mask)
    pair_block_rank = numeric_sparse(pair_features_rank, train_mask)

    variants = [
        ("hero_only_baseline", [side_block, hero_block]),
        ("hero_plus_observed_position_shape", [side_block, hero_block, position_block]),
        ("hero_plus_lane_pair_features", [side_block, hero_block, position_block, pair_block_all[:, 6:13]]),
        ("hero_plus_pair_synergy_features", [side_block, hero_block, position_block, pair_block_all]),
        ("rank_band_interactions", [side_block, rank_block, hero_rank_block, position_block, pair_block_rank]),
    ]
    results = [
        train_eval_variant(name, blocks, arrays.y, train_mask, test_mask, seed=args.seed)
        for name, blocks in variants
    ]

    metrics: dict[str, Any] = {
        "matches": int(np.unique(arrays.match_ids).shape[0]),
        "team_rows": int(arrays.y.shape[0]),
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "rank_bands": list(RANK_BANDS),
        "duration_available": False,
        "duration_note": "The full lean parquet used here has no duration column; early/mid/late labels are not evaluated.",
        "minimum_pair_support": int(args.minimum_pair_support),
        "position_feature_names": position_feature_names,
        "pair_feature_names": pair_feature_names,
        "variants": results,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_report(args.output_dir / "lean_team_feature_group_eda.md", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
