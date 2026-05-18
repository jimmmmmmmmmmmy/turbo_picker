"""Prototype duration-based team dynamics labels for Turbo Meta Picker.

This is an EDA/proof script, not a serving dependency. It uses raw STRATZ
state JSONs because those preserve match duration plus team composition. The
goal is to test whether a lightweight duration-conditioned model can support
player-facing labels like Fast, Balanced, Scaling, and Flexible before we
promote the feature into the artifact pipeline.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


DURATION_BUCKETS = ("short", "standard", "long")
LANE_OUTCOME_FIELDS = ("topLaneOutcome", "midLaneOutcome", "bottomLaneOutcome")
POSITION_MAP = {
    "POSITION_1": "position_1",
    "POSITION_2": "position_2",
    "POSITION_3": "position_3",
    "POSITION_4": "position_4",
    "POSITION_5": "position_5",
}


@dataclass(frozen=True)
class DurationCuts:
    short_max_seconds: float
    standard_max_seconds: float

    def bucket(self, duration_seconds: float) -> str:
        if duration_seconds <= self.short_max_seconds:
            return "short"
        if duration_seconds <= self.standard_max_seconds:
            return "standard"
        return "long"


def lane_outcome_score(outcome: str | None, side: str) -> int:
    if not outcome or outcome == "TIE":
        return 0
    side_prefix = "RADIANT" if side == "radiant" else "DIRE"
    opponent_prefix = "DIRE" if side == "radiant" else "RADIANT"
    if outcome == f"{side_prefix}_STOMP":
        return 2
    if outcome == f"{side_prefix}_VICTORY":
        return 1
    if outcome == f"{opponent_prefix}_VICTORY":
        return -1
    if outcome == f"{opponent_prefix}_STOMP":
        return -2
    return 0


def parse_state_file(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    players = data.get("players") or []
    if len(players) < 10 or data.get("duration") is None:
        return []

    rows: list[dict[str, Any]] = []
    for side, is_radiant in [("radiant", True), ("dire", False)]:
        team_players = [player for player in players if bool(player.get("isRadiant")) is is_radiant]
        if len(team_players) != 5:
            continue
        hero_ids = sorted(int(player["heroId"]) for player in team_players if player.get("heroId") is not None)
        if len(hero_ids) != 5:
            continue
        positions = {
            int(player["heroId"]): POSITION_MAP.get(str(player.get("position")), "unknown")
            for player in team_players
            if player.get("heroId") is not None
        }
        raw_lane_score = sum(lane_outcome_score(data.get(field), side) for field in LANE_OUTCOME_FIELDS)
        rows.append(
            {
                "match_id": int(data["match_id"]),
                "team_id": f"{int(data['match_id'])}_{side}",
                "side": side,
                "team_win": int(bool(team_players[0].get("isVictory"))),
                "duration_seconds": int(data["duration"]),
                "start_time": int(data.get("start_time") or 0),
                "bracket": int(data.get("bracket") or 0),
                "hero_ids": hero_ids,
                "positions": positions,
                "lane_outcome_score": raw_lane_score / 6.0,
                "lane_stomp_count": sum(
                    1
                    for field in LANE_OUTCOME_FIELDS
                    if str(data.get(field)).endswith("_STOMP")
                    and str(data.get(field)).startswith("RADIANT" if side == "radiant" else "DIRE")
                ),
            }
        )
    return rows


def load_team_rows(input_glob: str, max_matches: int = 0) -> pd.DataFrame:
    paths = sorted(Path().glob(input_glob))
    if max_matches > 0:
        paths = paths[:max_matches]
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(parse_state_file(path))
    if not rows:
        raise SystemExit(f"No usable STRATZ state rows found for {input_glob}")
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["team_id"]).reset_index(drop=True)
    return df


def assign_duration_buckets(team_rows: pd.DataFrame) -> tuple[pd.DataFrame, DurationCuts]:
    match_durations = team_rows.drop_duplicates("match_id")["duration_seconds"].astype(float)
    short_cut, standard_cut = match_durations.quantile([1 / 3, 2 / 3]).tolist()
    cuts = DurationCuts(short_max_seconds=float(short_cut), standard_max_seconds=float(standard_cut))
    df = team_rows.copy()
    df["duration_bucket"] = df["duration_seconds"].apply(cuts.bucket)
    return df, cuts


def explode_heroes(team_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in team_rows.itertuples(index=False):
        positions = getattr(row, "positions")
        for hero_id in getattr(row, "hero_ids"):
            rows.append(
                {
                    "match_id": int(row.match_id),
                    "team_id": str(row.team_id),
                    "hero_id": int(hero_id),
                    "position": str(positions.get(int(hero_id), "unknown")),
                    "duration_bucket": str(row.duration_bucket),
                    "team_win": int(row.team_win),
                    "lane_outcome_score": float(row.lane_outcome_score),
                }
            )
    return pd.DataFrame(rows)


def explode_pairs(team_rows: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in team_rows.itertuples(index=False):
        for hero_id_1, hero_id_2 in itertools.combinations(sorted(int(hero_id) for hero_id in row.hero_ids), 2):
            rows.append(
                {
                    "match_id": int(row.match_id),
                    "team_id": str(row.team_id),
                    "hero_id_1": int(hero_id_1),
                    "hero_id_2": int(hero_id_2),
                    "duration_bucket": str(row.duration_bucket),
                    "team_win": int(row.team_win),
                    "lane_outcome_score": float(row.lane_outcome_score),
                }
            )
    return pd.DataFrame(rows)


def add_all_bucket(rows: pd.DataFrame) -> pd.DataFrame:
    all_rows = rows.copy()
    all_rows["duration_bucket"] = "all"
    return pd.concat([rows, all_rows], ignore_index=True)


def build_hero_profiles(hero_rows: pd.DataFrame, *, prior_strength: float) -> pd.DataFrame:
    expanded = add_all_bucket(hero_rows)
    baseline = expanded.groupby("duration_bucket", as_index=False).agg(
        baseline_win_rate=("team_win", "mean"),
        baseline_lane_score=("lane_outcome_score", "mean"),
    )
    grouped = expanded.groupby(["duration_bucket", "hero_id"], as_index=False).agg(
        matches=("team_win", "size"),
        wins=("team_win", "sum"),
        lane_score_sum=("lane_outcome_score", "sum"),
    )
    grouped = grouped.merge(baseline, on="duration_bucket", how="left")
    grouped["win_rate"] = grouped["wins"] / grouped["matches"]
    grouped["smoothed_win_rate"] = (
        grouped["wins"] + prior_strength * grouped["baseline_win_rate"]
    ) / (grouped["matches"] + prior_strength)
    grouped["duration_delta_pp"] = (grouped["smoothed_win_rate"] - grouped["baseline_win_rate"]) * 100.0
    grouped["lane_score_mean"] = grouped["lane_score_sum"] / grouped["matches"]
    grouped["lane_score_smoothed"] = (
        grouped["lane_score_sum"] + prior_strength * grouped["baseline_lane_score"]
    ) / (grouped["matches"] + prior_strength)
    grouped["lane_pressure_delta"] = grouped["lane_score_smoothed"] - grouped["baseline_lane_score"]
    grouped["support_weight"] = grouped["matches"] / (grouped["matches"] + prior_strength)
    return grouped.sort_values(["duration_bucket", "duration_delta_pp"], ascending=[True, False])


def build_pair_profiles(
    pair_rows: pd.DataFrame,
    hero_profiles: pd.DataFrame,
    *,
    prior_strength: float,
    pair_shrinkage_prior: float,
) -> pd.DataFrame:
    expanded = add_all_bucket(pair_rows)
    baseline = expanded.groupby("duration_bucket", as_index=False).agg(baseline_win_rate=("team_win", "mean"))
    grouped = expanded.groupby(["duration_bucket", "hero_id_1", "hero_id_2"], as_index=False).agg(
        pair_matches=("team_win", "size"),
        pair_wins=("team_win", "sum"),
    )
    grouped = grouped.merge(baseline, on="duration_bucket", how="left")
    grouped["pair_win_rate"] = grouped["pair_wins"] / grouped["pair_matches"]
    grouped["smoothed_pair_win_rate"] = (
        grouped["pair_wins"] + prior_strength * grouped["baseline_win_rate"]
    ) / (grouped["pair_matches"] + prior_strength)

    hero_lookup = hero_profiles.set_index(["duration_bucket", "hero_id"])["smoothed_win_rate"].to_dict()
    expected: list[float] = []
    for row in grouped.itertuples(index=False):
        hero_1 = hero_lookup.get((row.duration_bucket, int(row.hero_id_1)), row.baseline_win_rate)
        hero_2 = hero_lookup.get((row.duration_bucket, int(row.hero_id_2)), row.baseline_win_rate)
        expected.append((float(hero_1) + float(hero_2)) / 2.0)
    grouped["expected_pair_baseline"] = expected
    grouped["raw_pair_synergy_pp"] = (grouped["smoothed_pair_win_rate"] - grouped["expected_pair_baseline"]) * 100.0
    grouped["pair_support_weight"] = grouped["pair_matches"] / (grouped["pair_matches"] + pair_shrinkage_prior)
    grouped["pair_synergy_pp"] = grouped["raw_pair_synergy_pp"] * grouped["pair_support_weight"]
    return grouped.sort_values(["duration_bucket", "pair_matches", "pair_synergy_pp"], ascending=[True, False, False])


def build_profile_lookups(
    hero_profiles: pd.DataFrame,
    pair_profiles: pd.DataFrame,
    *,
    minimum_pair_support: int,
) -> tuple[dict[tuple[str, int], dict[str, float]], dict[tuple[str, int, int], dict[str, float]]]:
    hero_lookup = {
        (str(row.duration_bucket), int(row.hero_id)): {
            "duration_delta_pp": float(row.duration_delta_pp),
            "lane_pressure_delta": float(row.lane_pressure_delta),
            "matches": float(row.matches),
        }
        for row in hero_profiles.itertuples(index=False)
    }
    pair_lookup: dict[tuple[str, int, int], dict[str, float]] = {}
    for row in pair_profiles.itertuples(index=False):
        if int(row.pair_matches) < minimum_pair_support:
            continue
        low, high = sorted((int(row.hero_id_1), int(row.hero_id_2)))
        pair_lookup[(str(row.duration_bucket), low, high)] = {
            "pair_synergy_pp": float(row.pair_synergy_pp),
            "pair_matches": float(row.pair_matches),
        }
    return hero_lookup, pair_lookup


def score_team(
    hero_ids: list[int],
    bucket: str,
    hero_lookup: dict[tuple[str, int], dict[str, float]],
    pair_lookup: dict[tuple[str, int, int], dict[str, float]],
    *,
    pair_weight: float,
) -> dict[str, float]:
    hero_scores = [
        hero_lookup.get((bucket, int(hero_id)), hero_lookup.get(("all", int(hero_id)), {})).get(
            "duration_delta_pp", 0.0
        )
        for hero_id in hero_ids
    ]
    lane_scores = [
        hero_lookup.get(("all", int(hero_id)), {}).get("lane_pressure_delta", 0.0)
        for hero_id in hero_ids
    ]
    pair_scores: list[float] = []
    pair_supports: list[float] = []
    for hero_id_1, hero_id_2 in itertools.combinations(sorted(int(hero_id) for hero_id in hero_ids), 2):
        pair = pair_lookup.get((bucket, hero_id_1, hero_id_2)) or pair_lookup.get(("all", hero_id_1, hero_id_2))
        if pair is None:
            continue
        pair_scores.append(float(pair["pair_synergy_pp"]))
        pair_supports.append(float(pair["pair_matches"]))

    hero_component = float(np.mean(hero_scores)) if hero_scores else 0.0
    pair_component = float(np.average(pair_scores, weights=pair_supports)) if pair_scores else 0.0
    return {
        "score": hero_component + pair_weight * pair_component,
        "hero_component": hero_component,
        "pair_component": pair_component,
        "supported_pairs": float(len(pair_scores)),
        "lane_pressure_score": float(np.mean(lane_scores)) if lane_scores else 0.0,
    }


def label_team_dynamics(score_row: dict[str, float], *, spread_threshold: float, lane_threshold: float) -> dict[str, str]:
    bucket_scores = {bucket: float(score_row[f"{bucket}_score"]) for bucket in DURATION_BUCKETS}
    ordered = sorted(bucket_scores.items(), key=lambda item: item[1], reverse=True)
    best_bucket, best_score = ordered[0]
    second_score = ordered[1][1]
    spread = best_score - second_score
    lane_pressure = float(score_row["lane_pressure_score"])
    short_score = bucket_scores["short"]
    long_score = bucket_scores["long"]

    if spread < spread_threshold:
        tempo = "Flexible"
        best_window = "Flexible"
    elif best_bucket == "short":
        tempo = "Fast"
        best_window = "Early"
    elif best_bucket == "long":
        tempo = "Scaling"
        best_window = "Late"
    else:
        tempo = "Balanced"
        best_window = "Mid"

    if lane_pressure >= lane_threshold and best_bucket == "short":
        game_plan = "Snowball lanes"
    elif best_bucket == "short":
        game_plan = "Push pace"
    elif best_bucket == "long":
        game_plan = "Scale safely"
    else:
        game_plan = "Play balanced"

    if short_score - long_score >= spread_threshold:
        risk = "Falls off late"
    elif lane_pressure >= lane_threshold and best_bucket != "long":
        risk = "Needs lanes"
    elif spread < spread_threshold:
        risk = "Unclear timing"
    else:
        risk = "Needs clean fights"

    return {
        "tempo_label": tempo,
        "best_window_label": best_window,
        "game_plan_label": game_plan,
        "risk_label": risk,
    }


def score_rows(
    team_rows: pd.DataFrame,
    hero_lookup: dict[tuple[str, int], dict[str, float]],
    pair_lookup: dict[tuple[str, int, int], dict[str, float]],
    *,
    pair_weight: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in team_rows.itertuples(index=False):
        output: dict[str, Any] = {
            "match_id": int(row.match_id),
            "team_id": str(row.team_id),
            "team_win": int(row.team_win),
            "duration_seconds": int(row.duration_seconds),
            "duration_bucket": str(row.duration_bucket),
            "lane_outcome_score": float(row.lane_outcome_score),
            "hero_ids": list(row.hero_ids),
        }
        for bucket in DURATION_BUCKETS:
            scores = score_team(
                list(row.hero_ids),
                bucket,
                hero_lookup,
                pair_lookup,
                pair_weight=pair_weight,
            )
            for key, value in scores.items():
                if key == "lane_pressure_score":
                    output[key] = value
                else:
                    output[f"{bucket}_{key}"] = value
        rows.append(output)
    scored = pd.DataFrame(rows)
    spreads = scored[[f"{bucket}_score" for bucket in DURATION_BUCKETS]].max(axis=1) - scored[
        [f"{bucket}_score" for bucket in DURATION_BUCKETS]
    ].apply(lambda values: sorted(values)[-2], axis=1)
    spread_threshold = max(0.75, float(spreads.quantile(0.60)))
    lane_threshold = max(0.02, float(scored["lane_pressure_score"].quantile(0.67)))
    labels = [label_team_dynamics(row._asdict(), spread_threshold=spread_threshold, lane_threshold=lane_threshold) for row in scored.itertuples(index=False)]
    return pd.concat([scored, pd.DataFrame(labels)], axis=1)


def auc_or_none(y_true: pd.Series, score: pd.Series) -> float | None:
    if y_true.nunique() < 2:
        return None
    return float(roc_auc_score(y_true, score))


def decile_lift(scored: pd.DataFrame, score_column: str) -> dict[str, float] | None:
    if scored[score_column].nunique() < 2:
        return None
    ranked = scored.copy()
    ranked["score_decile"] = pd.qcut(ranked[score_column], q=10, duplicates="drop")
    by_decile = ranked.groupby("score_decile", observed=True)["team_win"].mean()
    if by_decile.empty:
        return None
    return {
        "bottom_decile_win_rate": float(by_decile.iloc[0]),
        "top_decile_win_rate": float(by_decile.iloc[-1]),
        "top_minus_bottom_pp": float((by_decile.iloc[-1] - by_decile.iloc[0]) * 100.0),
    }


def evaluate(scored_test: pd.DataFrame) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "rows": int(len(scored_test)),
        "matches": int(scored_test["match_id"].nunique()),
        "overall_bucket_oracle_auc": auc_or_none(
            scored_test["team_win"],
            scored_test.apply(lambda row: row[f"{row.duration_bucket}_score"], axis=1),
        ),
        "overall_all_bucket_proxy_auc": auc_or_none(scored_test["team_win"], scored_test["standard_score"]),
        "lane_pressure_vs_lane_outcome_corr": float(
            scored_test[["lane_pressure_score", "lane_outcome_score"]].corr().iloc[0, 1]
        ),
        "label_distribution": {
            "tempo": dict(Counter(scored_test["tempo_label"])),
            "best_window": dict(Counter(scored_test["best_window_label"])),
            "game_plan": dict(Counter(scored_test["game_plan_label"])),
            "risk": dict(Counter(scored_test["risk_label"])),
        },
    }
    per_bucket: dict[str, Any] = {}
    for bucket in DURATION_BUCKETS:
        subset = scored_test[scored_test["duration_bucket"] == bucket]
        per_bucket[bucket] = {
            "rows": int(len(subset)),
            "matches": int(subset["match_id"].nunique()),
            "auc": auc_or_none(subset["team_win"], subset[f"{bucket}_score"]),
            "decile_lift": decile_lift(subset, f"{bucket}_score"),
            "mean_score_win": float(subset.loc[subset["team_win"] == 1, f"{bucket}_score"].mean()),
            "mean_score_loss": float(subset.loc[subset["team_win"] == 0, f"{bucket}_score"].mean()),
        }
    metrics["per_duration_bucket"] = per_bucket
    return metrics


def write_report(
    output_path: Path,
    *,
    metrics: dict[str, Any],
    cuts: DurationCuts,
    team_rows: pd.DataFrame,
    scored_test: pd.DataFrame,
) -> None:
    duration_minutes = team_rows.drop_duplicates("match_id")["duration_seconds"] / 60.0
    label_counts = metrics["label_distribution"]
    lines = [
        "# Team Dynamics Duration EDA",
        "",
        "Prototype only. This uses local raw STRATZ state JSONs with match duration, final team win, lane outcome, and hero positions.",
        "",
        "## Data",
        "",
        f"- Matches parsed: {team_rows['match_id'].nunique():,}",
        f"- Team rows parsed: {len(team_rows):,}",
        f"- Duration median: {duration_minutes.median():.1f} minutes",
        f"- Duration p10/p90: {duration_minutes.quantile(0.10):.1f} / {duration_minutes.quantile(0.90):.1f} minutes",
        f"- Short bucket: <= {cuts.short_max_seconds / 60.0:.1f} minutes",
        f"- Standard bucket: <= {cuts.standard_max_seconds / 60.0:.1f} minutes",
        f"- Long bucket: > {cuts.standard_max_seconds / 60.0:.1f} minutes",
        "",
        "## Validation Signals",
        "",
        f"- Overall duration-oracle AUC: {metrics['overall_bucket_oracle_auc']:.3f}",
        f"- Standard-window proxy AUC: {metrics['overall_all_bucket_proxy_auc']:.3f}",
        f"- Predicted lane pressure vs observed lane outcome correlation: {metrics['lane_pressure_vs_lane_outcome_corr']:.3f}",
        "",
        "Per-bucket held-out AUC:",
    ]
    for bucket, bucket_metrics in metrics["per_duration_bucket"].items():
        auc = bucket_metrics["auc"]
        auc_text = "n/a" if auc is None else f"{auc:.3f}"
        lift = bucket_metrics["decile_lift"]
        lift_text = "n/a" if lift is None else f"{lift['top_minus_bottom_pp']:.1f} pp"
        lines.append(f"- {bucket}: AUC {auc_text}; top-bottom decile lift {lift_text}; rows {bucket_metrics['rows']:,}")

    lines.extend(
        [
            "",
            "## Candidate Player-Facing Labels",
            "",
            "These labels are intentionally simple for the UI; evidence fields should stay internal.",
            "",
            f"- Tempo labels: {label_counts['tempo']}",
            f"- Best-window labels: {label_counts['best_window']}",
            f"- Game-plan labels: {label_counts['game_plan']}",
            f"- Risk labels: {label_counts['risk']}",
            "",
            "Example held-out lineups:",
            "",
        ]
    )
    sample_columns = [
        "team_id",
        "duration_bucket",
        "team_win",
        "tempo_label",
        "best_window_label",
        "game_plan_label",
        "risk_label",
        "short_score",
        "standard_score",
        "long_score",
    ]
    sample = scored_test.sort_values(["match_id", "team_id"]).head(8)[sample_columns]
    lines.extend(markdown_table(sample))
    lines.extend(
        [
            "",
            "## Missing Dimensions To Investigate",
            "",
            "- True push pace needs tower/objective timing; duration alone is a proxy.",
            "- True teamfight identity needs kill/fight timing or combat-event summaries.",
            "- Catch/frontline/siege labels need hero tags or richer combat/objective features.",
            "- Lane snowball can be partially modeled from STRATZ lane outcomes, but should be trained as a pre-pick hero-position prior, not displayed as observed match evidence.",
            "- Duration-conditioned win rate is retrospective and selected on game length; it should be framed as a lineup tendency/profile, not a causal promise.",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


def markdown_table(df: pd.DataFrame) -> list[str]:
    columns = [str(column) for column in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in df.itertuples(index=False):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.3f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def parquet_safe_team_rows(team_rows: pd.DataFrame) -> pd.DataFrame:
    output = team_rows.copy()
    output["hero_ids"] = output["hero_ids"].apply(lambda values: json.dumps([int(value) for value in values]))
    output["positions"] = output["positions"].apply(
        lambda values: json.dumps({str(hero_id): str(position) for hero_id, position in values.items()})
    )
    return output


def parquet_safe_scored_rows(scored_rows: pd.DataFrame) -> pd.DataFrame:
    output = scored_rows.copy()
    output["hero_ids"] = output["hero_ids"].apply(lambda values: json.dumps([int(value) for value in values]))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run duration-profile EDA for Turbo team dynamics.")
    parser.add_argument(
        "--input-glob",
        default="project2/sample_data/stratz_ytd_turbo_states/*.json",
        help="Glob for raw STRATZ state JSON files.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("project2/sample_data/team_dynamics_eda"))
    parser.add_argument("--max-matches", type=int, default=0)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--pair-shrinkage-prior", type=float, default=100.0)
    parser.add_argument("--minimum-pair-support", type=int, default=8)
    parser.add_argument("--pair-weight", type=float, default=0.45)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    team_rows, cuts = assign_duration_buckets(load_team_rows(args.input_glob, args.max_matches))
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(team_rows, groups=team_rows["match_id"]))
    train_rows = team_rows.iloc[train_idx].reset_index(drop=True)
    test_rows = team_rows.iloc[test_idx].reset_index(drop=True)

    hero_profiles = build_hero_profiles(explode_heroes(train_rows), prior_strength=args.prior_strength)
    pair_profiles = build_pair_profiles(
        explode_pairs(train_rows),
        hero_profiles,
        prior_strength=args.prior_strength,
        pair_shrinkage_prior=args.pair_shrinkage_prior,
    )
    hero_lookup, pair_lookup = build_profile_lookups(
        hero_profiles,
        pair_profiles,
        minimum_pair_support=args.minimum_pair_support,
    )
    scored_test = score_rows(test_rows, hero_lookup, pair_lookup, pair_weight=args.pair_weight)
    metrics = evaluate(scored_test)
    metrics["duration_cuts_seconds"] = {
        "short_max": cuts.short_max_seconds,
        "standard_max": cuts.standard_max_seconds,
    }
    metrics["train_rows"] = int(len(train_rows))
    metrics["train_matches"] = int(train_rows["match_id"].nunique())
    metrics["minimum_pair_support"] = int(args.minimum_pair_support)
    metrics["pair_weight"] = float(args.pair_weight)

    parquet_safe_team_rows(team_rows).to_parquet(args.output_dir / "team_rows.parquet", index=False)
    hero_profiles.to_parquet(args.output_dir / "hero_duration_profiles.parquet", index=False)
    pair_profiles.to_parquet(args.output_dir / "pair_duration_profiles.parquet", index=False)
    parquet_safe_scored_rows(scored_test).to_parquet(
        args.output_dir / "heldout_team_dynamics_scores.parquet",
        index=False,
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_report(
        args.output_dir / "team_dynamics_duration_eda.md",
        metrics=metrics,
        cuts=cuts,
        team_rows=team_rows,
        scored_test=scored_test,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
