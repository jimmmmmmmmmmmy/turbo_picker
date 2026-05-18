"""Train and optionally log a logistic validation model for Project 2.

This model is the MLflow-backed predictive proof for the recommender. It
predicts team win from hero composition and rank-band features derived from the
silver team table.
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from project2.pipeline.build_turbo_meta_tables import (
    DEFAULT_MINIMUM_PAIR_SUPPORT,
    DEFAULT_PAIR_SHRINKAGE_PRIOR,
    build_gold,
)


def load_team_rows(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if "hero_ids" in df.columns:
        df["hero_ids"] = df["hero_ids"].apply(lambda value: list(value) if not isinstance(value, str) else value)
    return df


def hero_dict(hero_ids: list[int]) -> dict[str, int]:
    return {f"hero_{int(hero_id)}": 1 for hero_id in hero_ids}


def build_dataset(team_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = team_rows.copy()
    df["hero_features"] = df["hero_ids"].apply(hero_dict)
    df["rank_band"] = df["rank_band"].astype(str)
    x = df[["hero_features", "rank_band", "side"]]
    y = df["team_win"].astype(int)
    groups = df["match_id"].astype(int)
    return x, y, groups


def build_silver_like_inputs(team_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hero_rows: list[dict] = []
    pair_rows: list[dict] = []
    for row in team_rows.itertuples(index=False):
        heroes = [int(hero_id) for hero_id in row.hero_ids]
        for hero_id in heroes:
            hero_rows.append(
                {
                    "match_id": int(row.match_id),
                    "team_id": str(row.team_id),
                    "start_time": int(row.start_time),
                    "rank_band": str(row.rank_band),
                    "side": str(row.side),
                    "team_win": int(row.team_win),
                    "hero_id": int(hero_id),
                }
            )
        for hero_id_1, hero_id_2 in itertools.combinations(sorted(heroes), 2):
            pair_rows.append(
                {
                    "match_id": int(row.match_id),
                    "team_id": str(row.team_id),
                    "start_time": int(row.start_time),
                    "rank_band": str(row.rank_band),
                    "side": str(row.side),
                    "team_win": int(row.team_win),
                    "hero_id_1": int(hero_id_1),
                    "hero_id_2": int(hero_id_2),
                }
            )
    return pd.DataFrame(hero_rows), pd.DataFrame(pair_rows)


def build_training_priors(
    train_team_rows: pd.DataFrame,
    *,
    prior_strength: float,
    pair_shrinkage_prior: float,
    minimum_pair_support: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hero_rows, pair_rows = build_silver_like_inputs(train_team_rows)
    hero_meta, pair_meta, _lane_style = build_gold(
        hero_rows,
        pair_rows,
        {},
        prior_strength=prior_strength,
        recent_days=7,
        pair_shrinkage_prior=pair_shrinkage_prior,
        minimum_pair_support=minimum_pair_support,
        hero_metadata={},
    )
    return hero_meta, pair_meta


def _hero_stat_lookup(hero_meta: pd.DataFrame) -> dict[tuple[str, int], dict[str, float]]:
    return {
        (str(row.rank_band), int(row.hero_id)): {
            "matches": float(row.matches),
            "smoothed_win_rate": float(row.smoothed_win_rate),
            "baseline_win_rate": float(row.baseline_win_rate),
            "shrunk_trend_pp": float(getattr(row, "shrunk_trend_pp", 0.0)),
        }
        for row in hero_meta.itertuples(index=False)
    }


def _pair_stat_lookup(pair_meta: pd.DataFrame) -> dict[tuple[str, int, int], dict[str, float]]:
    lookup: dict[tuple[str, int, int], dict[str, float]] = {}
    for row in pair_meta.itertuples(index=False):
        low, high = sorted((int(row.hero_id_1), int(row.hero_id_2)))
        lookup[(str(row.rank_band), low, high)] = {
            "pair_matches": float(row.pair_matches),
            "synergy_delta_pp": float(row.synergy_delta_pp),
        }
    return lookup


def build_meta_feature_dataset(
    team_rows: pd.DataFrame,
    hero_meta: pd.DataFrame,
    pair_meta: pd.DataFrame,
    *,
    hero_rank_fallback_prior: float,
    minimum_pair_support: int,
    all_band_pair_minimum_support: int,
) -> pd.DataFrame:
    hero_lookup = _hero_stat_lookup(hero_meta)
    pair_lookup = _pair_stat_lookup(pair_meta)
    rows: list[dict] = []
    for row in team_rows.itertuples(index=False):
        rank_band = str(row.rank_band)
        heroes = [int(hero_id) for hero_id in row.hero_ids]
        hero_deltas: list[float] = []
        trend_deltas: list[float] = []
        sample_weights: list[float] = []
        for hero_id in heroes:
            rank_stat = hero_lookup.get((rank_band, hero_id))
            all_stat = hero_lookup.get(("all", hero_id), rank_stat)
            if rank_stat is None and all_stat is None:
                continue
            if rank_band == "all" or rank_stat is None:
                weight = 1.0 if rank_band == "all" else 0.0
                effective = all_stat
            else:
                weight = rank_stat["matches"] / (rank_stat["matches"] + hero_rank_fallback_prior)
                effective = {
                    key: weight * rank_stat[key] + (1.0 - weight) * all_stat[key]
                    for key in ["smoothed_win_rate", "baseline_win_rate", "shrunk_trend_pp"]
                }
            hero_deltas.append((effective["smoothed_win_rate"] - effective["baseline_win_rate"]) * 100.0)
            trend_deltas.append(effective["shrunk_trend_pp"])
            sample_weights.append(weight)

        pair_deltas: list[float] = []
        pair_supports: list[float] = []
        for hero_id_1, hero_id_2 in itertools.combinations(sorted(heroes), 2):
            pair = pair_lookup.get((rank_band, hero_id_1, hero_id_2))
            if pair is None or pair["pair_matches"] < minimum_pair_support:
                pair = pair_lookup.get(("all", hero_id_1, hero_id_2))
                if pair is None or pair["pair_matches"] < all_band_pair_minimum_support:
                    continue
            pair_deltas.append(pair["synergy_delta_pp"])
            pair_supports.append(pair["pair_matches"])

        rows.append(
            {
                "avg_hero_strength_pp": float(np.mean(hero_deltas)) if hero_deltas else 0.0,
                "max_hero_strength_pp": float(np.max(hero_deltas)) if hero_deltas else 0.0,
                "min_hero_strength_pp": float(np.min(hero_deltas)) if hero_deltas else 0.0,
                "avg_trend_pp": float(np.mean(trend_deltas)) if trend_deltas else 0.0,
                "avg_pair_synergy_pp": float(np.average(pair_deltas, weights=pair_supports))
                if pair_deltas and pair_supports
                else 0.0,
                "positive_pair_share": float(np.mean([delta > 0 for delta in pair_deltas])) if pair_deltas else 0.0,
                "supported_pair_count": int(len(pair_deltas)),
                "avg_rank_sample_weight": float(np.mean(sample_weights)) if sample_weights else 0.0,
                "rank_band": rank_band,
                "side": str(row.side),
            }
        )
    return pd.DataFrame(rows)


def decile_lift(y_true: pd.Series, score: np.ndarray) -> dict:
    frame = pd.DataFrame({"y": y_true.to_numpy(), "score": score})
    frame["decile"] = pd.qcut(frame["score"].rank(method="first"), 10, labels=False) + 1
    by_decile = frame.groupby("decile", as_index=False).agg(
        rows=("y", "size"),
        win_rate=("y", "mean"),
        mean_score=("score", "mean"),
    )
    top = by_decile[by_decile["decile"] == 10].iloc[0]
    bottom = by_decile[by_decile["decile"] == 1].iloc[0]
    overall = float(frame["y"].mean())
    return {
        "overall_win_rate": overall,
        "top_decile_win_rate": float(top.win_rate),
        "bottom_decile_win_rate": float(bottom.win_rate),
        "top_decile_lift_pp": float((top.win_rate - overall) * 100.0),
        "top_minus_bottom_pp": float((top.win_rate - bottom.win_rate) * 100.0),
        "deciles": by_decile.to_dict(orient="records"),
    }


def make_meta_model(numeric_features: list[str], *, c_value: float) -> Pipeline:
    preprocess = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["rank_band", "side"]),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", LogisticRegression(max_iter=1000, C=c_value, solver="liblinear")),
        ]
    )


def learn_probability_shrinkage(y_true: pd.Series, raw_proba: np.ndarray) -> tuple[float, float]:
    best_alpha = 0.0
    best_log_loss = float("inf")
    for alpha in np.linspace(0.0, 1.0, 101):
        proba = 0.5 + float(alpha) * (raw_proba - 0.5)
        candidate_log_loss = float(log_loss(y_true, proba))
        if candidate_log_loss < best_log_loss:
            best_alpha = float(alpha)
            best_log_loss = candidate_log_loss
    return best_alpha, best_log_loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Project 2 logistic validation model.")
    parser.add_argument(
        "--team-table",
        type=Path,
        default=Path("project2/sample_data/medallion/silver_turbo_team_matches.parquet"),
    )
    parser.add_argument("--output", type=Path, default=Path("project2/infra_notes/logistic_validation_metrics.json"))
    parser.add_argument("--mlflow-experiment", default="turbo_meta_picker_project2")
    parser.add_argument("--log-mlflow", action="store_true")
    parser.add_argument("--prior-strength", type=float, default=50.0)
    parser.add_argument("--pair-shrinkage-prior", type=float, default=DEFAULT_PAIR_SHRINKAGE_PRIOR)
    parser.add_argument("--minimum-pair-support", type=int, default=DEFAULT_MINIMUM_PAIR_SUPPORT)
    parser.add_argument("--all-band-pair-minimum-support", type=int, default=30)
    parser.add_argument("--hero-rank-fallback-prior", type=float, default=150.0)
    parser.add_argument("--meta-logistic-c", type=float, default=0.01)
    args = parser.parse_args()

    team_rows = load_team_rows(args.team_table)
    x, y, groups = build_dataset(team_rows)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(x, y, groups=groups))
    y_test = y.iloc[test_idx]

    identity_preprocess = ColumnTransformer(
        transformers=[
            ("heroes", DictVectorizer(sparse=True), "hero_features"),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), ["rank_band", "side"]),
        ]
    )
    identity_model = Pipeline(
        steps=[
            ("preprocess", identity_preprocess),
            ("model", LogisticRegression(max_iter=1000, C=1.0, solver="liblinear")),
        ]
    )
    identity_model.fit(x.iloc[train_idx], y.iloc[train_idx])
    identity_proba = identity_model.predict_proba(x.iloc[test_idx])[:, 1]

    train_rows = team_rows.iloc[train_idx].copy()
    validation_rows = team_rows.iloc[test_idx].copy()
    hero_meta, pair_meta = build_training_priors(
        train_rows,
        prior_strength=args.prior_strength,
        pair_shrinkage_prior=args.pair_shrinkage_prior,
        minimum_pair_support=args.minimum_pair_support,
    )
    meta_x_train = build_meta_feature_dataset(
        train_rows,
        hero_meta,
        pair_meta,
        hero_rank_fallback_prior=args.hero_rank_fallback_prior,
        minimum_pair_support=args.minimum_pair_support,
        all_band_pair_minimum_support=args.all_band_pair_minimum_support,
    )
    meta_x_test = build_meta_feature_dataset(
        validation_rows,
        hero_meta,
        pair_meta,
        hero_rank_fallback_prior=args.hero_rank_fallback_prior,
        minimum_pair_support=args.minimum_pair_support,
        all_band_pair_minimum_support=args.all_band_pair_minimum_support,
    )
    numeric_features = [
        "avg_hero_strength_pp",
        "max_hero_strength_pp",
        "min_hero_strength_pp",
        "avg_trend_pp",
        "avg_pair_synergy_pp",
        "positive_pair_share",
        "supported_pair_count",
        "avg_rank_sample_weight",
    ]

    inner_splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=99)
    inner_fit_rel, inner_calibration_rel = next(
        inner_splitter.split(train_rows, train_rows["team_win"].astype(int), groups=train_rows["match_id"].astype(int))
    )
    inner_fit_rows = train_rows.iloc[inner_fit_rel].copy()
    inner_calibration_rows = train_rows.iloc[inner_calibration_rel].copy()
    inner_hero_meta, inner_pair_meta = build_training_priors(
        inner_fit_rows,
        prior_strength=args.prior_strength,
        pair_shrinkage_prior=args.pair_shrinkage_prior,
        minimum_pair_support=args.minimum_pair_support,
    )
    inner_fit_x = build_meta_feature_dataset(
        inner_fit_rows,
        inner_hero_meta,
        inner_pair_meta,
        hero_rank_fallback_prior=args.hero_rank_fallback_prior,
        minimum_pair_support=args.minimum_pair_support,
        all_band_pair_minimum_support=args.all_band_pair_minimum_support,
    )
    inner_calibration_x = build_meta_feature_dataset(
        inner_calibration_rows,
        inner_hero_meta,
        inner_pair_meta,
        hero_rank_fallback_prior=args.hero_rank_fallback_prior,
        minimum_pair_support=args.minimum_pair_support,
        all_band_pair_minimum_support=args.all_band_pair_minimum_support,
    )
    calibration_model = make_meta_model(numeric_features, c_value=args.meta_logistic_c)
    calibration_model.fit(inner_fit_x, inner_fit_rows["team_win"].astype(int))
    calibration_raw_proba = calibration_model.predict_proba(inner_calibration_x)[:, 1]
    calibration_strength, calibration_log_loss = learn_probability_shrinkage(
        inner_calibration_rows["team_win"].astype(int),
        calibration_raw_proba,
    )

    meta_model = make_meta_model(numeric_features, c_value=args.meta_logistic_c)
    meta_model.fit(meta_x_train, y.iloc[train_idx])
    meta_raw_proba = meta_model.predict_proba(meta_x_test)[:, 1]
    meta_proba = 0.5 + calibration_strength * (meta_raw_proba - 0.5)
    base_rate = float(y.iloc[train_idx].mean())
    baseline_proba = np.full(len(test_idx), base_rate)
    meta_lift = decile_lift(y_test, meta_proba)
    metrics = {
        "model_name": "turbo_team_win_validation_v2",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(team_rows)),
        "matches": int(team_rows["match_id"].nunique()),
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(test_idx)),
        "split": "grouped_by_match_id",
        "baseline": {
            "base_rate": base_rate,
            "roc_auc": 0.5,
            "log_loss": float(log_loss(y_test, baseline_proba)),
        },
        "hero_identity_logistic": {
            "roc_auc": float(roc_auc_score(y_test, identity_proba)),
            "log_loss": float(log_loss(y_test, identity_proba)),
        },
        "meta_feature_logistic": {
            "roc_auc": float(roc_auc_score(y_test, meta_proba)),
            "log_loss": float(log_loss(y_test, meta_proba)),
            "uncalibrated_roc_auc": float(roc_auc_score(y_test, meta_raw_proba)),
            "uncalibrated_log_loss": float(log_loss(y_test, meta_raw_proba)),
            "probability_shrinkage_alpha": calibration_strength,
            "inner_calibration_log_loss": calibration_log_loss,
            "C": args.meta_logistic_c,
            "numeric_features": numeric_features,
            "decile_lift": meta_lift,
        },
        "validation_notes": [
            "Hero-identity logistic is retained as the broad composition-signal proof.",
            "Meta-feature logistic uses train-fold hero strength and pair synergy priors, so validation rows do not leak into aggregate features.",
            "Decile lift is reported as ranking evidence; the app score remains a quick-pick ranking index, not a guaranteed win probability.",
        ],
    }
    metrics["roc_auc"] = metrics["meta_feature_logistic"]["roc_auc"]
    metrics["log_loss"] = metrics["meta_feature_logistic"]["log_loss"]

    mlflow_run_id = None
    if args.log_mlflow:
        try:
            import mlflow
            import mlflow.sklearn

            mlflow.set_experiment(args.mlflow_experiment)
            with mlflow.start_run(run_name="turbo_team_win_validation_v2") as run:
                mlflow.log_params(
                    {
                        "model_type": "LogisticRegression",
                        "C": 1.0,
                        "solver": "liblinear",
                        "source_table": str(args.team_table),
                        "minimum_pair_support": args.minimum_pair_support,
                        "pair_shrinkage_prior": args.pair_shrinkage_prior,
                        "hero_rank_fallback_prior": args.hero_rank_fallback_prior,
                        "meta_logistic_C": args.meta_logistic_c,
                        "probability_shrinkage_alpha": calibration_strength,
                    }
                )
                mlflow.log_metrics(
                    {
                        "meta_feature_roc_auc": metrics["meta_feature_logistic"]["roc_auc"],
                        "meta_feature_log_loss": metrics["meta_feature_logistic"]["log_loss"],
                        "hero_identity_roc_auc": metrics["hero_identity_logistic"]["roc_auc"],
                        "hero_identity_log_loss": metrics["hero_identity_logistic"]["log_loss"],
                        "top_decile_lift_pp": meta_lift["top_decile_lift_pp"],
                    }
                )
                mlflow.sklearn.log_model(meta_model, "model")
                mlflow_run_id = run.info.run_id
        except ImportError:
            print("MLflow is not installed in this environment; wrote local metric evidence only.")

    existing_run_id = None
    if args.output.exists():
        try:
            existing_run_id = json.loads(args.output.read_text(encoding="utf-8")).get("mlflow_run_id")
        except json.JSONDecodeError:
            existing_run_id = None
    metrics["mlflow_run_id"] = mlflow_run_id or existing_run_id or "not_logged_local_run"
    if mlflow_run_id is None and existing_run_id:
        metrics["mlflow_run_note"] = (
            "Existing Databricks MLflow run ID preserved for the previously logged hero-identity validation; "
            "this local v2 metric file was not re-logged because --log-mlflow was not used."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
