# MLflow And Local Validation Evidence

Logged Databricks MLflow run:

```bash
uv run python -m project2.model.train_logistic_validation --log-mlflow
```

- Experiment: `/Users/james.liu27@ncf.edu/project2/turbo_meta_picker_project2`
- Run ID: `e206ee8aef604742ac416341e8900e2d`
- Run URL: `https://dbc-4a7707a4-4188.cloud.databricks.com/ml/experiments/4232568377345889/runs/e206ee8aef604742ac416341e8900e2d`
- Model: `turbo_team_win_logistic_v1`
- Metric: validation ROC AUC and log loss
- Training table: `silver_turbo_team_matches`

## Logged Metric Evidence

The logged run is the broad hero-composition signal proof:

| Metric | Value |
| --- | ---: |
| Rows | 40,000 |
| Matches | 20,000 |
| Validation ROC AUC | 0.5796 |
| Validation log loss | 0.6839 |

The model was logged to Databricks MLflow from the same 20,000-match app artifact build used by the serving bundle.

## Local Audited Metric Evidence

After the ML-logic audit, `project2/model/train_logistic_validation.py` also reports a local `turbo_team_win_validation_v2` metric file that separates the old hero-identity proof from validation of the actual recommendation features. The latest local rerun uses a 160,000-match sample exported from the parquet-backed Databricks medallion run. This local rerun was not pushed to MLflow unless `--log-mlflow` is used again.

| Validation | ROC AUC | Log Loss | Ranking Read |
| --- | ---: | ---: | --- |
| Base-rate benchmark | 0.5000 | 0.6931 | No feature signal. |
| Hero-identity logistic, YTD-parquet sample | 0.5937 | 0.6796 | Best broad predictive proof, but less directly tied to the served scorer. |
| Calibrated meta-feature logistic | 0.5669 | 0.6862 | Uses train-fold hero strength, trend, support, and pair-synergy priors; top decile won 60.9% vs 50.0% baseline. |

Interpretation: the feature set has honest but modest ranking signal. The app should be described as a public-meta quick-pick recommender, not as a guaranteed win predictor. The app now presents farm positions (`position_1` through `position_5`) backed by observed STRATZ player position rows where available, with metadata only as fallback. Positive farm-position boosts require one-sided binomial significance against the farm-position baseline after BH FDR correction within rank band and position. The current serving artifact was refreshed locally on 2026-05-16 after the completed May STRATZ player-results enrichment: `26,408,500` observed player-position rows from `2,640,850` STRATZ match payloads, excluding `7` permanent no-payload match ids. The rank-aware farm-position artifact now has `650` FDR-significant hero-position rows across all/all-rank and rank-band views. When a selected position has an adjusted-significant pool, non-significant rows are excluded from that position's ranked list. The current OpenDota parquet seed spans `2026-05-02` through `2026-05-13`, so it should not be claimed as complete YTD coverage yet.

Serving update: with an empty team bucket, the public app sorts headline
recommendations by `recommendation_win_rate`, not by the composite score. For
selected farm positions, `recommendation_win_rate` is the actual observed
position win rate only after the configured support threshold is met; otherwise
it falls back to the rank-band hero win rate. Once the team-comp bucket contains
heroes, the request sends those heroes as `ally_heroes` and the scorer switches
the sort metric to `team_comp_score`. That score is computed for the selected
bucket plus each candidate, up to a five-hero lineup, using hero strength,
trend, all supported pair interactions in that possible lineup, and a
transparent penalty for stacking the same observed farm position. Team-aware
candidate lists also suppress heroes whose observed primary farm position is
already occupied in the bucket. Supported positive ally-pair synergy is still sorted ahead of generic solo strength,
while hero strength and trend remain guardrails. The row headline in team mode
shows the lineup-level Team Comp score, and the expanded card shows score
change, pre-balance score, position penalty, team-adjusted estimate,
observations, coverage, and confidence. These are public-meta interaction
signals, not calibrated single-match win probabilities.

The 2026-05-16 serving refresh did not create a new MLflow run. It is an app
artifact refresh using the existing Databricks hero/pair gold tables plus the
completed May lean STRATZ player-result Parquet for observed farm-position
evidence.
