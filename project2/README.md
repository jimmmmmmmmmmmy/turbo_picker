# Turbo Meta Picker

Project 2 implementation area for the Dota 2 Turbo quick-pick recommendation app.

The submission path is:

```text
OpenDota public Turbo matches
  -> AWS S3 bronze files
  -> Databricks Spark bronze/silver/gold Delta or Parquet tables
  -> MLflow-tracked logistic validation model
  -> exported gold app bundle
  -> EC2 FastAPI UI/API
```

The app intentionally avoids calling itself a draft assistant. Turbo has a short hero-selection window, so the product is framed as a quick-pick meta recommender. The headline recommendation order is now sorted by observed win-rate evidence: observed farm-position win rate when available for the selected position, otherwise rank-band hero win rate. The served model score remains visible as a secondary ranking diagnostic, not a guaranteed or fully calibrated win probability.

## ML Logic

The current artifact bundle uses support-smoothed hero strength, rank-to-all fallback for thin rank bands, rank-band p-values/Wilson intervals for hero strength, support-thresholded and shrunk ally-pair synergy, within-pull recency trend, and observed STRATZ player position rows where available. Position-specific positive boosts require one-sided binomial significance against the farm-position baseline after BH FDR correction within rank band and position. The `lane_style` request field is preserved for API compatibility, but the UI and artifacts now use farm positions: `position_1` through `position_5`. Old values such as `mid` alias to the matching farm position. Metadata tags remain a fallback only when observed position coverage is unavailable.

The scorer still computes a composite quick-pick score for auditability. With an empty team bucket, the public ranked list is ordered by `recommendation_win_rate`: actual observed position win rate only after the configured support threshold is met, otherwise rank-band hero win rate. The response also includes `recommendation_win_rate_source`, `rank_win_rate`, and `rank_smoothed_win_rate` so the UI can label the number rather than showing an unexplained score. The public UI defaults to all rank bands, flex position, and 10 quick picks. The team-comp bucket now has five slots. Once it has heroes, it passes them as `ally_heroes` and the scorer switches the sort metric to `team_comp_score`: a lineup-level composite for the selected heroes plus each candidate, using hero strength, trend, all supported pair interactions in that possible lineup, and a transparent penalty for stacking the same observed farm position. Team-aware recommendations also filter out candidates whose observed primary farm position is already occupied. Supported positive ally-pair synergy is still sorted ahead of generic solo strength, while hero strength and trend remain guardrails. The API contract is unchanged.

The current rebuilt bundle is exported from the parquet-backed Databricks medallion run plus the completed May STRATZ player-result parquet: 2,640,857 bronze matches, 5,281,712 team rows, 26,408,560 hero rows, 52,817,120 pair rows, and 26,408,500 observed STRATZ player-position rows from 2,640,850 matches. The OpenDota parquet seed currently spans `2026-05-02` to `2026-05-13`, not complete year-to-date coverage yet. Seven STRATZ no-payload match ids are excluded from observed-position evidence. The farm-position artifact has 650 FDR-significant hero-position rows across all/all-rank and rank-band views.

Local validation keeps the MLflow hero-identity logistic proof and adds a more relevant meta-feature validation:

| Validation | ROC AUC | Log Loss | Read |
| --- | ---: | ---: | --- |
| Hero-identity logistic, YTD-parquet sample | 0.5937 | 0.6796 | Composition has weak but real predictive signal. |
| Calibrated meta-feature logistic | 0.5669 | 0.6862 | Recommender features have modest ranking signal; top decile won 60.9% vs 50.0% baseline. |
| Base rate | 0.5000 | 0.6931 | No metadata. |

The Databricks MLflow run ID in `infra_notes/mlflow_run.md` is still the earlier 20,000-match logged run unless the YTD-parquet sample rerun is explicitly logged again.

## Local Run

```bash
uv run uvicorn project2.app.main:app --host 0.0.0.0 --port 8000
uv run python test_project.py
```

## Key Files

- `pipeline/`: ingestion and bronze/silver/gold table builders.
- `model/`: recommendation scorer and MLflow/logistic validation script.
- `app/`: FastAPI backend and browser UI.
- `infra_notes/`: cloud paths, row-count evidence, and deployment notes.
