# Turbo Meta Picker

Public Project 2 repository for a Dota 2 Turbo quick-pick recommendation app.

## Submission Links

- Live application: `http://35.153.132.53:8000`
- Root test script: `test_project.py`
- One-page write-up: `writeup.pdf`
- Main app package: `project2/`

Run the end-to-end live test from the repository root:

```bash
uv run python test_project.py
```

The test defaults to the live AWS EC2 URL. It does not require AWS credentials,
Databricks tokens, API keys, auth headers, or a `.env` file.

## What It Predicts

Turbo Meta Picker recommends Dota 2 Turbo heroes for the short pick window.
Given a rank band, farm position or flex selection, selected ally heroes, and
excluded heroes, it returns ranked public-meta hero recommendations with
win-rate evidence, confidence labels, team-composition score, and pair-synergy
context. It is a quick-pick recommender, not a guarantee that one lobby will be
won.

## Architecture

```text
OpenDota public Turbo matches + STRATZ player-result payloads
  -> AWS S3 bronze parquet
  -> Databricks Spark bronze/silver/gold medallion tables
  -> MLflow validation run
  -> exported read-only gold app bundle
  -> AWS EC2 FastAPI app
  -> browser UI and test_project.py
```

The EC2 app serves a frozen artifact bundle from `project2/app/artifacts/`.
Prediction requests do not call OpenDota, STRATZ, AWS, or Databricks at runtime.

## Current Data And Metrics

The current served bundle covers the May 2-13, 2026 OpenDota seed:

- Bronze matches: `2,640,857`
- Silver team rows: `5,281,712`
- Silver hero rows: `26,408,560`
- Silver ally-pair rows: `52,817,120`
- Observed STRATZ player-position rows: `26,408,500`
- Gold hero rows: `635`
- Gold pair rows: `40,004`
- Rank-aware farm-position rows: `3,810`

Validation uses grouped-by-match splits. On a 160,000-match sample:

- Hero-identity logistic proof: ROC AUC `0.5937`, log loss `0.6796`
- Served meta-feature logistic: ROC AUC `0.5669`, log loss `0.6862`
- Base-rate log loss: `0.6931`
- Top meta-score decile win rate: `60.9%` versus `50.0%` baseline

The honest claim is modest ranking lift from public-meta evidence, not calibrated
single-match certainty.

## Repository Layout

```text
project2/app/          FastAPI service, browser UI, static assets, serving artifacts
project2/model/        Recommender and logistic validation/training code
project2/pipeline/     OpenDota/STRATZ ingestion and medallion/artifact builders
project2/infra_notes/  Run evidence, cloud paths, MLflow, and EC2 notes
infra/                 Reproducible EC2/systemd/Terraform deployment assets
notebooks/             Pipeline and modeling notebooks used during development
queries/               STRATZ GraphQL query files
tests/                 Focused scorer tests
test_project.py        Live end-to-end grading script
writeup.pdf            One-page system write-up
```

Large raw and intermediate data files are intentionally excluded from Git. Their
cloud locations and row-count evidence are documented in
`project2/infra_notes/cloud_paths.md` and `project2/infra_notes/ec2_deployment.md`.

## Local App Run

```bash
uv sync
uv run uvicorn project2.app.main:app --host 0.0.0.0 --port 8000
```

Then open `http://127.0.0.1:8000`.

To point the test script at a local server instead of the live EC2 instance:

```bash
TURBO_META_BASE_URL=http://127.0.0.1:8000 uv run python test_project.py
```

## Key Cloud Details

- AWS region: `us-east-1`
- Live EC2 URL: `http://35.153.132.53:8000`
- S3 bucket: `dota-analytics-project2-993445502942-us-east-1`
- S3 exported app bundle: `s3://dota-analytics-project2-993445502942-us-east-1/project2/gold_app_bundle/`
- Databricks schema: `workspace.turbo_meta_picker`
- MLflow run: `e206ee8aef604742ac416341e8900e2d`

No credentials are committed to this repository.
