# Cloud Paths And Run Evidence

Fill this file after the S3 and Databricks runs. Do not include credentials.

## AWS

- Region: `us-east-1`
- S3 bucket: `dota-analytics-project2-993445502942-us-east-1`
- S3 parquet bronze URI: `s3://dota-analytics-project2-993445502942-us-east-1/project2/bronze/stratz_ytd_backfill/`
- S3 OpenDota seed parquet: `s3://dota-analytics-project2-993445502942-us-east-1/project2/bronze/stratz_ytd_backfill/opendota_turbo_ytd_matches_parquet/`
- S3 STRATZ observed-position parquet, first STRATZ match-payload tranche: `s3://dota-analytics-project2-993445502942-us-east-1/project2/bronze/stratz_ytd_backfill/stratz_observed_positions_parquet/`
- S3 lean STRATZ player-result parquet, completed May enrichment: `s3://dota-analytics-project2-993445502942-us-east-1/project2/statistics2/player_match_rows/player_match_rows_parquet/`
- S3 exported app bundle URI: `s3://dota-analytics-project2-993445502942-us-east-1/project2/gold_app_bundle/`
- Bucket controls: public access blocked, AES256 default encryption, versioning enabled.

## Databricks

- Workspace URL: `https://dbc-4a7707a4-4188.cloud.databricks.com`
- Serverless medallion run ID: `384140194302875`
- Task run ID: `70001381162576`
- SQL warehouse used for verification: `Serverless Starter Warehouse` (`0801c31361edadce`)
- Catalog/schema: `workspace.turbo_meta_picker`
- Bronze table/path: `workspace.turbo_meta_picker.bronze_opendota_public_turbo_matches`
- Silver tables:
  - `workspace.turbo_meta_picker.silver_turbo_matches`
  - `workspace.turbo_meta_picker.silver_turbo_team_matches`
  - `workspace.turbo_meta_picker.silver_turbo_hero_matches`
  - `workspace.turbo_meta_picker.silver_turbo_hero_pairs`
- Gold tables:
  - `workspace.turbo_meta_picker.gold_hero_meta`
  - `workspace.turbo_meta_picker.gold_hero_pair_synergy`
  - `workspace.turbo_meta_picker.gold_observed_position_fit`
  - `workspace.turbo_meta_picker.bronze_stratz_observed_positions`

## Local Artifact Build Row Counts

These counts come from the successful Databricks serverless medallion run
`366659251899223` and the Polars artifact export on 2026-05-16. Hero and pair
gold tables come from Databricks; observed farm-position evidence comes from the
completed May STRATZ player-result parquet.

| Layer | Table | Rows |
| --- | --- | ---: |
| Bronze | public Turbo matches | 2,640,857 |
| Silver | matches | 2,640,856 |
| Silver | team-match rows | 5,281,712 |
| Silver | hero-match rows | 26,408,560 |
| Silver | hero-pair rows | 52,817,120 |
| Bronze | STRATZ observed-position player rows | 26,408,500 |
| Bronze | STRATZ observed-position matches | 2,640,850 |
| Gold | hero meta rows | 635 |
| Gold | hero-pair rows | 40,004 |
| Gold | rank-aware farm-position rows | 3,810 |

## Final Cloud Run Checklist

- [x] Upload OpenDota Turbo seed parquet and STRATZ observed-position parquet to S3.
- [x] Run `project2/pipeline/databricks_turbo_meta_medallion.py` in Databricks.
- [x] Replace placeholder table paths and counts above with final cloud evidence.
- [x] Export final gold app bundle to `project2/app/artifacts/` with `project2/pipeline/export_ytd_artifacts_polars.py`.
