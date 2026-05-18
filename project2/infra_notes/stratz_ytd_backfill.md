# STRATZ YTD Turbo Backfill Runbook

This is a one-time data pull for Project 2 observed-position evidence. It does
not change the FastAPI app contract.

## Why The Script Uses Two Sources

STRATZ free GraphQL can enrich known match ids, but the free schema does not
provide a broad public Turbo date search. The backfill therefore uses:

- OpenDota public matches as the YTD Turbo match-id seed.
- STRATZ `match(id: ...)` GraphQL alias batches for observed player fields:
  `lane`, `role`, `roleBasic`, and `position`.

The STRATZ payloads are the source of the position evidence.

## Script

```bash
uv run python -m project2.pipeline.backfill_stratz_ytd_turbo --help
```

Default behavior:

- Seeds from January 1 of the current UTC year through the current UTC time.
- Writes resumable local output under
  `project2/sample_data/stratz_ytd_backfill/`.
- Stores STRATZ payloads as partitioned JSON files under
  `stratz_public_states/YYYY-MM-DD/<match_id>.json` for restart only.
- Materializes durable Databricks-readable Parquet datasets:
  `opendota_turbo_ytd_matches_parquet/`,
  `stratz_raw_payloads_parquet/`, and
  `stratz_observed_positions_parquet/`.
- Skips already-fetched payload files on restart.

## Recommended EC2 Command

Run inside `tmux` or `screen` on the EC2 host:

```bash
cd /home/ubuntu/dota-analytics

uv run python -m project2.pipeline.backfill_stratz_ytd_turbo \
  --start-utc 2026-01-01 \
  --end-utc 2026-05-14T00:00:00Z \
  --work-dir /home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill \
  --batch-size 5 \
  --workers 2 \
  --max-requests-per-second 6 \
  --max-requests-per-minute 120 \
  --max-requests-per-hour 1200 \
  --max-requests-per-day 12000 \
  --upload-s3 \
  --s3-prefix s3://dota-analytics-project2-993445502942-us-east-1/project2/bronze/stratz_ytd_backfill/
```

Add `--submit-databricks` only when you want to trigger the existing medallion
job after upload:

```bash
  --submit-databricks
```

The script infers the Databricks job id from
`project2/infra_notes/databricks_medallion_run.json` when possible. You can
override it with `--databricks-job-id`.

When `--submit-databricks` is used, the script passes both:

- `bronze_input_uri`: the YTD OpenDota Turbo seed Parquet dataset.
- `observed_positions_uri`: the STRATZ-derived observed-position Parquet
  dataset.

The medallion notebook keeps `observed_positions_uri` optional. If provided, it
also writes:

- `workspace.turbo_meta_picker.bronze_stratz_observed_positions`
- `workspace.turbo_meta_picker.gold_observed_position_fit`

## Required Environment

Use `.env` or shell environment variables:

```text
STRATZ_API_TOKEN
AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY
AWS_REGION or AWS_DEFAULT_REGION
DATABRICKS_HOST
DATABRICKS_TOKEN
```

Databricks variables are only required with `--submit-databricks`.

## Restart Policy

The script is designed for restart rather than manual cleanup.

If interrupted:

```bash
uv run python -m project2.pipeline.backfill_stratz_ytd_turbo \
  --skip-seed \
  --work-dir /home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill \
  --upload-s3 \
  --s3-prefix s3://dota-analytics-project2-993445502942-us-east-1/project2/bronze/stratz_ytd_backfill/
```

It scans existing STRATZ payload JSON files and fetches only missing match ids.

To rebuild the observed-position CSV from already-fetched payloads:

```bash
uv run python -m project2.pipeline.backfill_stratz_ytd_turbo \
  --finalize-only \
  --work-dir /home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill
```

## Output Files

Local:

- `opendota_turbo_ytd_matches.csv`
- `opendota_turbo_ytd_matches.summary.json`
- `stratz_public_states/YYYY-MM-DD/<match_id>.json`
- `opendota_turbo_ytd_matches_parquet/dt=YYYY-MM-DD/*.parquet`
- `stratz_raw_payloads_parquet/dt=YYYY-MM-DD/*.parquet`
- `stratz_observed_positions_parquet/dt=YYYY-MM-DD/*.parquet`
- `stratz_observed_positions_parquet.summary.json`
- `stratz_enrichment.summary.json`
- `backfill_checkpoint.json`
- `backfill_final_summary.json`
- `databricks_backfill_inputs.json`
- `failed_stratz_batches.jsonl`, only when failures occur

S3, when `--upload-s3` is set:

- OpenDota seed Parquet and summaries.
- STRATZ raw payload Parquet.
- STRATZ observed-position Parquet and summary.
- Final checkpoint and Databricks input manifest.

The local per-match JSON files are intentionally not the S3 storage format.
They are a restart cache. S3 receives partitioned Parquet datasets.

## Throttle Notes

Observed STRATZ free-token headers showed approximately:

- 8 requests/second
- 150 requests/minute
- 1,500 requests/hour
- 15,000 requests/day

The recommended command intentionally runs below those limits. With
`--batch-size 5` and `--max-requests-per-day 12000`, the theoretical daily cap
is about 60,000 enriched matches before retries and failed/empty payloads.

This makes full YTD enrichment a multi-day job if the seed contains hundreds of
thousands or millions of public Turbo matches.

## Active EC2 Run

Started on 2026-05-14 via SSM because SSH port `22` was still timing out.

- Instance: `i-03e66b24810513bbe`
- tmux session: `stratz-ytd`
- Work dir:
  `/home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill`
- Log:
  `/home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill/backfill.log`
- S3 prefix:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/bronze/stratz_ytd_backfill/`
- Date window:
  `2026-01-01` through `2026-05-14T00:00:00Z`
- Databricks notebook path updated before the run:
  `/Users/james.liu27@ncf.edu/project2/turbo_meta_medallion`

Operational setup:

- Root EBS volume expanded from 8 GB gp2 to 64 GB gp3 before starting.
- EC2 role `DotaProject2SSMRole` has a narrow inline policy for the backfill S3
  prefix and SSM parameters under `/dota-analytics/project2/`.
- Secrets are stored as SSM SecureString parameters and written to the local
  `.env` on EC2 by the deploy command; secret values are not documented here.

Initial health check:

- Session was alive in `tmux`.
- OpenDota seed phase had reached 67,000 rows for the first completed UTC day
  window, `2026-05-13T00:00:00Z` to `2026-05-14T00:00:00Z`.
- Root filesystem had about 59 GB available.

Follow-up check on 2026-05-14:

- The initial all-seed run stopped during OpenDota seeding after collecting
  2,640,857 seed rows from recent May windows.
- Failure point: OpenDota Explorer returned HTTP 400 when the script moved to
  the `2026-05-01T00:00:00Z` to `2026-05-02T00:00:00Z` window. The EC2
  OpenDota daily quota was nearly exhausted at that point.
- No STRATZ payloads had been fetched before that failure.
- A first STRATZ enrichment tranche was started from the existing seed in tmux
  session `stratz-ytd-tranche`.
- Tranche cap: 60,000 match ids, 12,000 STRATZ alias-batch requests at
  5 matches/request.
- First tranche health check: 600 STRATZ payload JSON files written, 0 failed
  match ids, and STRATZ response headers reported the expected free-tier limits
  of 8/second, 150/minute, 1,500/hour, and 15,000/day.
- Later live check confirmed the tranche was still running in `stratz-ytd-tranche`
  with 950 of 12,000 batches complete, 4,750 fetched in the checkpoint, about
  4,800 payload JSON files on disk, 0 failed ids, and about 58 GB free on root.
- Billing/progress gate at `2026-05-14T19:11:15Z`:
  - AWS Cost Explorer month-to-date through `2026-05-14` exclusive reported
    effectively `$0.00` net unblended cost. The visible nonzero line items were
    about `$0.000030` for S3 and `-$0.000030` for data transfer. EC2 compute was
    posting as `$0.00` for the billed window, likely because of free-tier or
    credit handling. Cost Explorer had not yet posted the active May 14 scrape
    costs.
  - AWS pricing API for `us-east-1` reported `t3.micro` Linux on-demand at
    `$0.0104/hour`, gp3 EBS at `$0.08/GB-month`, and S3 Standard first-tier
    storage at `$0.023/GB-month`.
  - The instance remained `running` and healthy as a `t3.micro`; root EBS was
    `64 GiB gp3`.
  - S3 prefix still had `0` objects because this tranche uploads Parquet only
    after finalization.
  - Local backfill directory was about `459 MB`, root had about `58 GB` free,
    and the script had reached `2,400/12,000` STRATZ batches, `12,000` payloads,
    and `0` failed ids.

Decision from the billing gate:

- Continue the current 60,000-match tranche to completion on EC2.
- Do not queue an automatic all-YTD STRATZ enrichment yet. With the current
  2,640,857-row seed and the conservative 12,000-request/day cap at 5 matches
  per request, full enrichment would be roughly 44 daily tranches. AWS cost is
  likely low, but STRATZ quota time and downstream ML validation are the real
  constraints.
- After the current tranche finalizes, inspect S3/Databricks row counts and run
  observed-position coverage and significance diagnostics before starting the
  next tranche or rebuilding public app artifacts.

Continuation update:

- A second tmux watcher session, `stratz-ytd-next`, was queued on EC2 at
  `2026-05-14T19:20:32Z` and refreshed at `2026-05-14T19:23:12Z`.
- It does not run in parallel with `stratz-ytd-tranche`. It waits for the active
  Python backfill process to exit.
- Before launching the next 60,000-match tranche, it checks the prior tranche
  summary/checkpoint and requires:
  - all planned batches completed,
  - at least 45,000 fetched payloads,
  - no more than 5% failed ids.
- It also waits until 24 hours and 10 minutes after the prior tranche start
  before launching the next tranche. This keeps the external STRATZ daily quota
  from being accidentally reset only inside our local process.
- If the gate passes, it starts the same `--skip-seed --max-stratz-matches
  60000 --upload-s3 --submit-databricks` command against the same work dir and
  S3 prefix, with the conservative hourly cap still set to
  `--max-requests-per-hour 1200`. Because the script skips existing STRATZ JSON
  payloads, the second tranche should continue with the next unfetched match
  ids.
- Watcher script path:
  `/home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill/queue_next_tranche.sh`
- Watcher logs:
  `/home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill/stratz_next_watcher_*.log`
- Next-tranche logs:
  `/home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill/stratz_tranche_auto_next_*.log`

Finalization update on 2026-05-15:

- The first STRATZ tranche completed the fetch phase:
  - 60,000 requested match ids
  - 59,999 fetched payloads
  - 1 failed payload
  - 12,000/12,000 batches complete
- The original finalization attempt was OOM-killed immediately after the fetch
  phase because it tried to load the 2,640,857-row OpenDota seed CSV with one
  full `pd.read_csv()` call.
- The pipeline was patched to make finalization memory-safe:
  - seed CSV is converted to partitioned Parquet in 100,000-row chunks;
  - STRATZ raw/observed Parquet writers flush bounded row buffers;
  - Databricks submission failures are recorded in the final summary instead
    of crashing after S3 upload;
  - Databricks serverless reads private S3 parquet via temporary presigned
    parquet manifests rather than anonymous `s3://` access.
- Memory-safe finalize-only run succeeded on EC2:
  - seed Parquet rows: 2,640,857
  - seed Parquet partitions: 12
  - raw STRATZ rows: 59,999
  - observed-position rows: 497,410
  - observed-position matches: 49,741
  - S3 upload: 66 objects, about 119 MB
- S3 prefix:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/bronze/stratz_ytd_backfill/`
- Databricks medallion submit-run succeeded:
  - Run ID: `366659251899223`
  - Task run ID: `242405336395949`
  - Run URL:
    `https://dbc-4a7707a4-4188.cloud.databricks.com/?o=7474653054223562#job/347238483919326/run/366659251899223`
- The next-tranche watcher was restarted with the patched script and direct
  venv Python path. It passed the prior-tranche gate and is waiting for the
  STRATZ daily quota window before fetching the next 60,000 ids.

## Automation Boundary

This backfill is not an auto-deploy pipeline.

When a tranche completes automatically, it should:

- Keep local restart/cache files on EC2.
- Materialize the durable datasets as partitioned Parquet.
- Upload the Parquet datasets and run summaries to S3.
- Submit the Databricks medallion job when the run is started with
  `--submit-databricks`.

The following steps remain manual by design:

- Inspect S3 object counts and Databricks row counts.
- Validate observed-position coverage, rank-band coverage, and position
  significance before using the new data in the recommender.
- Rebuild `project2/app/artifacts/`.
- Run local scorer tests and public API contract tests.
- Redeploy or restart the public FastAPI app.

Reason: the public Turbo Meta Picker should not publish new scoring artifacts
just because a data pull finished. The observed-position tranche may be partial
or distributionally biased, so it needs a quick ML validation pass before it
changes recommendation behavior.

## Statistics 2 Player-Results Pull

On 2026-05-15, the queued position-only next-tranche watcher was stopped before
launching another STRATZ quota window. The Statistics 2 preliminary planning Rmd
does not need full match JSON or Project 2 observed-position-only payloads. It
needs final player-result rows with `GPM`, `win`, KDA, damage, last hits,
denies, side, lane, duration, and a reproducible role proxy.

Preferred script:

```bash
uv run python -m project2.pipeline.pull_stratz_player_results --help
```

This script:

- uses the existing OpenDota Turbo seed CSV as match ids;
- requests only final STRATZ match/player result fields;
- derives `farm_position` and `role` from within-team last-hit rank;
- writes one row per player-match directly to partitioned Parquet;
- does not store full match JSON or replay/playback payloads;
- can upload the course dataset to
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/statistics2/player_match_rows/`.

Probe result:

- 10 STRATZ matches fetched in one alias batch.
- 100 player rows written.
- 0 failed matches.
- Observed STRATZ headers still reported `8/s`, `150/min`, `1500/hour`, and
  `15000/day`.
- Follow-up alias-complexity probes showed:
  - extended lean query with lane/position fields succeeds at `700`
    matches/request but fails near `900` due STRATZ complexity cap;
  - primary Rmd query succeeds at `950` and `975` matches/request but fails at
    `1000` due STRATZ complexity cap.
- The active EC2 result loop therefore uses the primary Rmd query and
  `--batch-size 950`.

EC2 queue status:

- The old `stratz-ytd-next` position-only watcher was stopped before it could
  launch another tranche.
- New tmux sessions:
  - `stats2-ytd-seed`: backpulls older OpenDota Turbo match ids from
    `2026-01-01T00:00:00Z` to `2026-05-02T00:00:00Z` into a separate seed file.
  - `stats2-player-results`: waits for the STRATZ quota window, then runs lean
    player-result tranches.
- Seed log:
  `/home/ubuntu/dota-analytics/project2/sample_data/statistics2/opendota_ytd_seed_older_20260515T172302Z.log`
- Player-result loop log:
  `/home/ubuntu/dota-analytics/project2/sample_data/statistics2/player_results_loop_fast_20260515T173547Z.log`
- Initial seed health check at `2026-05-15T17:23:41Z` showed the older seed
  backpull actively appending rows, with `34,000` new match ids written from
  the `2026-05-01T18:00:00Z` to `2026-05-02T00:00:00Z` window.
- The result loop uses the existing May seed while the older seed file is still
  being written. After the older seed process exits, the loop can build a
  de-duplicated combined seed and continue from that broader YTD seed.
- The accelerated STRATZ result loop is configured for `950` matches/request,
  `1400` requests/hour, and `14000` requests/day. This is a theoretical ceiling
  of about `1.33M` matches/hour and `13.3M` matches/day, before retries and
  failed/empty payloads.

Recommended EC2 tranche command:

```bash
cd /home/ubuntu/dota-analytics

MALLOC_ARENA_MAX=2 /home/ubuntu/dota-analytics/.venv/bin/python \
  -m project2.pipeline.pull_stratz_player_results \
  --seed-csv /home/ubuntu/dota-analytics/project2/sample_data/stratz_ytd_backfill/opendota_turbo_ytd_matches.csv \
  --work-dir /home/ubuntu/dota-analytics/project2/sample_data/statistics2 \
  --batch-size 950 \
  --workers 4 \
  --max-matches 0 \
  --max-requests-per-second 7 \
  --max-requests-per-minute 140 \
  --max-requests-per-hour 1400 \
  --max-requests-per-day 14000 \
  --upload-s3 \
  --s3-prefix s3://dota-analytics-project2-993445502942-us-east-1/project2/statistics2/player_match_rows/
```

This course-data pull should be run and validated separately from Project 2 app
artifact rebuilds.

## Artifact Refresh After Validation

Initial refresh completed on 2026-05-15:

- Rebuilt app artifacts with `project2/pipeline/export_ytd_artifacts_polars.py`.
- Source tables came from Databricks run `366659251899223`.
- The exported bundle used:
  - 2,640,857 bronze OpenDota seed matches.
  - 5,281,712 silver team rows.
  - 26,408,560 silver hero rows.
  - 52,817,120 silver hero-pair rows.
  - 497,410 STRATZ observed-position player rows from 49,741 matches.
- The artifact data window is `2026-05-02T00:00:00+00:00` through
  `2026-05-13T23:59:56+00:00`. Do not call this complete YTD coverage yet.
- A 160,000-match validation sample produced:
  - hero-identity logistic ROC AUC 0.5937, log loss 0.6796.
  - meta-feature logistic ROC AUC 0.5669, log loss 0.6862.
  - top meta-score decile win rate 60.9% vs 50.0% baseline.
- Public app deployment bundle:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_ytd_recommendations_20260515T163328Z.tar.gz`
- Public contract test passed against `http://35.153.132.53:8000`.

Full May observed-position refresh completed on 2026-05-16:

- The lean STRATZ player-results enrichment completed for the current May seed:
  `2,640,850` fetched match payloads plus `7` permanent STRATZ no-payload match
  ids, covering `2,640,857` OpenDota seed rows.
- The artifact bundle was rebuilt with the same Databricks hero/pair gold
  tables plus the completed May player-result Parquet as the observed
  farm-position source.
- Current exported bundle uses:
  - 2,640,857 bronze OpenDota seed matches.
  - 5,281,712 silver team rows.
  - 26,408,560 silver hero rows.
  - 52,817,120 silver hero-pair rows.
  - 26,408,500 STRATZ observed-position player rows from 2,640,850 matches.
  - 650 FDR-significant hero-position rows across all/all-rank and rank-band
    views.
- The EC2 `t3.micro` was too small to rebuild this artifact in place; the
  Polars export was OOM-killed there. The bundle was rebuilt locally from S3
  Parquet and deployed back to EC2.
- Public app deployment bundle:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_may_full_observed_app_20260516T025537Z.tar.gz`
- Public frontend now shows total match count instead of the start/end data
  window.
- Public contract test passed against `http://35.153.132.53:8000`.

## Lean Player-Result Completion Hook

Added on 2026-05-15 after the memory-safe STRATZ loop was restarted on EC2.

- Watcher script:
  `project2/pipeline/watch_stratz_player_results_completion.py`
- EC2 tmux session:
  `stats2-player-results-watch`
- Local marker:
  `/home/ubuntu/dota-analytics/project2/sample_data/statistics2/player_results_may_complete.json`
- S3 marker written on completion:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/statistics2/player_match_rows/player_results_may_complete.json`

Completion rule:

- Count seed rows from the May OpenDota seed CSV.
- Count fetched match ids from `player_results_fetched_match_ids.txt`.
- Count only permanent STRATZ no-payload failures from
  `player_results_failed_batches.jsonl`, defined as `status_code == 200` and no
  error string. Transient DNS/HTTP failures are ignored and must keep retrying.
- Mark complete when `fetched_ids + permanent_no_payload_ids >= seed_rows`.

The hook is intentionally conservative: when complete, it writes the marker,
uploads it to S3, and writes `player_results_ready_for_rebuild.txt` on EC2. It
does not rebuild or redeploy the public app automatically. The 2026-05-16 app
refresh was a manual rebuild, validation, and deploy after this marker appeared.
