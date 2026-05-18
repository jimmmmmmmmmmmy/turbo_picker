# EC2 Deployment Notes

The live Project 2 app is deployed on AWS EC2.

## Live Instance

- Instance ID: `i-03e66b24810513bbe`
- Public DNS: `ec2-35-153-132-53.compute-1.amazonaws.com`
- Public URL: `http://35.153.132.53:8000`
- Security group: `sg-05709e018d2d44e13`
- Service: `turbo-meta-picker.service`
- App directory: `/home/ubuntu/dota-analytics`

## Recreate Deployment

```bash
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv
curl -LsSf https://astral.sh/uv/install.sh | sh
cd "/path/to/Dota Analytics"
uv sync
uv run uvicorn project2.app.main:app --host 0.0.0.0 --port 8000
```

Security group:

- Inbound TCP `8000` from the instructor/grading IP range, or `0.0.0.0/0` for the grading window.
- No AWS or Databricks secrets are required by the running app.

Final test:

```bash
TURBO_META_BASE_URL=http://35.153.132.53:8000 uv run python test_project.py
```

## Static Frontend Refresh

On 2026-05-15, the public frontend was refreshed without changing the FastAPI
contract or restarting the model service.

Changes deployed:

- Added local hero portrait PNGs under `project2/app/static/hero_portraits/`.
- Updated the static UI to use portraits in recommendation cards, the score
  chart, and selected ally/exclusion previews.
- Preserved the existing routes:
  `GET /`, `GET /health`, `GET /api/meta`, and `POST /api/recommend`.

Deployment notes:

- Static bundle uploaded to:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_static_hero_portraits_clean_20260515T000920Z.tar.gz`
- Deployed through SSM to:
  `/home/ubuntu/dota-analytics/project2/app/static`
- The SSM shell did not expose the AWS CLI, so the deploy command used the
  app virtualenv's `boto3` to download the bundle from S3.
- The first tarball included macOS AppleDouble metadata files. The clean bundle
  was rebuilt with `COPYFILE_DISABLE=1 tar --no-xattrs` and redeployed.
- EC2 verification after cleanup showed exactly `127` hero PNG files and `0`
  AppleDouble files under `hero_portraits/`.

Verification:

```bash
curl -sSf http://35.153.132.53:8000/static/hero_portraits/1.png -o /tmp/public_hero_1.png
TURBO_META_BASE_URL=http://35.153.132.53:8000 uv run python test_project.py
```

Follow-up refresh on 2026-05-15:

- Static/model bundle uploaded to:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_winrate_frontend_20260515T001750Z.tar.gz`
- Deployed through SSM and restarted only `turbo-meta-picker.service`.
- Reduced recommendation-card portrait height.
- Changed the visible recommendation order to use `recommendation_win_rate`:
  observed farm-position win rate when available, otherwise rank-band hero win
  rate. The composite model `score` remains visible as a secondary diagnostic.
- Added cache-busting static links:
  `/static/styles.css?v=20260515-winrate` and
  `/static/app.js?v=20260515-winrate`.

Team-composition UX refresh on 2026-05-15:

- Changed the default public controls to `All rank bands`, `Flex`, and `10`
  top picks.
- Capped `top_k` at `10` in the FastAPI request schema and scorer so the
  visible "Highest win-rate quick picks" list matches the selected Top picks
  control.
- Replaced always-visible recommendation cards with compact quick-pick rows.
  Clicking a row expands the full evidence card with observed position win
  rate, model score, rank support, trend, p-values/q-values, position support,
  and why labels.
- Added a top "Team comp" bucket. Dragging or adding a quick-pick hero places
  that hero into `ally_heroes`, so the existing support-thresholded ally-pair
  synergy logic updates the remaining suggestions. Empty-bucket lists sort by
  observed recommendation win rate; non-empty team buckets sort by
  team-aware interaction evidence while retaining hero-strength as a guardrail.
  The later 2026-05-16 refresh replaced the row headline with the lineup-level
  `team_comp_score`.
- The app is still a Turbo quick-pick recommender, not a draft assistant.

YTD recommendation artifact refresh on 2026-05-15:

- Rebuilt `project2/app/artifacts/` from the parquet-backed Databricks gold
  tables using `project2/pipeline/export_ytd_artifacts_polars.py`.
- Deployed runtime bundle:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_ytd_recommendations_20260515T163328Z.tar.gz`
- Synced exported app artifacts to:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/gold_app_bundle/`
- Restarted `turbo-meta-picker.service`.
- Verified public `/health` showed the rebuilt data window:
  `2026-05-02T00:00:00+00:00` to `2026-05-13T23:59:56+00:00`,
  `2,640,857` matches.
- Verified the public API contract:

```bash
TURBO_META_BASE_URL=http://35.153.132.53:8000 uv run python test_project.py
```

Full May observed-position refresh on 2026-05-16:

- The lean STRATZ player-results May enrichment completed before this deploy:
  `2,640,850` fetched match payloads plus `7` permanent STRATZ no-payload match
  ids, covering the `2,640,857` OpenDota seed rows.
- The EC2 `t3.micro` could not rebuild the full artifact bundle locally; the
  Polars export was OOM-killed there. The artifact bundle was rebuilt on the
  laptop from the S3 Parquet dataset and then deployed back to EC2.
- Rebuilt `project2/app/artifacts/` with `26,408,500` observed STRATZ
  player-position rows from `2,640,850` matches.
- The current farm-position artifact has `650` FDR-significant hero-position
  rows across all/all-rank and rank-band views.
- Updated the public frontend copy to show only total match count instead of a
  start/end data window. The static cache-bust is
  `/static/app.js?v=20260516-matchcount`.
- Deployed runtime bundle:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_may_full_observed_app_20260516T025537Z.tar.gz`
- Restarted `turbo-meta-picker.service`.
- Verified public `/health` reports `2,640,857` matches and the full
  observed-position source string.
- Verified the public API contract:

```bash
TURBO_META_BASE_URL=http://35.153.132.53:8000 uv run python test_project.py
```

Team-comp score refresh on 2026-05-16:

- Increased the public team-comp bucket from four slots to five slots.
- Added lineup-level `team_comp_score` to the scorer response. In team mode,
  recommendations are sorted by the score for the selected bucket plus each
  candidate, using hero strength, trend, and all supported pair interactions in
  that possible lineup.
- A full five-hero bucket returns the current team-comp summary and no sixth
  recommendation.
- Updated visible labels: `Support` became `Observations`, and
  `Rank-band win rate` became `Win Rate`.
- Deployed code/static bundle:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_teamcomp_score_20260516T033302Z.tar.gz`
- Restarted `turbo-meta-picker.service`.
- Verified public `/api/recommend` returns `sort_metric: team_comp_score`,
  `max_team_heroes: 5`, and candidate `team_comp_score` fields.
- Verified local scorer tests and the public API contract:

```bash
uv run pytest -q tests/test_project2_scorer.py
TURBO_META_BASE_URL=http://35.153.132.53:8000 uv run python test_project.py
```

Team-comp balance correction on 2026-05-16:

- Added a farm-position stacking penalty to `team_comp_score`. The score now
  shows both pre-balance score and final score after the penalty.
- The penalty uses each hero's observed primary farm position for the selected
  rank band, with all-rank fallback when needed.
- Full five-hero buckets now render team comp statistics instead of only the
  message to remove a hero. The panel shows rank band, hero observations, pair
  observations, supported pair coverage, rank-band vs all-rank pair source,
  lineup synergy lift, primary-position spread, position penalty, and
  confidence.
- Static cache-bust changed to `20260516-teamcomp-balance`.
- Deployed code/static bundle:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_teamcomp_balance_20260516T034049Z.tar.gz`
- Deployed artifact config bundle:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_teamcomp_balance_config_20260516T034145Z.tar.gz`
- Public probe for the all-position-1 example now reports:
  `team_comp_score=0.4544`, `pre_balance=0.5544`,
  `position_penalty=0.10`, and `balance=heavily stacked positions`.

Team-aware no-overlap refresh on 2026-05-16:

- Team-aware recommendations now filter out candidates whose observed primary
  farm position is already occupied in the team bucket.
- The compact recommendation row no longer shows total rank-band hero
  observations. The visible observation count is now the hero's observed
  position support for the rendered position.
- Team Comp score is displayed as a green percentage-style score.
- Static cache-bust changed to `20260516-no-overlap-positions`.
- Deployed bundle:
  `s3://dota-analytics-project2-993445502942-us-east-1/project2/deploy/project2_no_overlap_positions_20260516T035742Z.tar.gz`
- Public probe with positions 1, 3, 4, and 5 occupied returned only position 2
  candidates.

Deployment lessons:

- SSM `AWS-RunShellScript` executes commands under `/bin/sh` unless explicitly
  wrapped with `bash -lc`; `set -o pipefail` fails under `/bin/sh`.
- A deploy command can restart the service successfully but still fail if an
  immediate localhost `curl` runs before Uvicorn is listening. Check public
  `/health` or use a retry loop rather than treating a single instant curl as
  definitive.

## SSH Timeout Lesson Learned

On 2026-05-13, the public app was reachable on HTTP port `8000`, but SSH to
`ubuntu@35.153.132.53` timed out before key exchange. The instance was running,
the VPC route table and network ACL allowed traffic, and `sshd` was active on
the instance. The problem was the security group source IP.

What happened:

- The security group allowed SSH only from stale `/32` source IPs.
- `curl https://checkip.amazonaws.com` reported `172.56.97.69`, but an actual
  SSH connection from the same laptop reached AWS as `172.56.100.158`.
- Because the security group used the HTTPS-observed IP rather than the
  SSH-observed IP, AWS dropped SSH before packets reached the instance.

Useful checks:

```bash
curl https://checkip.amazonaws.com
aws ec2 describe-security-group-rules \
  --region us-east-1 \
  --filters Name=group-id,Values=sg-05709e018d2d44e13
aws ssm send-command \
  --region us-east-1 \
  --instance-ids i-03e66b24810513bbe \
  --document-name AWS-RunShellScript \
  --parameters 'commands=["systemctl is-active ssh; ss -ltnp | grep -E \":22|:8000\""]'
```

The definitive diagnosis was temporarily opening SSH broadly, connecting once,
then reading recent SSH logs through SSM:

```bash
journalctl -u ssh --since "5 minutes ago" --no-pager
```

The log showed:

```text
Accepted publickey for ubuntu from 172.56.100.158 ...
```

Fix:

```bash
aws ec2 authorize-security-group-ingress \
  --region us-east-1 \
  --group-id sg-05709e018d2d44e13 \
  --ip-permissions '[{"IpProtocol":"tcp","FromPort":22,"ToPort":22,"IpRanges":[{"CidrIp":"172.56.100.158/32","Description":"SSH from observed SSH source IP"}]}]'
```

Then remove stale SSH `/32` rules. Keep `8000` open for grading, but keep SSH
restricted to the observed management IP.

Recovery improvement:

- Attached `DotaProject2SSMProfile` with `AmazonSSMManagedInstanceCore`.
- Rebooted the instance so `amazon-ssm-agent` registered.
- SSM is now an alternate deployment path when SSH is blocked.
