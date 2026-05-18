# Statistics 2 Data Dictionary

Last updated: 2026-05-16

This dictionary documents the Dota 2 Turbo player-match dataset for the
Statistics 2 course project. It is separate from the Turbo Meta Picker serving
artifacts. The course project uses one row per player in a public Turbo match
to study:

```text
How do player role and performance metrics affect individual performance and match outcomes in Turbo Dota 2?
```

The current dataset is large enough for the preliminary project plan: it has
more than 2.6 million matches and more than 26 million player rows.

## Current Snapshot

| Item | Value |
|---|---:|
| Match window | 2026-05-02 through 2026-05-13 UTC |
| OpenDota seed matches | 2,640,857 |
| STRATZ fetched match payloads | 2,640,850 |
| Permanent STRATZ no-payload match ids | 7 |
| Player rows | 26,408,500 |
| Distinct heroes | 127 |
| Rows per match | 10 |
| Local parquet size | about 406 MB |
| S3 format | partitioned Parquet |

Important scope note: this is the completed May seed enrichment, not full
year-to-date coverage. Do not describe it as all 2026 Turbo games yet.

## Primary Dataset

Local path:

```text
project2/sample_data/statistics2/player_match_rows_parquet/
```

S3 path:

```text
s3://dota-analytics-project2-993445502942-us-east-1/project2/statistics2/player_match_rows/player_match_rows_parquet/
```

Grain:

```text
one row = one player in one public Dota 2 Turbo match
```

Primary grouping keys:

- `match_id`: one match.
- `side`: `radiant` or `dire`.
- `player_slot`: player slot within the match.
- `hero_id`: hero played by that player.

The dataset is partitioned by date directory, for example:

```text
player_match_rows_parquet/dt=2026-05-13/part-00104.parquet
```

When reading the dataset, use a parquet dataset reader so the `dt` partition is
available. In Polars, set `hive_partitioning=True`; in R `arrow`, use
`open_dataset()`.

## Date Partitions

| Date | Matches | Player rows |
|---|---:|---:|
| 2026-05-02 | 246,795 | 2,467,950 |
| 2026-05-03 | 247,829 | 2,478,290 |
| 2026-05-04 | 204,973 | 2,049,730 |
| 2026-05-05 | 204,878 | 2,048,780 |
| 2026-05-06 | 188,602 | 1,886,020 |
| 2026-05-07 | 201,967 | 2,019,670 |
| 2026-05-08 | 217,657 | 2,176,570 |
| 2026-05-09 | 241,699 | 2,416,990 |
| 2026-05-10 | 257,757 | 2,577,570 |
| 2026-05-11 | 224,624 | 2,246,240 |
| 2026-05-12 | 203,778 | 2,037,780 |
| 2026-05-13 | 200,291 | 2,002,910 |

## Access Instructions

### Option A: Use The Local Repo Copy

From the repository root:

```bash
cd "/Users/jamesliu/Portfolio Projects/Dota Analytics"
ls project2/sample_data/statistics2/player_match_rows_parquet
```

Use this option on James's laptop or any machine where the parquet directory has
already been synced.

### Option B: Sync From S3

Prerequisites:

- AWS CLI installed.
- IAM access to bucket `dota-analytics-project2-993445502942-us-east-1`.
- A local AWS profile, recommended name: `dota-project2`.

Configure credentials:

```bash
aws configure --profile dota-project2
```

Verify access:

```bash
AWS_PROFILE=dota-project2 aws s3 ls \
  s3://dota-analytics-project2-993445502942-us-east-1/project2/statistics2/player_match_rows/player_match_rows_parquet/
```

Sync the dataset:

```bash
cd "/path/to/Dota Analytics"

AWS_PROFILE=dota-project2 aws s3 sync \
  s3://dota-analytics-project2-993445502942-us-east-1/project2/statistics2/player_match_rows/player_match_rows_parquet/ \
  project2/sample_data/statistics2/player_match_rows_parquet/
```

Do not commit synced parquet files to git.

### Minimal IAM Policy For Teammates

Grant read-only access to the Statistics 2 prefix:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:ListBucket"],
      "Resource": "arn:aws:s3:::dota-analytics-project2-993445502942-us-east-1",
      "Condition": {
        "StringLike": {
          "s3:prefix": [
            "project2/statistics2/player_match_rows/*"
          ]
        }
      }
    },
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": "arn:aws:s3:::dota-analytics-project2-993445502942-us-east-1/project2/statistics2/player_match_rows/*"
    }
  ]
}
```

## Reading The Data

### R

Install packages:

```r
install.packages(c(
  "arrow", "dplyr", "ggplot2", "broom", "car", "pROC", "caret"
))
```

Open the parquet dataset:

```r
library(arrow)
library(dplyr)

player_rows <- open_dataset(
  "project2/sample_data/statistics2/player_match_rows_parquet",
  format = "parquet"
)

player_rows %>%
  summarise(
    player_rows = n(),
    matches = n_distinct(match_id),
    min_date = min(dt),
    max_date = max(dt)
  ) %>%
  collect()
```

For modeling, collect only the columns you need:

```r
model_rows <- player_rows %>%
  select(
    match_id, dt, side, role, farm_position, win, gpm,
    kills, deaths, assists, hero_damage, tower_damage,
    last_hits, denies, xp_per_minute, level, match_duration,
    match_minutes, hero_healing, hero_id
  ) %>%
  collect() %>%
  mutate(
    side = factor(side),
    role = factor(role),
    farm_position = factor(farm_position),
    win = as.integer(win)
  )
```

### Python / Polars

```python
import polars as pl

player_rows = pl.scan_parquet(
    "project2/sample_data/statistics2/player_match_rows_parquet/**/*.parquet",
    hive_partitioning=True,
)

summary = player_rows.select(
    pl.len().alias("player_rows"),
    pl.col("match_id").n_unique().alias("matches"),
    pl.col("dt").min().alias("min_dt"),
    pl.col("dt").max().alias("max_dt"),
).collect()

print(summary)
```

## Column Dictionary

### Match Identifiers And Time

| Column | Type | Definition | Course use |
|---|---|---|---|
| `match_id` | integer | Dota/STRATZ match id. | Join key and grouping variable. |
| `start_time` | integer | Unix timestamp from STRATZ, seconds. | Raw time field. |
| `start_time_utc` | string | UTC timestamp derived from `start_time`. | Reporting and audit. |
| `dt` | date | Hive partition date from match start time. | Filtering by date. |
| `match_duration` | integer | Match duration in seconds. | Predictor for regression. |
| `match_minutes` | float | `match_duration / 60`. | Easier plotting and interpretation. |
| `game_mode` | string | STRATZ game mode. Current rows are Turbo. | Source filter audit. |
| `source` | string | Source label, currently `stratz_player_results`. | Provenance. |

### Match Context

| Column | Type | Definition | Course use |
|---|---|---|---|
| `did_radiant_win` | boolean | Match-level Radiant win flag. | Check against player-level `win`. |
| `bracket` | integer | STRATZ bracket if fetched. Current lean pull did not populate it. | Not available in current dataset. |
| `rank_band` | string | Rank band derived from bracket. Current rows are `all`. | Do not use as a rank predictor yet. |
| `average_rank` | integer | STRATZ average rank if fetched. Current lean pull did not populate it. | Not available in current dataset. |
| `game_version_id` | integer | STRATZ game version if fetched. Current lean pull did not populate it. | Not available in current dataset. |

### Player And Hero

| Column | Type | Definition | Course use |
|---|---|---|---|
| `steam_account_id` | integer | Player account id if fetched. Current lean pull did not populate it. | Not used. |
| `player_slot` | integer | STRATZ/Dota player slot. | Player uniqueness inside match. |
| `hero_id` | integer | Dota hero id. | Optional fixed effect or descriptive grouping. |
| `is_radiant` | boolean | Whether the player was on Radiant. | Raw side flag. |
| `side` | string | `radiant` or `dire`. | Main categorical predictor. |
| `win` | integer | Player team outcome, 1 for win and 0 for loss. | Logistic regression response. |

### Core Performance Metrics

| Column | Type | Definition | Course use |
|---|---|---|---|
| `gpm` | integer | Gold per minute. | Primary linear regression response. |
| `xp_per_minute` | integer | Experience per minute. | Predictor; check collinearity with `level`. |
| `kills` | integer | Final kills. | Predictor. |
| `deaths` | integer | Final deaths. | Predictor. |
| `assists` | integer | Final assists. | Predictor. |
| `level` | integer | Final hero level. | Predictor; may be redundant with XP and duration. |
| `last_hits` | integer | Final last-hit count. | Predictor and role-construction input. |
| `denies` | integer | Final deny count. | Predictor. |
| `hero_damage` | integer | Damage dealt to enemy heroes. | Predictor. |
| `tower_damage` | integer | Damage dealt to towers. | Predictor. |
| `hero_healing` | integer | Healing done to allied heroes. | Optional support-oriented predictor. |

### Optional Or Currently Sparse Metrics

These columns exist in the schema but are 100% null in the current lean May
pull because they were omitted from the high-throughput STRATZ query:

| Column | Type | Definition | Recommendation |
|---|---|---|---|
| `net_worth` | integer | Final net worth if fetched. | Do not use in current models. |
| `gold` | integer | Final unspent gold if fetched. | Do not use in current models. |
| `gold_spent` | integer | Gold spent if fetched. | Do not use in current models. |
| `imp` | integer | STRATZ IMP if fetched. | Do not use in current models. |
| `award` | string | STRATZ award if fetched. | Do not use in current models. |
| `party_id` | integer | Party id if fetched. | Do not use in current models. |
| `leaver_status` | string | Leaver status if fetched. | Do not use in current models. |

If these variables become important, rerun the pull with a richer GraphQL
fragment and document the new missingness before adding them to the course
analysis.

### Lane And Role

| Column | Type | Definition | Course use |
|---|---|---|---|
| `lane_raw` | string | Raw STRATZ lane if fetched. Current lean pull did not populate it. | Not available in current dataset. |
| `lane` | string | Normalized lane. Current value is `unknown` for all rows. | Do not use in current models. |
| `stratz_role` | string | Raw STRATZ role if fetched. Current lean pull did not populate it. | Not available in current dataset. |
| `stratz_role_basic` | string | Raw STRATZ basic role if fetched. Current lean pull did not populate it. | Not available in current dataset. |
| `stratz_position` | string | Raw STRATZ position if fetched. Current lean pull did not populate it. | Not available in current dataset. |
| `farm_position` | integer | Derived within each match-side from last-hit rank: 1 is most last hits, 5 is fewest. | Main observed farm-priority variable. |
| `role` | string | Derived from `farm_position`: positions 1-3 are `core`, positions 4-5 are `support`. | Main categorical predictor. |

## Derived Role Rule

The course project should use the derived farm-priority role unless a later
dataset explicitly includes reliable STRATZ position labels.

Rule:

1. Group rows by `match_id` and `side`.
2. Sort each five-player side by descending `last_hits`.
3. Break ties by `hero_id`, then `player_slot`.
4. Assign `farm_position = 1` to the highest last-hit player.
5. Assign `farm_position = 5` to the lowest last-hit player.
6. Assign `role = "core"` for farm positions 1, 2, and 3.
7. Assign `role = "support"` for farm positions 4 and 5.

This is not a perfect Dota role classifier. It is an observed, reproducible
Turbo farm-priority proxy. It is more defensible for the Statistics 2 project
than hand-curated hero labels.

Current role counts:

| Role | Side | Rows |
|---|---|---:|
| core | radiant | 7,922,550 |
| core | dire | 7,922,550 |
| support | radiant | 5,281,700 |
| support | dire | 5,281,700 |

## Current Missingness

The following planned modeling columns have zero missing values in the current
May parquet:

- `gpm`
- `win`
- `kills`
- `deaths`
- `assists`
- `hero_damage`
- `tower_damage`
- `last_hits`
- `denies`
- `xp_per_minute`
- `level`
- `match_duration`
- `role`
- `farm_position`
- `side`

The following fields are not usable in the current lean pull:

- `lane`: all rows are `unknown`.
- `rank_band`: all rows are `all`.
- `bracket`, `average_rank`, `game_version_id`: all null.
- `net_worth`, `gold`, `gold_spent`, `imp`, `award`, `party_id`,
  `leaver_status`: all null.
- `stratz_role`, `stratz_role_basic`, `stratz_position`: all null.

## Basic Descriptive Checks

Current whole-dataset summary:

| Metric | Value |
|---|---:|
| Mean GPM | 1,036.52 |
| Median GPM | 1,002 |
| Mean match length | 26.16 minutes |
| Median match length | 25.02 minutes |
| Mean kills | 6.61 |
| Mean deaths | 6.80 |
| Mean assists | 12.24 |
| Win rate | 0.5000 |

The exact win rate is expected because each match contributes five winning
player rows and five losing player rows.

## Cleaning Rules

Use these rules before creating descriptive tables or models:

1. Keep the current dataset as Turbo-only.
2. Keep one row per player-match.
3. Convert `side`, `role`, and `farm_position` to factors in R.
4. Treat `win` as a 0/1 binary response.
5. Use `match_duration` in seconds for modeling; use `match_minutes` for plots.
6. Do not use `lane` or `rank_band` in the current model because they are not
   populated in this lean pull.
7. Do not use currently null optional variables.
8. Do not remove outliers automatically. Flag influential rows, then report a
   sensitivity model if needed.

## Planned Course Analyses

### Descriptive Tables

```r
model_rows %>% count(role)
model_rows %>% count(side)
model_rows %>% count(farm_position)

model_rows %>%
  group_by(role, side) %>%
  summarise(
    n = n(),
    mean_gpm = mean(gpm),
    median_gpm = median(gpm),
    win_rate = mean(win),
    mean_kills = mean(kills),
    mean_deaths = mean(deaths),
    mean_assists = mean(assists),
    .groups = "drop"
  )
```

### Required Visualizations

```r
library(ggplot2)

ggplot(model_rows, aes(x = role, y = gpm)) +
  geom_boxplot() +
  facet_wrap(~ side)

model_rows %>%
  group_by(role, side) %>%
  summarise(win_rate = mean(win), .groups = "drop") %>%
  ggplot(aes(x = role, y = win_rate, fill = side)) +
  geom_col(position = "dodge")
```

### Categorical And Mean-Comparison Tests

```r
chisq.test(table(model_rows$role, model_rows$win))
chisq.test(table(model_rows$side, model_rows$win))
t.test(gpm ~ side, data = model_rows)
anova(lm(gpm ~ role, data = model_rows))
```

## Linear Regression Plan

Response:

```text
gpm
```

Recommended first model:

```r
library(car)
library(broom)

lm_full <- lm(
  gpm ~ role + side + kills + deaths + assists + hero_damage +
    tower_damage + last_hits + denies + xp_per_minute + level +
    match_duration,
  data = model_rows
)

summary(lm_full)
car::vif(lm_full)
tidy(lm_full, conf.int = TRUE)
glance(lm_full)
```

Collinearity checks:

```r
numeric_predictors <- model_rows %>%
  select(
    kills, deaths, assists, hero_damage, tower_damage, last_hits,
    denies, xp_per_minute, level, match_duration
  )

cor(numeric_predictors, use = "complete.obs")
```

Reduced-model comparison:

```r
lm_reduced <- lm(
  gpm ~ role + side + kills + deaths + assists + tower_damage +
    last_hits + xp_per_minute + match_duration,
  data = model_rows
)

AIC(lm_reduced, lm_full)
BIC(lm_reduced, lm_full)
anova(lm_reduced, lm_full)
summary(lm_full)$adj.r.squared
```

Do not include `net_worth` in the current primary model. It is not populated in
this lean pull, and even if added later it is mechanically close to accumulated
gold.

## Diagnostics And Influence

```r
par(mfrow = c(2, 2))
plot(lm_full)

model_rows$std_resid <- rstandard(lm_full)
model_rows$leverage <- hatvalues(lm_full)
model_rows$cooks_d <- cooks.distance(lm_full)

n <- nobs(lm_full)
p <- length(coef(lm_full))

influence_flags <- model_rows %>%
  mutate(
    high_std_resid = abs(std_resid) > 3,
    high_leverage = leverage > (2 * p / n),
    high_cooks_d = cooks_d > (4 / n)
  ) %>%
  filter(high_std_resid | high_leverage | high_cooks_d)
```

Flagged rows should be reviewed and used for sensitivity analysis. They should
not be dropped automatically.

## Logistic Regression Plan

Response:

```text
win
```

Recommended first model:

```r
glm_full <- glm(
  win ~ role + side + kills + deaths + assists + hero_damage +
    tower_damage + last_hits + denies + xp_per_minute + level +
    match_duration,
  data = model_rows,
  family = binomial()
)

summary(glm_full)
exp(cbind(odds_ratio = coef(glm_full), confint(glm_full)))
```

Model comparison and classification:

```r
library(pROC)
library(caret)

glm_reduced <- glm(
  win ~ role + side + kills + deaths + assists + hero_damage +
    tower_damage + last_hits + xp_per_minute,
  data = model_rows,
  family = binomial()
)

anova(glm_reduced, glm_full, test = "Chisq")

model_rows$pred_win_prob <- predict(glm_full, type = "response")
model_rows$pred_win <- ifelse(model_rows$pred_win_prob >= 0.5, 1, 0)

confusionMatrix(
  factor(model_rows$pred_win, levels = c(0, 1)),
  factor(model_rows$win, levels = c(0, 1)),
  positive = "1"
)

roc_obj <- roc(model_rows$win, model_rows$pred_win_prob)
auc(roc_obj)
plot(roc_obj)
```

Interpret logistic regression as association, not causal proof. The same match
contributes 10 player rows, so observations are not perfectly independent. If
time permits, add a sensitivity check by sampling one player per match or by
fitting models on match-level aggregates.

## Known Limitations

- The dataset is May-only, not full YTD.
- The current lean query did not populate lane, rank, STRATZ role, or STRATZ
  position fields.
- Derived `role` is based on final last-hit rank, so it is a farm-priority
  proxy, not a true pre-game role assignment.
- Player rows within the same match are statistically dependent.
- Public-match data does not control for player skill, party queues, or hidden
  matchmaking variables.
- Large sample size means tiny differences can become statistically significant.
  Report effect sizes and plots, not only p-values.

## Reproducible Pull Command

The completed May dataset was produced by the lean STRATZ player-results pull.
This command is resumable and stores partitioned parquet, not full match JSON:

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

Completion marker from the May pull:

```text
project2/sample_data/statistics2/player_results_may_complete.json
```

Summary file:

```text
project2/sample_data/statistics2/player_results_summary.json
```

## Team Handoff Checklist

Before sharing results, every teammate should confirm:

- They are using the same parquet path or same S3 sync.
- Their row count is 26,408,500 player rows.
- Their distinct match count is 2,640,850.
- `role` means the derived farm-priority role.
- `lane` and `rank_band` are not used in the current primary models.
- Logistic results are described as associations, not causal effects.
- Reported p-values are paired with effect sizes and practical interpretation.
