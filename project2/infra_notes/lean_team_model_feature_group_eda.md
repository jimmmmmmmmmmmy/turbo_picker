# Lean Team Model Feature Group EDA

Date: 2026-05-16

Purpose: evaluate what team-comp dynamics can be learned from the full lean
Turbo dataset without richer timeline data.

## Count Check

`Total matches: 2,640,857` is a match count, not a row count.

Local parquet verification:

- OpenDota/STRATZ lean match parquet rows: 2,640,857.
- Distinct `match_id`: 2,640,857.
- Team rows after expanding radiant/dire: 5,281,714.

Artifact metadata also records:

- `data_window.matches`: 2,640,857.
- `observed_position_rows`: 26,408,500 player rows.
- `observed_position_matches`: 2,640,850 matches.

The 7-match gap between lean match rows and observed-position matches is small
and consistent with no-payload/no-position edge cases in the STRATZ enrichment.

## Script

```bash
uv run python project2/model/analyze_lean_team_feature_groups.py \
  --output-dir project2/sample_data/lean_team_model_eda
```

Outputs:

- `project2/sample_data/lean_team_model_eda/metrics.json`
- `project2/sample_data/lean_team_model_eda/lean_team_feature_group_eda.md`

The script uses a match-id holdout split. Hero and pair priors are trained on
the training split only, then scored on held-out teams.

Observed-position features use position distribution/support only. They do not
use observed-position win rates, to avoid outcome leakage.

## Feature Groups

All variants include side as a control.

1. `hero_only_baseline`
   - Hero multi-hot composition.

2. `hero_plus_observed_position_shape`
   - Hero composition plus observed primary-position counts, duplicate/missing
     role counts, position entropy, pick-share/support summaries.

3. `hero_plus_lane_pair_features`
   - Adds safe-lane pair, offlane pair, mid-primary strength, and clean-layout
     features inferred from observed primary positions.

4. `hero_plus_pair_synergy_features`
   - Adds train-only all-rank pair synergy summaries across the 10 lineup pairs.

5. `rank_band_interactions`
   - Adds hero x rank-band features and rank-aware pair features.

Duration buckets were not evaluated because the full lean parquet used here
does not contain duration.

## Results

Held-out set:

- Matches: 527,998.
- Team rows: 1,055,996.

| Variant | Features | ROC AUC | Log loss | Top-bottom lift |
| --- | ---: | ---: | ---: | ---: |
| hero_only_baseline | 157 | 0.5858 | 0.6818 | 26.01 pp |
| hero_plus_observed_position_shape | 171 | 0.5840 | 0.6824 | 25.53 pp |
| hero_plus_lane_pair_features | 178 | 0.5771 | 0.6841 | 23.55 pp |
| hero_plus_pair_synergy_features | 184 | 0.5852 | 0.6819 | 26.49 pp |
| rank_band_interactions | 813 | 0.5850 | 0.6822 | 26.38 pp |

## Interpretation

The full lean data has a real composition signal. The hero-only model already
gets most of it: AUC 0.5858 and 26.0 percentage points of top-vs-bottom decile
lift.

Pair synergy is still useful, but mostly as a ranking/labeling signal rather
than a broad AUC improvement. It slightly improves top-vs-bottom decile lift
to 26.49 pp.

Observed-position shape and lane-pair summaries did not improve held-out AUC in
this setup. That does not mean they are useless for UX; it means they should be
used as descriptive labels or guardrails, not as a claimed predictive lift.

Rank-band interactions also did not beat hero-only on held-out AUC. This argues
for keeping rank-band effects shrinked/guardrailed rather than overfitting a
large rank-specific model.

## Product Implication

From lean data alone, defensible player-facing cards are:

- Team shape: `Cohesive`, `Balanced`, `Star-driven`, `Low synergy`.
- Strongest lane: `Safe lane`, `Off lane`, `Mid-led`, `Even lanes`.
- Farm profile: `Low greed`, `Balanced farm`, `Farm hungry`, `Greedy`.
- Risk: `Role stress`, `Low synergy`, `Rank-specific`, `Unclear`.

Do not ship:

- `Best window: Early/Mid/Late`.
- `Falls off late`.
- `Take fights`.
- `Push/siege`.
- `Objective timing`.

Those require duration or richer timeline/objective data at full scale.
