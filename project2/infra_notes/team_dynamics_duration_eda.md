# Team Dynamics Duration EDA

Date: 2026-05-16

Purpose: test whether Turbo lineups can get simple player-facing dynamics
labels, such as tempo, best window, game plan, and risk, without exposing
internal confidence/support metrics in the frontend.

## Prototype Scope

Script:

```bash
uv run python project2/model/analyze_team_dynamics_duration.py \
  --input-glob 'project2/sample_data/stratz_ytd_turbo_states/*.json' \
  --output-dir project2/sample_data/team_dynamics_eda \
  --minimum-pair-support 15
```

Inputs:

- 3,000 local raw STRATZ Turbo state JSON matches.
- 6,000 team rows.
- Match duration, final team win, lineup heroes, STRATZ position, and lane
  outcome fields.

Duration buckets are quantile-based for the subset:

- Short: <= 22.6 minutes.
- Standard: <= 28.2 minutes.
- Long: > 28.2 minutes.

Outputs:

- `project2/sample_data/team_dynamics_eda/team_rows.parquet`
- `project2/sample_data/team_dynamics_eda/hero_duration_profiles.parquet`
- `project2/sample_data/team_dynamics_eda/pair_duration_profiles.parquet`
- `project2/sample_data/team_dynamics_eda/heldout_team_dynamics_scores.parquet`
- `project2/sample_data/team_dynamics_eda/metrics.json`
- `project2/sample_data/team_dynamics_eda/team_dynamics_duration_eda.md`

## Current Result

This is promising enough to continue, but not strong enough to ship as a
polished public claim yet.

Held-out rows: 1,500 team rows from 750 matches.

Metrics:

- Overall duration-oracle AUC: 0.536.
- Standard-window proxy AUC: 0.547.
- Short-bucket AUC: 0.549.
- Standard-bucket AUC: 0.544.
- Long-bucket AUC: 0.512.
- Predicted lane-pressure score vs observed lane outcome correlation: 0.114.

Interpretation:

- Short-game signal is the most encouraging. The held-out short-game top
  decile had a 65.4% win rate versus 34.6% in the bottom decile.
- Standard-game signal is mild.
- Long-game signal is weak on this subset.
- Hero-only scoring is nearly identical to hero-plus-pair scoring, which
  means the current 3,000-match subset does not have enough repeated pair
  support for pair timing dynamics to matter much yet.

## UI Taxonomy

Keep exactly four labels per category for the initial frontend concept.

Tempo:

- Fast
- Balanced
- Scaling
- Flexible

Best window:

- Early
- Mid
- Late
- Flexible

Game plan:

- Push pace
- Snowball lanes
- Scale safely
- Play balanced

Risk:

- Falls off late
- Needs lanes
- Needs clean fights
- Unclear timing

Do not show p-values, support, confidence, pair coverage, or caveat text in
the player-facing card. Keep those fields internal.

## Missing Dimensions

The subset EDA says duration profiles are useful, but duration alone is not
enough to infer all team dynamics.

Still missing:

- Push/siege evidence from tower and objective timing.
- Fight identity from kill/fight timing or combat event summaries.
- Catch/frontline/siege labels from hero tags or richer event features.
- Better lane-snowball modeling from pre-pick hero-position lane outcome
  priors.
- Enough data for reliable pair-level duration profiles.

`Take fights` should not be a first-version label unless we add fight/combat
features. In the duration-only prototype it was not supported.

## Recommendation

Next step is to scale the duration profile table to the full STRATZ/Parquet
pipeline before touching the public frontend.

Build a new internal artifact such as `team_dynamics_duration_profiles` with:

- Hero-duration profiles by rank band and duration bucket.
- Optional pair-duration profiles, only when support clears a stricter
  threshold.
- Hero-position lane pressure profiles from STRATZ lane outcomes.
- A compact lineup-label function that emits only player-facing labels plus
  one short sentence.

Frontend target:

```text
Team Dynamics

Tempo
Fast

Best window
Early

Game plan
Push pace

Risk
Falls off late
```

Do not deploy this until the scaled table reproduces a held-out short/standard
signal on a substantially larger sample.
