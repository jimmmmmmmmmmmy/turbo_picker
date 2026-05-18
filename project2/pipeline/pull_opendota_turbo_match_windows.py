"""Pull OpenDota public Turbo match ids in resumable time windows.

STRATZ's free GraphQL schema can enrich match ids but does not expose a global
public match search by date/game mode. This script seeds that enrichment step by
windowing OpenDota Explorer queries and writing rows incrementally so long YTD
pulls can resume after rate limits or interruptions.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from project2.pipeline.pull_opendota_turbo_public_matches import parse_utc_datetime, run_explorer_query


OUTPUT_COLUMNS = [
    "match_id",
    "start_time",
    "avg_rank_tier",
    "radiant_win",
    "radiant_team",
    "dire_team",
    "ingest_ts_utc",
    "source_window_start_utc",
    "source_window_end_utc",
]


def existing_match_ids(output_path: Path) -> set[int]:
    if not output_path.exists():
        return set()
    ids: set[int] = set()
    for chunk in pd.read_csv(output_path, usecols=["match_id"], chunksize=500_000):
        ids.update(pd.to_numeric(chunk["match_id"], errors="coerce").dropna().astype(int))
    return ids


def append_rows(output_path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    for column in OUTPUT_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    frame[OUTPUT_COLUMNS].to_csv(output_path, mode="a", header=not output_path.exists(), index=False)


def build_query(
    *,
    window_start: int,
    window_end: int,
    limit: int,
    offset: int,
    source_min_rank_tier: int | None,
    source_max_rank_tier: int | None,
) -> str:
    rank_filter = ""
    if source_min_rank_tier is not None and source_max_rank_tier is not None:
        rank_filter = f"AND pm.avg_rank_tier BETWEEN {source_min_rank_tier} AND {source_max_rank_tier}"
    return f"""
    SELECT
      pm.match_id,
      pm.start_time,
      pm.avg_rank_tier,
      pm.radiant_win,
      pm.radiant_team,
      pm.dire_team
    FROM public_matches pm
    WHERE pm.game_mode = 23
      AND pm.start_time >= {window_start}
      AND pm.start_time < {window_end}
      {rank_filter}
      AND array_length(pm.radiant_team, 1) = 5
      AND array_length(pm.dire_team, 1) = 5
    ORDER BY pm.start_time DESC, pm.match_id DESC
    LIMIT {limit}
    OFFSET {offset}
    """


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull OpenDota public Turbo match rows in resumable windows.")
    parser.add_argument("--start-utc", required=True, help="Inclusive UTC start, e.g. 2026-01-01.")
    parser.add_argument("--end-utc", required=True, help="Exclusive UTC end, e.g. 2026-05-14.")
    parser.add_argument("--output", type=Path, default=Path("project2/sample_data/opendota_turbo_ytd_matches.csv"))
    parser.add_argument("--window-days", type=int, default=1)
    parser.add_argument(
        "--window-hours",
        type=int,
        default=0,
        help="Optional smaller query window. When set, overrides --window-days.",
    )
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--max-rows", type=int, default=0, help="Optional total new rows cap. 0 means no cap.")
    parser.add_argument("--source-min-rank-tier", type=int, default=None)
    parser.add_argument("--source-max-rank-tier", type=int, default=None)
    parser.add_argument("--sleep-seconds", type=float, default=0.25)
    args = parser.parse_args()

    start_utc = parse_utc_datetime(args.start_utc)
    end_utc = parse_utc_datetime(args.end_utc)
    if start_utc >= end_utc:
        raise SystemExit(f"start-utc must be before end-utc: {start_utc.isoformat()} >= {end_utc.isoformat()}")

    seen = existing_match_ids(args.output)
    pulled = 0
    windows_completed = 0
    if args.window_hours:
        window_seconds = max(1, int(args.window_hours)) * 60 * 60
    else:
        window_seconds = max(1, int(args.window_days)) * 24 * 60 * 60
    window_end = end_utc

    while window_end > start_utc:
        window_start = max(start_utc, window_end - timedelta(seconds=window_seconds))
        window_start_ts = int(window_start.timestamp())
        window_end_ts = int(window_end.timestamp())
        offset = 0
        window_rows = 0
        print(f"Window {window_start.isoformat()} -> {window_end.isoformat()}", flush=True)

        while True:
            if args.max_rows and pulled >= args.max_rows:
                break
            limit = args.page_size if not args.max_rows else min(args.page_size, args.max_rows - pulled)
            query = build_query(
                window_start=window_start_ts,
                window_end=window_end_ts,
                limit=limit,
                offset=offset,
                source_min_rank_tier=args.source_min_rank_tier,
                source_max_rank_tier=args.source_max_rank_tier,
            )
            rows = run_explorer_query(query)
            if not rows:
                break

            new_rows: list[dict[str, Any]] = []
            for row in rows:
                match_id = int(row["match_id"])
                if match_id in seen:
                    continue
                seen.add(match_id)
                row["ingest_ts_utc"] = datetime.now(timezone.utc).isoformat()
                row["source_window_start_utc"] = window_start.isoformat()
                row["source_window_end_utc"] = window_end.isoformat()
                new_rows.append(row)

            append_rows(args.output, new_rows)
            pulled += len(new_rows)
            window_rows += len(new_rows)
            print(f"  offset={offset} page={len(rows)} new={len(new_rows)} total_new={pulled}", flush=True)
            if len(rows) < limit:
                break
            offset += limit
            time.sleep(max(0.0, args.sleep_seconds))

        windows_completed += 1
        if args.max_rows and pulled >= args.max_rows:
            break
        window_end = window_start

    summary = {
        "output": str(args.output),
        "new_rows": int(pulled),
        "known_match_ids": int(len(seen)),
        "windows_completed": int(windows_completed),
        "start_utc": start_utc.isoformat(),
        "end_utc": end_utc.isoformat(),
        "window_days": int(args.window_days),
        "window_hours": int(args.window_hours),
        "page_size": int(args.page_size),
        "max_rows": int(args.max_rows),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
