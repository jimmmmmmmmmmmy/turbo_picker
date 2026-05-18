"""Pull all-hero public Turbo match rows from OpenDota Explorer.

The submission pipeline should land this raw output in S3 as the bronze source.
The script also supports a local CSV output so the app bundle can be rebuilt
without relying on credentials at serving time.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import boto3
import pandas as pd
import requests

BASE_URL = "https://api.opendota.com/api"
EXPLORER_URL = f"{BASE_URL}/explorer"


def parse_utc_datetime(value: str) -> datetime:
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    if "T" not in raw and " " not in raw:
        raw = f"{raw}T00:00:00+00:00"
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def run_explorer_query(sql: str, *, max_retries: int = 4) -> list[dict[str, Any]]:
    response = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.get(EXPLORER_URL, params={"sql": sql}, timeout=120)
        except requests.RequestException as exc:
            if attempt >= max_retries:
                raise
            sleep_seconds = 30 * (attempt + 1)
            print(f"OpenDota Explorer request failed: {exc}; sleeping {sleep_seconds}s before retry...")
            time.sleep(sleep_seconds)
            continue
        if response.status_code != 429:
            break
        if attempt >= max_retries:
            break
        retry_after = response.headers.get("Retry-After")
        sleep_seconds = int(retry_after) if retry_after and retry_after.isdigit() else 30 * (attempt + 1)
        print(f"OpenDota rate-limited the Explorer request; sleeping {sleep_seconds}s before retry...")
        time.sleep(sleep_seconds)
    assert response is not None
    response.raise_for_status()
    payload = response.json()
    if payload.get("err"):
        raise RuntimeError(payload["err"])
    return list(payload.get("rows", []))


def build_match_query(
    *,
    start_time_lower_bound: int,
    start_time_upper_bound: int,
    source_min_rank_tier: int,
    source_max_rank_tier: int,
    limit: int,
    offset: int,
) -> str:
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
      AND pm.start_time >= {start_time_lower_bound}
      AND pm.start_time < {start_time_upper_bound}
      AND pm.avg_rank_tier BETWEEN {source_min_rank_tier} AND {source_max_rank_tier}
      AND array_length(pm.radiant_team, 1) = 5
      AND array_length(pm.dire_team, 1) = 5
    ORDER BY pm.start_time DESC
    LIMIT {limit}
    OFFSET {offset}
    """


def fetch_public_match_rows(
    *,
    start_time_cutoff: int,
    now_timestamp: int,
    source_min_rank_tier: int,
    source_max_rank_tier: int,
    max_rows: int,
    max_rows_per_window: int | None,
    window_days: int,
    page_size: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_match_ids: set[int] = set()
    window_seconds = max(1, window_days) * 24 * 60 * 60
    window_end = now_timestamp

    while len(rows) < max_rows and window_end > start_time_cutoff:
        window_start = max(start_time_cutoff, window_end - window_seconds)
        offset = 0
        print(
            "Query window "
            f"{datetime.fromtimestamp(window_start, tz=timezone.utc).isoformat()} -> "
            f"{datetime.fromtimestamp(window_end, tz=timezone.utc).isoformat()}"
        )

        window_rows = 0
        while len(rows) < max_rows:
            remaining_window_rows = (
                max_rows_per_window - window_rows if max_rows_per_window is not None else max_rows - len(rows)
            )
            if remaining_window_rows <= 0:
                break
            limit = min(page_size, max_rows - len(rows), remaining_window_rows)
            query = build_match_query(
                start_time_lower_bound=window_start,
                start_time_upper_bound=window_end,
                source_min_rank_tier=source_min_rank_tier,
                source_max_rank_tier=source_max_rank_tier,
                limit=limit,
                offset=offset,
            )
            page_rows = run_explorer_query(query)
            if not page_rows:
                break

            new_rows = 0
            for row in page_rows:
                match_id = int(row["match_id"])
                if match_id in seen_match_ids:
                    continue
                seen_match_ids.add(match_id)
                row["ingest_ts_utc"] = datetime.now(timezone.utc).isoformat()
                row["source_window_start_utc"] = datetime.fromtimestamp(window_start, timezone.utc).isoformat()
                row["source_window_end_utc"] = datetime.fromtimestamp(window_end, timezone.utc).isoformat()
                rows.append(row)
                window_rows += 1
                new_rows += 1
                if len(rows) >= max_rows:
                    break

            print(f"Fetched {len(rows)} public Turbo matches so far...")
            if len(page_rows) < limit or new_rows == 0:
                break
            offset += limit

        window_end = window_start

    return rows[:max_rows]


def upload_to_s3(local_path: Path, s3_uri: str) -> None:
    if not s3_uri.startswith("s3://"):
        raise ValueError("s3_uri must start with s3://")
    bucket_and_key = s3_uri.removeprefix("s3://")
    bucket, key = bucket_and_key.split("/", 1)
    boto3.client("s3").upload_file(str(local_path), bucket, key)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull all-hero OpenDota public Turbo match rows.")
    parser.add_argument("--base-days", type=int, default=30)
    parser.add_argument("--source-min-rank-tier", type=int, default=10)
    parser.add_argument("--source-max-rank-tier", type=int, default=99)
    parser.add_argument("--max-rows", type=int, default=50000)
    parser.add_argument(
        "--max-rows-per-window",
        type=int,
        default=None,
        help="Optional cap per query window so a multi-day pull covers older windows instead of filling only from the latest day.",
    )
    parser.add_argument("--window-days", type=int, default=2)
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--start-utc", default=None, help="Inclusive UTC start, e.g. 2026-05-06 or 2026-05-06T00:00:00Z.")
    parser.add_argument("--end-utc", default=None, help="Exclusive UTC end. Defaults to current UTC time.")
    parser.add_argument("--output", type=Path, default=Path("project2/sample_data/opendota_public_turbo_matches.csv"))
    parser.add_argument("--s3-uri", default=None, help="Optional s3://bucket/key destination for bronze evidence.")
    args = parser.parse_args()

    now_utc = datetime.now(timezone.utc)
    end_utc = parse_utc_datetime(args.end_utc) if args.end_utc else now_utc
    start_utc = parse_utc_datetime(args.start_utc) if args.start_utc else now_utc - timedelta(days=args.base_days)
    if end_utc > now_utc:
        print(
            "Requested end_utc is in the future; clipping to current UTC "
            f"{now_utc.isoformat()}."
        )
        end_utc = now_utc
    if start_utc >= end_utc:
        raise SystemExit(f"start_utc must be before end_utc: {start_utc.isoformat()} >= {end_utc.isoformat()}")
    rows = fetch_public_match_rows(
        start_time_cutoff=int(start_utc.timestamp()),
        now_timestamp=int(end_utc.timestamp()),
        source_min_rank_tier=args.source_min_rank_tier,
        source_max_rank_tier=args.source_max_rank_tier,
        max_rows=args.max_rows,
        max_rows_per_window=args.max_rows_per_window,
        window_days=args.window_days,
        page_size=args.page_size,
    )
    if not rows:
        raise SystemExit("No rows returned from OpenDota Explorer.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False)

    summary = {
        "rows": len(rows),
        "output": str(args.output),
        "s3_uri": args.s3_uri,
        "pulled_at_utc": now_utc.isoformat(),
        "base_days": args.base_days,
        "requested_start_utc": start_utc.isoformat(),
        "requested_end_utc": end_utc.isoformat(),
        "max_rows_per_window": args.max_rows_per_window,
        "source_min_rank_tier": args.source_min_rank_tier,
        "source_max_rank_tier": args.source_max_rank_tier,
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.s3_uri:
        upload_to_s3(args.output, args.s3_uri)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
