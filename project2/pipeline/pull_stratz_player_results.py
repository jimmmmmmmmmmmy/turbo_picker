"""Pull lean STRATZ player-result rows for the Statistics 2 project.

This script intentionally does not store full match JSON or replay/playback
payloads. It uses OpenDota public Turbo match ids as a seed, asks STRATZ only
for final match/player result fields, and writes one row per player-match to
partitioned Parquet. The output is for coursework EDA/regression, not the
Turbo Meta Picker serving contract.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import random
import signal
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import cloudscraper
import polars as pl
import requests
from dotenv import load_dotenv

from project2.pipeline.backfill_stratz_ytd_turbo import (
    RETRYABLE_STATUS_CODES,
    STOP_EVENT,
    WindowRateLimiter,
    disk_snapshot,
    parse_int,
    retry_sleep_seconds,
    s3_join,
    upload_file_to_s3,
    upload_path_to_s3,
    utc_now_iso,
)
from project2.pipeline.build_turbo_meta_tables import stratz_bracket_rank_band


load_dotenv()

STRATZ_URL = "https://api.stratz.com/graphql"
DEFAULT_SEED_CSV = Path("project2/sample_data/stratz_ytd_backfill/opendota_turbo_ytd_matches.csv")
DEFAULT_WORK_DIR = Path("project2/sample_data/statistics2")
DEFAULT_OUTPUT_DIR = DEFAULT_WORK_DIR / "player_match_rows_parquet"
DEFAULT_BUCKET = "dota-analytics-project2-993445502942-us-east-1"
DEFAULT_S3_PREFIX = f"s3://{DEFAULT_BUCKET}/project2/statistics2/player_match_rows/"
THREAD_LOCAL = threading.local()

RESULTS_FRAGMENT = """
{
  id
  didRadiantWin
  durationSeconds
  startDateTime
  gameMode
  players {
    heroId
    isRadiant
    isVictory
    kills
    deaths
    assists
    level
    goldPerMinute
    experiencePerMinute
    numLastHits
    numDenies
    heroDamage
    towerDamage
    heroHealing
    playerSlot
  }
}
"""

PLAYER_RESULT_SCHEMA = {
    "match_id": pl.Int64,
    "start_time": pl.Int64,
    "start_time_utc": pl.String,
    "dt": pl.String,
    "match_duration": pl.Int64,
    "match_minutes": pl.Float64,
    "game_mode": pl.String,
    "bracket": pl.Int64,
    "rank_band": pl.String,
    "average_rank": pl.Int64,
    "game_version_id": pl.Int64,
    "did_radiant_win": pl.Boolean,
    "steam_account_id": pl.Int64,
    "player_slot": pl.Int64,
    "hero_id": pl.Int64,
    "is_radiant": pl.Boolean,
    "side": pl.String,
    "win": pl.Int64,
    "kills": pl.Int64,
    "deaths": pl.Int64,
    "assists": pl.Int64,
    "level": pl.Int64,
    "net_worth": pl.Int64,
    "gold": pl.Int64,
    "gpm": pl.Int64,
    "xp_per_minute": pl.Int64,
    "last_hits": pl.Int64,
    "denies": pl.Int64,
    "hero_damage": pl.Int64,
    "tower_damage": pl.Int64,
    "hero_healing": pl.Int64,
    "gold_spent": pl.Int64,
    "imp": pl.Int64,
    "award": pl.String,
    "lane_raw": pl.String,
    "lane": pl.String,
    "stratz_role": pl.String,
    "stratz_role_basic": pl.String,
    "stratz_position": pl.String,
    "party_id": pl.Int64,
    "leaver_status": pl.String,
    "farm_position": pl.Int64,
    "role": pl.String,
    "source": pl.String,
}

LANE_NORMALIZATION = {
    "MID_LANE": "mid",
    "SAFE_LANE": "safelane",
    "OFF_LANE": "offlane",
    "ROAMING": "roaming",
    "JUNGLE": "jungle",
}


@dataclass(frozen=True)
class ResultBatch:
    match_ids: list[int]
    matches: list[dict[str, Any]]
    failed_match_ids: list[int]
    attempts: int
    status_code: int | None
    error: str | None


def install_signal_handlers() -> None:
    def handle_signal(signum: int, _frame: Any) -> None:
        print(f"\nReceived signal {signum}; stopping after in-flight batches finish.", flush=True)
        STOP_EVENT.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)


def get_thread_scraper() -> Any:
    scraper = getattr(THREAD_LOCAL, "scraper", None)
    if scraper is None:
        scraper = cloudscraper.create_scraper()
        THREAD_LOCAL.scraper = scraper
    return scraper


def make_batched_query(match_ids: list[int]) -> str:
    aliases = "\n".join(
        f"m{index}: match(id: {int(match_id)}) {RESULTS_FRAGMENT}" for index, match_id in enumerate(match_ids)
    )
    return f"query BatchPlayerResults {{\n{aliases}\n}}"


def fetch_results_batch(
    match_ids: list[int],
    *,
    token: str,
    limiter: WindowRateLimiter,
    timeout_seconds: int,
    retry_attempts: int,
    base_backoff: float,
) -> ResultBatch:
    query = make_batched_query(match_ids)
    status_code: int | None = None
    last_error: str | None = None

    for attempt in range(1, retry_attempts + 1):
        if STOP_EVENT.is_set() and attempt > 1:
            break

        response: requests.Response | None = None
        try:
            limiter.acquire()
            response = get_thread_scraper().post(
                STRATZ_URL,
                json={"query": query},
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
                timeout=timeout_seconds,
            )
            status_code = response.status_code
            limiter.note_response_headers(response.headers)

            if response.status_code == 200:
                payload = response.json()
                data = payload.get("data") or {}
                errors = payload.get("errors") or []
                if errors and not data:
                    last_error = "; ".join(str(error.get("message", error)) for error in errors[:3])
                    if attempt < retry_attempts:
                        time.sleep(retry_sleep_seconds(response, attempt, base_backoff))
                        continue
                    return ResultBatch(match_ids, [], list(match_ids), attempt, status_code, last_error)

                matches: list[dict[str, Any]] = []
                failed: list[int] = []
                for index, match_id in enumerate(match_ids):
                    match = data.get(f"m{index}")
                    if not match or not match.get("players"):
                        failed.append(int(match_id))
                    else:
                        matches.append(match)
                return ResultBatch(match_ids, matches, failed, attempt, status_code, None)

            body = response.text[:500]
            last_error = f"HTTP {response.status_code}: {body}"
            if response.status_code not in RETRYABLE_STATUS_CODES:
                return ResultBatch(match_ids, [], list(match_ids), attempt, status_code, last_error)
        except Exception as exc:
            last_error = str(exc)

        if attempt < retry_attempts:
            time.sleep(retry_sleep_seconds(response, attempt, base_backoff))

    return ResultBatch(match_ids, [], list(match_ids), retry_attempts, status_code, last_error)


def partition_date_from_start_time(start_time: Any) -> str:
    parsed = parse_int(start_time)
    if parsed is None:
        return "unknown"
    return datetime.fromtimestamp(parsed, timezone.utc).strftime("%Y-%m-%d")


def iso_from_start_time(start_time: Any) -> str | None:
    parsed = parse_int(start_time)
    if parsed is None:
        return None
    return datetime.fromtimestamp(parsed, timezone.utc).isoformat()


def normalize_lane(lane_raw: Any) -> str:
    if lane_raw is None:
        return "unknown"
    raw = str(lane_raw)
    return LANE_NORMALIZATION.get(raw, raw.lower())


def int_or_none(value: Any) -> int | None:
    parsed = parse_int(value)
    return int(parsed) if parsed is not None else None


def bool_or_none(value: Any) -> bool | None:
    if value is None:
        return None
    return bool(value)


def player_rows_from_match(match: dict[str, Any]) -> list[dict[str, Any]]:
    if match.get("gameMode") not in {None, "TURBO"}:
        return []

    match_id = int(match["id"])
    start_time = int_or_none(match.get("startDateTime"))
    duration = int_or_none(match.get("durationSeconds"))
    dt = partition_date_from_start_time(start_time)
    base = {
        "match_id": match_id,
        "start_time": start_time,
        "start_time_utc": iso_from_start_time(start_time),
        "dt": dt,
        "match_duration": duration,
        "match_minutes": (float(duration) / 60.0) if duration is not None else None,
        "game_mode": match.get("gameMode"),
        "bracket": int_or_none(match.get("bracket")),
        "rank_band": stratz_bracket_rank_band(match.get("bracket")),
        "average_rank": int_or_none(match.get("averageRank")),
        "game_version_id": int_or_none(match.get("gameVersionId")),
        "did_radiant_win": bool_or_none(match.get("didRadiantWin")),
        "source": "stratz_player_results",
    }

    players = list(match.get("players", []) or [])
    rank_by_slot: dict[int, int] = {}
    for is_radiant in (True, False):
        side_players = [player for player in players if bool_or_none(player.get("isRadiant")) is is_radiant]
        side_players = sorted(
            side_players,
            key=lambda player: (
                -(int_or_none(player.get("numLastHits")) or 0),
                int_or_none(player.get("heroId")) or 0,
                int_or_none(player.get("playerSlot")) or 999,
            ),
        )
        for index, player in enumerate(side_players, start=1):
            slot = int_or_none(player.get("playerSlot"))
            if slot is not None:
                rank_by_slot[slot] = index

    rows: list[dict[str, Any]] = []
    for player in players:
        player_slot = int_or_none(player.get("playerSlot"))
        farm_position = rank_by_slot.get(player_slot)
        is_radiant = bool_or_none(player.get("isRadiant"))
        lane_raw = player.get("lane")
        rows.append(
            {
                **base,
                "steam_account_id": int_or_none(player.get("steamAccountId")),
                "player_slot": player_slot,
                "hero_id": int_or_none(player.get("heroId")),
                "is_radiant": is_radiant,
                "side": "radiant" if is_radiant else "dire" if is_radiant is False else None,
                "win": 1 if bool_or_none(player.get("isVictory")) else 0 if player.get("isVictory") is not None else None,
                "kills": int_or_none(player.get("kills")),
                "deaths": int_or_none(player.get("deaths")),
                "assists": int_or_none(player.get("assists")),
                "level": int_or_none(player.get("level")),
                "net_worth": int_or_none(player.get("networth")),
                "gold": int_or_none(player.get("gold")),
                "gpm": int_or_none(player.get("goldPerMinute")),
                "xp_per_minute": int_or_none(player.get("experiencePerMinute")),
                "last_hits": int_or_none(player.get("numLastHits")),
                "denies": int_or_none(player.get("numDenies")),
                "hero_damage": int_or_none(player.get("heroDamage")),
                "tower_damage": int_or_none(player.get("towerDamage")),
                "hero_healing": int_or_none(player.get("heroHealing")),
                "gold_spent": int_or_none(player.get("goldSpent")),
                "imp": int_or_none(player.get("imp")),
                "award": player.get("award"),
                "lane_raw": str(lane_raw) if lane_raw is not None else None,
                "lane": normalize_lane(lane_raw),
                "stratz_role": player.get("role"),
                "stratz_role_basic": player.get("roleBasic"),
                "stratz_position": player.get("position"),
                "party_id": int_or_none(player.get("partyId")),
                "leaver_status": player.get("leaverStatus"),
                "farm_position": farm_position,
                "role": "core" if farm_position in {1, 2, 3} else "support" if farm_position in {4, 5} else None,
            }
        )
    return rows


def load_fetched_ids(path: Path, output_dir: Path) -> set[int]:
    if path.exists():
        return {int(line.strip()) for line in path.read_text(encoding="utf-8").splitlines() if line.strip().isdigit()}
    if not output_dir.exists():
        return set()
    try:
        frame = pl.scan_parquet(str(output_dir / "**/*.parquet")).select("match_id").unique().collect()
    except Exception:
        return set()
    return {int(value) for value in frame["match_id"].to_list()}


def append_fetched_ids(path: Path, match_ids: set[int]) -> None:
    if not match_ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for match_id in sorted(match_ids):
            handle.write(f"{int(match_id)}\n")


def append_failed_batch(path: Path, result: ResultBatch) -> None:
    if not result.failed_match_ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "ts_utc": utc_now_iso(),
                    "match_ids": result.match_ids,
                    "failed_match_ids": result.failed_match_ids,
                    "attempts": result.attempts,
                    "status_code": result.status_code,
                    "error": result.error,
                }
            )
            + "\n"
        )


def write_parquet_partition(rows: list[dict[str, Any]], output_dir: Path, dt: str) -> int:
    partition_dir = output_dir / f"dt={dt}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    part_index = len(list(partition_dir.glob("part-*.parquet")))
    output_path = partition_dir / f"part-{part_index:05d}.parquet"
    file_columns = [column for column in PLAYER_RESULT_SCHEMA if column != "dt"]
    frame = pl.DataFrame(rows, schema=PLAYER_RESULT_SCHEMA, strict=False)
    frame.select(file_columns).write_parquet(output_path)
    return frame.height


def flush_rows(
    rows_by_dt: dict[str, list[dict[str, Any]]],
    output_dir: Path,
    fetched_ids_path: Path,
) -> tuple[int, int]:
    files = 0
    rows = 0
    flushed_match_ids: set[int] = set()
    for dt, partition_rows in sorted(rows_by_dt.items()):
        if not partition_rows:
            continue
        rows += write_parquet_partition(partition_rows, output_dir, dt)
        files += 1
        flushed_match_ids.update(int(row["match_id"]) for row in partition_rows if row.get("match_id") is not None)
    rows_by_dt.clear()
    append_fetched_ids(fetched_ids_path, flushed_match_ids)
    return files, rows


def chunked(values: list[int], size: int) -> list[list[int]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def parse_match_ids(value: str | None) -> list[int] | None:
    if not value:
        return None
    ids = [int(part.strip()) for part in value.split(",") if part.strip()]
    return ids


def count_seed_rows(seed_csv: Path) -> int:
    if not seed_csv.exists():
        return 0
    with seed_csv.open("rb") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def iter_seed_match_ids(seed_csv: Path):
    with seed_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            value = row.get("match_id")
            if not value:
                continue
            try:
                yield int(value)
            except ValueError:
                continue


def iter_remaining_batches(
    match_ids,
    *,
    fetched_ids: set[int],
    batch_size: int,
    max_matches: int,
):
    batch: list[int] = []
    yielded = 0
    for match_id in match_ids:
        if match_id in fetched_ids:
            continue
        batch.append(int(match_id))
        yielded += 1
        if len(batch) >= batch_size:
            yield batch
            batch = []
        if max_matches and yielded >= max_matches:
            break
    if batch:
        yield batch


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def upload_outputs(args: argparse.Namespace, summary_path: Path) -> dict[str, Any]:
    uploads: dict[str, Any] = {}
    if args.output_dir.exists():
        uri = s3_join(args.s3_prefix, args.output_dir.name)
        uploads["player_match_rows_parquet"] = uri
        uploads["player_match_rows_parquet_uploaded_files"] = upload_path_to_s3(args.output_dir, uri)
    for label, path in {
        "summary": summary_path,
        "checkpoint": args.checkpoint_path,
        "fetched_match_ids": args.fetched_ids_path,
        "failed_batches": args.failed_batches_path,
    }.items():
        if path.exists():
            uri = s3_join(args.s3_prefix, path.name)
            upload_file_to_s3(path, uri)
            uploads[label] = uri
    return uploads


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pull lean STRATZ player-result rows.")
    parser.add_argument("--seed-csv", type=Path, default=DEFAULT_SEED_CSV)
    parser.add_argument("--match-ids", default=None, help="Comma-separated match ids for a small probe run.")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-matches", type=int, default=0, help="0 means no cap.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=950,
        help="STRATZ GraphQL alias batch size. Primary Rmd fields fit below the complexity cap at about 975.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retry-attempts", type=int, default=6)
    parser.add_argument("--base-backoff-seconds", type=float, default=3.0)
    parser.add_argument("--timeout-seconds", type=int, default=90)
    parser.add_argument("--max-requests-per-second", type=int, default=7)
    parser.add_argument("--max-requests-per-minute", type=int, default=140)
    parser.add_argument("--max-requests-per-hour", type=int, default=1400)
    parser.add_argument("--max-requests-per-day", type=int, default=14000)
    parser.add_argument("--flush-rows", type=int, default=50_000)
    parser.add_argument("--checkpoint-every-batches", type=int, default=25)
    parser.add_argument("--progress-every-batches", type=int, default=25)
    parser.add_argument("--upload-s3", action="store_true")
    parser.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    return parser


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = args.output_dir or args.work_dir / "player_match_rows_parquet"
    args.fetched_ids_path = args.work_dir / "player_results_fetched_match_ids.txt"
    args.failed_batches_path = args.work_dir / "player_results_failed_batches.jsonl"
    args.checkpoint_path = args.work_dir / "player_results_checkpoint.json"
    args.summary_path = args.work_dir / "player_results_summary.json"
    return args


def main() -> None:
    install_signal_handlers()
    args = resolve_paths(build_arg_parser().parse_args())
    token = os.getenv("STRATZ_API_TOKEN")
    if not token:
        raise RuntimeError("STRATZ_API_TOKEN not found in environment/.env")

    explicit_match_ids = parse_match_ids(args.match_ids)
    seed_match_count = len(explicit_match_ids) if explicit_match_ids is not None else count_seed_rows(args.seed_csv)
    fetched_ids = load_fetched_ids(args.fetched_ids_path, args.output_dir)
    seed_match_iter = iter(explicit_match_ids) if explicit_match_ids is not None else iter_seed_match_ids(args.seed_csv)
    batch_iter = iter_remaining_batches(
        seed_match_iter,
        fetched_ids=fetched_ids,
        batch_size=max(1, int(args.batch_size)),
        max_matches=max(0, int(args.max_matches)),
    )
    limiter = WindowRateLimiter(
        per_second=args.max_requests_per_second,
        per_minute=args.max_requests_per_minute,
        per_hour=args.max_requests_per_hour,
        per_day=args.max_requests_per_day,
    )
    started_at_utc = utc_now_iso()
    rows_by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    buffered_rows = 0
    fetched_matches = 0
    failed_matches = 0
    player_rows = 0
    completed_batches = 0
    scheduled_batches = 0
    requested_match_ids = 0
    seed_exhausted = False
    parquet_files = 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {
                "phase": "stratz_player_results",
                "seed_match_ids": seed_match_count,
                "existing_fetched_match_ids": len(fetched_ids),
                "remaining_match_ids": None,
                "batches": None,
                "batch_size": args.batch_size,
                "workers": args.workers,
                "stores_full_match_json": False,
            },
            indent=2,
        ),
        flush=True,
    )

    def checkpoint() -> None:
        write_json(
            args.checkpoint_path,
            {
                "phase": "stratz_player_results",
                "started_at_utc": started_at_utc,
                "updated_at_utc": utc_now_iso(),
                "seed_csv": str(args.seed_csv),
                "output_dir": str(args.output_dir),
                "seed_match_ids": seed_match_count,
                "existing_fetched_match_ids_at_start": len(fetched_ids),
                "requested_match_ids_this_run": requested_match_ids,
                "fetched_matches_this_run": fetched_matches,
                "failed_matches_this_run": failed_matches,
                "player_rows_this_run": player_rows,
                "completed_batches": completed_batches,
                "scheduled_batches": scheduled_batches,
                "total_batches": scheduled_batches if seed_exhausted else None,
                "parquet_files_written": parquet_files,
                "rate_limiter": limiter.snapshot(),
                "disk": disk_snapshot(args.work_dir),
                "stopped": STOP_EVENT.is_set(),
            },
        )

    def handle_result(result: ResultBatch) -> None:
        nonlocal buffered_rows, completed_batches, failed_matches, fetched_matches, player_rows, parquet_files
        for match in result.matches:
            rows = player_rows_from_match(match)
            if not rows:
                failed_matches += 1
                continue
            fetched_matches += 1
            player_rows += len(rows)
            buffered_rows += len(rows)
            for row in rows:
                rows_by_dt[str(row["dt"])].append(row)
        if result.failed_match_ids:
            failed_matches += len(result.failed_match_ids)
            append_failed_batch(args.failed_batches_path, result)
        completed_batches += 1
        if buffered_rows >= args.flush_rows:
            files, rows_written = flush_rows(rows_by_dt, args.output_dir, args.fetched_ids_path)
            parquet_files += files
            buffered_rows = max(0, buffered_rows - rows_written)
        if completed_batches % max(1, args.checkpoint_every_batches) == 0:
            checkpoint()
        if completed_batches % max(1, args.progress_every_batches) == 0:
            print(
                f"player-result batches completed={completed_batches}; scheduled={scheduled_batches}; "
                f"requested={requested_match_ids}; "
                f"matches={fetched_matches}; failed={failed_matches}; rows={player_rows}",
                flush=True,
            )

    pending: set[concurrent.futures.Future[ResultBatch]] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        while not STOP_EVENT.is_set():
            while len(pending) < max(1, args.workers) and not STOP_EVENT.is_set():
                try:
                    batch = next(batch_iter)
                except StopIteration:
                    seed_exhausted = True
                    break
                scheduled_batches += 1
                requested_match_ids += len(batch)
                pending.add(
                    executor.submit(
                        fetch_results_batch,
                        batch,
                        token=token,
                        limiter=limiter,
                        timeout_seconds=args.timeout_seconds,
                        retry_attempts=args.retry_attempts,
                        base_backoff=args.base_backoff_seconds,
                    )
                )
            if not pending:
                break
            done, pending = concurrent.futures.wait(
                pending,
                timeout=1.0,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in done:
                handle_result(future.result())

        for future in concurrent.futures.as_completed(pending):
            handle_result(future.result())

    if rows_by_dt:
        files, rows_written = flush_rows(rows_by_dt, args.output_dir, args.fetched_ids_path)
        parquet_files += files
        buffered_rows = max(0, buffered_rows - rows_written)
    checkpoint()

    summary = {
        "script": "project2.pipeline.pull_stratz_player_results",
        "started_at_utc": started_at_utc,
        "finished_at_utc": utc_now_iso(),
        "seed_csv": str(args.seed_csv),
        "output_dir": str(args.output_dir),
        "stores_full_match_json": False,
        "seed_match_ids": seed_match_count,
        "existing_fetched_match_ids_at_start": len(fetched_ids),
        "requested_match_ids_this_run": requested_match_ids,
        "completed_batches": completed_batches,
        "scheduled_batches": scheduled_batches,
        "total_batches": scheduled_batches if seed_exhausted else None,
        "fetched_matches_this_run": fetched_matches,
        "failed_matches_this_run": failed_matches,
        "player_rows_this_run": player_rows,
        "parquet_files_written_this_run": parquet_files,
        "rate_limiter": limiter.snapshot(),
        "disk": disk_snapshot(args.work_dir),
        "s3_uploads": None,
        "stopped": STOP_EVENT.is_set(),
    }
    write_json(args.summary_path, summary)
    if args.upload_s3:
        summary["s3_uploads"] = upload_outputs(args, args.summary_path)
        write_json(args.summary_path, summary)

    print(json.dumps(summary, indent=2), flush=True)
    if STOP_EVENT.is_set():
        sys.exit(130)


if __name__ == "__main__":
    main()
