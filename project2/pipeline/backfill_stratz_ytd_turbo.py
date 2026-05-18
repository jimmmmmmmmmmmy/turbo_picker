"""One-time YTD Turbo STRATZ backfill for observed position evidence.

STRATZ's free GraphQL schema can enrich match ids, but it does not expose the
same broad public Turbo date search that Project 2 needs for a YTD crawl. This
script therefore uses OpenDota public matches only as the match-id seed, then
fetches the observed player-position payloads from STRATZ in throttled GraphQL
alias batches.

The script is intentionally resumable and EC2-friendly: output is partitioned by
match date, existing JSON payloads are skipped on restart, SIGTERM/SIGINT stops
new work cleanly, and checkpoint/summary files are written throughout the run.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import shutil
import signal
import socket
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import boto3
import cloudscraper
import pandas as pd
import requests
from dotenv import load_dotenv

from project2.pipeline.build_turbo_meta_tables import (
    normalize_observed_lane_style,
    stratz_bracket_rank_band,
)
from project2.pipeline.pull_opendota_turbo_match_windows import (
    append_rows as append_seed_rows,
    build_query as build_opendota_seed_query,
    existing_match_ids as existing_seed_ids,
)
from project2.pipeline.pull_opendota_turbo_public_matches import parse_utc_datetime, run_explorer_query
from project2.pipeline.pull_stratz_public_states import MATCH_FRAGMENT, slim_match_payload


load_dotenv()

STRATZ_URL = "https://api.stratz.com/graphql"
DEFAULT_BUCKET = "dota-analytics-project2-993445502942-us-east-1"
DEFAULT_S3_PREFIX = f"s3://{DEFAULT_BUCKET}/project2/bronze/stratz_ytd_backfill/"
DEFAULT_WORK_DIR = Path("project2/sample_data/stratz_ytd_backfill")
DEFAULT_DATABRICKS_RUN_NOTE = Path("project2/infra_notes/databricks_medallion_run.json")
RETRYABLE_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
OBSERVED_POSITION_COLUMNS = [
    "match_id",
    "start_time",
    "rank_band",
    "hero_id",
    "team_win",
    "lane",
    "role",
    "role_basic",
    "position",
    "lane_style",
    "source",
    "dt",
]

RAW_STATE_COLUMNS = [
    "match_id",
    "start_time",
    "duration",
    "didRadiantWin",
    "gameMode",
    "bracket",
    "averageRank",
    "gameVersionId",
    "payload_json",
    "dt",
]

STOP_EVENT = threading.Event()
THREAD_LOCAL = threading.local()


@dataclass(frozen=True)
class BatchResult:
    match_ids: list[int]
    payloads: list[dict[str, Any]]
    failed_match_ids: list[int]
    attempts: int
    status_code: int | None
    error: str | None


class WindowRateLimiter:
    """Shared sliding-window limiter for concurrent STRATZ requests."""

    def __init__(
        self,
        *,
        per_second: int,
        per_minute: int,
        per_hour: int,
        per_day: int,
    ) -> None:
        self.windows = {
            "second": (1.0, int(per_second)),
            "minute": (60.0, int(per_minute)),
            "hour": (3600.0, int(per_hour)),
            "day": (86400.0, int(per_day)),
        }
        self.history = {name: deque() for name in self.windows}
        self.header_limits: dict[str, int] = {}
        self.header_remaining: dict[str, int] = {}
        self.lock = threading.Lock()

    def acquire(self) -> None:
        while not STOP_EVENT.is_set():
            wait_seconds = 0.0
            with self.lock:
                now = time.monotonic()
                for name, (window_seconds, limit) in self.windows.items():
                    if limit <= 0:
                        continue
                    history = self.history[name]
                    while history and now - history[0] >= window_seconds:
                        history.popleft()
                    if len(history) >= limit:
                        wait_seconds = max(wait_seconds, window_seconds - (now - history[0]) + 0.05)

                if wait_seconds <= 0.0:
                    for name, (_, limit) in self.windows.items():
                        if limit > 0:
                            self.history[name].append(now)
                    return

            time.sleep(min(wait_seconds, 30.0))

    def note_response_headers(self, headers: requests.structures.CaseInsensitiveDict[str]) -> None:
        with self.lock:
            for name in ("second", "minute", "hour", "day"):
                limit = parse_int(headers.get(f"x-ratelimit-limit-{name}"))
                remaining = parse_int(headers.get(f"x-ratelimit-remaining-{name}"))
                if limit is not None:
                    self.header_limits[name] = limit
                if remaining is not None:
                    self.header_remaining[name] = remaining

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "configured_limits": {
                    name: limit for name, (_, limit) in self.windows.items()
                },
                "header_limits": dict(self.header_limits),
                "header_remaining": dict(self.header_remaining),
            }


def parse_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def install_signal_handlers() -> None:
    def handle_signal(signum: int, _frame: Any) -> None:
        print(f"\nReceived signal {signum}; stopping after in-flight batches finish.", flush=True)
        STOP_EVENT.set()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)


def detect_ec2_environment() -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "is_ec2": False,
        "instance_id": None,
        "availability_zone": None,
    }
    token = ""
    try:
        token_response = requests.put(
            "http://169.254.169.254/latest/api/token",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "21600"},
            timeout=0.2,
        )
        if token_response.status_code == 200:
            token = token_response.text
    except requests.RequestException:
        return metadata

    headers = {"X-aws-ec2-metadata-token": token} if token else {}
    for key, path in {
        "instance_id": "instance-id",
        "availability_zone": "placement/availability-zone",
    }.items():
        try:
            response = requests.get(
                f"http://169.254.169.254/latest/meta-data/{path}",
                headers=headers,
                timeout=0.2,
            )
            if response.status_code == 200:
                metadata[key] = response.text
        except requests.RequestException:
            pass
    metadata["is_ec2"] = bool(metadata["instance_id"])
    return metadata


def disk_snapshot(path: Path) -> dict[str, Any]:
    target = path if path.exists() else path.parent
    target.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target)
    return {
        "path": str(target),
        "total_gb": round(usage.total / (1024**3), 2),
        "used_gb": round(usage.used / (1024**3), 2),
        "free_gb": round(usage.free / (1024**3), 2),
    }


def s3_split(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"S3 URI must start with s3://: {uri}")
    bucket_and_key = uri.removeprefix("s3://")
    bucket, _, key = bucket_and_key.partition("/")
    if not bucket or not key:
        raise ValueError(f"S3 URI must include bucket and key: {uri}")
    return bucket, key


def s3_join(prefix: str, *parts: str) -> str:
    normalized = prefix.rstrip("/") + "/"
    suffix = "/".join(part.strip("/") for part in parts if part)
    return normalized + suffix


def upload_file_to_s3(local_path: Path, s3_uri: str) -> None:
    bucket, key = s3_split(s3_uri)
    boto3.client("s3").upload_file(str(local_path), bucket, key)


def upload_path_to_s3(local_path: Path, s3_uri: str) -> int:
    if local_path.is_file():
        upload_file_to_s3(local_path, s3_uri)
        return 1
    if not local_path.is_dir():
        return 0
    uploaded = 0
    for path in sorted(local_path.rglob("*")):
        if path.is_file():
            upload_file_to_s3(path, s3_join(s3_uri, str(path.relative_to(local_path))))
            uploaded += 1
    return uploaded


def list_s3_parquet_keys(s3_uri: str) -> list[str]:
    bucket, prefix = s3_split(s3_uri.rstrip("/") + "/")
    paginator = boto3.client("s3").get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for item in page.get("Contents", []):
            key = str(item.get("Key", ""))
            if key.endswith(".parquet"):
                keys.append(key)
    return sorted(keys)


def create_presigned_parquet_manifest(
    *,
    dataset_uri: str,
    manifest_prefix: str,
    label: str,
    expires_in_seconds: int = 6 * 60 * 60,
) -> str:
    bucket, _ = s3_split(dataset_uri.rstrip("/") + "/placeholder")
    keys = list_s3_parquet_keys(dataset_uri)
    if not keys:
        raise RuntimeError(f"No parquet files found for Databricks manifest: {dataset_uri}")
    s3 = boto3.client("s3")
    paths = [
        s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=expires_in_seconds,
        )
        for key in keys
    ]
    manifest = {
        "format": "parquet_presigned_manifest",
        "label": label,
        "created_at_utc": utc_now_iso(),
        "expires_in_seconds": int(expires_in_seconds),
        "source_prefix": dataset_uri,
        "file_count": len(paths),
        "paths": paths,
    }
    manifest_uri = s3_join(
        manifest_prefix,
        f"{label}_presigned_manifest_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json",
    )
    manifest_bucket, manifest_key = s3_split(manifest_uri)
    s3.put_object(
        Bucket=manifest_bucket,
        Key=manifest_key,
        Body=json.dumps(manifest).encode("utf-8"),
        ContentType="application/json",
    )
    return s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": manifest_bucket, "Key": manifest_key},
        ExpiresIn=expires_in_seconds,
    )


def get_thread_scraper() -> Any:
    scraper = getattr(THREAD_LOCAL, "scraper", None)
    if scraper is None:
        scraper = cloudscraper.create_scraper()
        THREAD_LOCAL.scraper = scraper
    return scraper


def make_batched_query(match_ids: list[int]) -> str:
    aliases = "\n".join(
        f"m{index}: match(id: {int(match_id)}) {MATCH_FRAGMENT}" for index, match_id in enumerate(match_ids)
    )
    return f"query BatchMatches {{\n{aliases}\n}}"


def retry_sleep_seconds(response: requests.Response | None, attempt: int, base_backoff: float) -> float:
    retry_after = response.headers.get("Retry-After") if response is not None else None
    if retry_after and retry_after.isdigit():
        return float(retry_after)
    return min(300.0, base_backoff * (2 ** max(0, attempt - 1))) * random.uniform(0.8, 1.25)


def fetch_stratz_batch(
    match_ids: list[int],
    *,
    token: str,
    limiter: WindowRateLimiter,
    timeout_seconds: int,
    retry_attempts: int,
    base_backoff: float,
) -> BatchResult:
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
                    return BatchResult(match_ids, [], list(match_ids), attempt, status_code, last_error)

                slim_payloads: list[dict[str, Any]] = []
                failed_match_ids: list[int] = []
                for index, match_id in enumerate(match_ids):
                    slim = slim_match_payload(data.get(f"m{index}"))
                    if slim is None:
                        failed_match_ids.append(int(match_id))
                    else:
                        slim_payloads.append(slim)
                return BatchResult(match_ids, slim_payloads, failed_match_ids, attempt, status_code, None)

            body = response.text[:500]
            last_error = f"HTTP {response.status_code}: {body}"
            if response.status_code not in RETRYABLE_STATUS_CODES:
                return BatchResult(match_ids, [], list(match_ids), attempt, status_code, last_error)
        except Exception as exc:
            last_error = str(exc)

        if attempt < retry_attempts:
            time.sleep(retry_sleep_seconds(response, attempt, base_backoff))

    return BatchResult(match_ids, [], list(match_ids), retry_attempts, status_code, last_error)


def existing_state_ids(state_dir: Path) -> set[int]:
    if not state_dir.exists():
        return set()
    ids: set[int] = set()
    for path in state_dir.rglob("*.json"):
        if path.name.endswith(".tmp"):
            continue
        try:
            ids.add(int(path.stem))
        except ValueError:
            continue
    return ids


def payload_partition(payload: dict[str, Any]) -> str:
    start_time = parse_int(payload.get("start_time"))
    if start_time is None:
        return "unknown_date"
    return datetime.fromtimestamp(start_time, timezone.utc).strftime("%Y-%m-%d")


def write_payload(state_dir: Path, payload: dict[str, Any]) -> Path:
    match_id = int(payload["match_id"])
    partition_dir = state_dir / payload_partition(payload)
    partition_dir.mkdir(parents=True, exist_ok=True)
    final_path = partition_dir / f"{match_id}.json"
    temp_path = partition_dir / f"{match_id}.json.tmp"
    temp_path.write_text(json.dumps(payload), encoding="utf-8")
    temp_path.replace(final_path)
    return final_path


def append_failed_batch(path: Path, result: BatchResult) -> None:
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


def seed_opendota_matches(args: argparse.Namespace, checkpoint_path: Path) -> dict[str, Any]:
    seed_csv = args.seed_csv
    start_utc = parse_utc_datetime(args.start_utc)
    end_utc = parse_utc_datetime(args.end_utc)
    if start_utc >= end_utc:
        raise SystemExit(f"start-utc must be before end-utc: {start_utc.isoformat()} >= {end_utc.isoformat()}")

    seen = existing_seed_ids(seed_csv)
    pulled = 0
    windows_completed = 0
    window_seconds = max(1, int(args.seed_window_days)) * 24 * 60 * 60
    window_end = end_utc

    while window_end > start_utc and not STOP_EVENT.is_set():
        window_start = max(start_utc, window_end - timedelta(seconds=window_seconds))
        window_start_ts = int(window_start.timestamp())
        window_end_ts = int(window_end.timestamp())
        offset = 0
        print(f"Seed window {window_start.isoformat()} -> {window_end.isoformat()}", flush=True)

        while not STOP_EVENT.is_set():
            if args.max_seed_rows and pulled >= args.max_seed_rows:
                break
            limit = args.seed_page_size
            if args.max_seed_rows:
                limit = min(limit, args.max_seed_rows - pulled)
            query = build_opendota_seed_query(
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
                row["ingest_ts_utc"] = utc_now_iso()
                row["source_window_start_utc"] = window_start.isoformat()
                row["source_window_end_utc"] = window_end.isoformat()
                new_rows.append(row)

            append_seed_rows(seed_csv, new_rows)
            pulled += len(new_rows)
            print(f"  seed offset={offset} page={len(rows)} new={len(new_rows)} total_new={pulled}", flush=True)
            write_json(
                checkpoint_path,
                {
                    "phase": "seed",
                    "seed_csv": str(seed_csv),
                    "known_match_ids": len(seen),
                    "new_rows": pulled,
                    "current_window_start_utc": window_start.isoformat(),
                    "current_window_end_utc": window_end.isoformat(),
                    "updated_at_utc": utc_now_iso(),
                },
            )
            if len(rows) < limit:
                break
            offset += limit
            time.sleep(max(0.0, args.seed_sleep_seconds))

        windows_completed += 1
        if args.max_seed_rows and pulled >= args.max_seed_rows:
            break
        window_end = window_start

    summary = {
        "seed_csv": str(seed_csv),
        "new_rows": int(pulled),
        "known_match_ids": int(len(seen)),
        "windows_completed": int(windows_completed),
        "start_utc": start_utc.isoformat(),
        "end_utc": end_utc.isoformat(),
        "finished_at_utc": utc_now_iso(),
        "stopped": STOP_EVENT.is_set(),
    }
    write_json(args.seed_summary_path, summary)
    return summary


def load_seed_match_ids(seed_csv: Path) -> list[int]:
    if not seed_csv.exists():
        raise FileNotFoundError(f"Seed CSV does not exist: {seed_csv}")
    df = pd.read_csv(seed_csv, usecols=["match_id", "start_time"])
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(int)
    df["start_time"] = pd.to_numeric(df["start_time"], errors="coerce")
    df = df.drop_duplicates(subset=["match_id"]).sort_values(["start_time", "match_id"], ascending=[False, False])
    return [int(match_id) for match_id in df["match_id"]]


def chunked(values: list[int], size: int) -> list[list[int]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def replace_output_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def partition_date_from_start_time(start_time: Any) -> str:
    parsed = parse_int(start_time)
    if parsed is None:
        return "unknown"
    return datetime.fromtimestamp(parsed, timezone.utc).strftime("%Y-%m-%d")


def write_parquet_partition(rows: list[dict[str, Any]], output_dir: Path, dt: str, columns: list[str]) -> int:
    partition_dir = output_dir / f"dt={dt}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    part_index = len(list(partition_dir.glob("part-*.parquet")))
    output_path = partition_dir / f"part-{part_index:05d}.parquet"
    file_columns = [column for column in columns if column != "dt"]
    if not rows:
        frame = pd.DataFrame(columns=file_columns)
    else:
        frame = pd.DataFrame(rows)
        for column in file_columns:
            if column not in frame.columns:
                frame[column] = None
        frame = frame[file_columns]
    frame.to_parquet(output_path, index=False)
    return len(frame)


def write_frame_partition(frame: pd.DataFrame, output_dir: Path, dt: str) -> int:
    partition_dir = output_dir / f"dt={dt}"
    partition_dir.mkdir(parents=True, exist_ok=True)
    part_index = len(list(partition_dir.glob("part-*.parquet")))
    output_path = partition_dir / f"part-{part_index:05d}.parquet"
    frame = frame.drop(columns=["dt"], errors="ignore")
    frame.to_parquet(output_path, index=False)
    return len(frame)


def materialize_seed_parquet(seed_csv: Path, output_dir: Path) -> dict[str, Any]:
    if not seed_csv.exists():
        return {
            "seed_csv": str(seed_csv),
            "seed_parquet_dir": str(output_dir),
            "rows": 0,
            "partitions": 0,
            "skipped": True,
            "reason": "seed_csv_missing",
        }
    replace_output_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = 0
    partitions: set[str] = set()
    min_start_time: int | None = None
    max_start_time: int | None = None
    chunk_rows = 100_000

    for chunk in pd.read_csv(seed_csv, chunksize=chunk_rows):
        if chunk.empty:
            continue
        chunk["match_id"] = pd.to_numeric(chunk["match_id"], errors="coerce")
        chunk = chunk.dropna(subset=["match_id"]).copy()
        chunk["match_id"] = chunk["match_id"].astype("int64")
        chunk = chunk.drop_duplicates(subset=["match_id"])
        if chunk.empty:
            continue
        chunk["start_time"] = pd.to_numeric(chunk.get("start_time"), errors="coerce").astype("Int64")
        valid_start_times = chunk["start_time"].dropna()
        if not valid_start_times.empty:
            chunk_min = int(valid_start_times.min())
            chunk_max = int(valid_start_times.max())
            min_start_time = chunk_min if min_start_time is None else min(min_start_time, chunk_min)
            max_start_time = chunk_max if max_start_time is None else max(max_start_time, chunk_max)
        chunk["dt"] = chunk["start_time"].map(partition_date_from_start_time)
        for dt, partition_frame in chunk.groupby("dt", dropna=False):
            dt_value = str(dt)
            write_frame_partition(partition_frame, output_dir, dt_value)
            partitions.add(dt_value)
            rows += len(partition_frame)

    summary = {
        "seed_csv": str(seed_csv),
        "seed_parquet_dir": str(output_dir),
        "rows": int(rows),
        "partitions": int(len(partitions)),
        "chunk_rows": int(chunk_rows),
        "dedupe_scope": "per_chunk",
        "min_start_time_utc": (
            datetime.fromtimestamp(min_start_time, timezone.utc).isoformat() if min_start_time else None
        ),
        "max_start_time_utc": (
            datetime.fromtimestamp(max_start_time, timezone.utc).isoformat() if max_start_time else None
        ),
        "finished_at_utc": utc_now_iso(),
    }
    write_json(output_dir.with_suffix(".summary.json"), summary)
    return summary


def write_checkpoint(
    path: Path,
    *,
    phase: str,
    args: argparse.Namespace,
    limiter: WindowRateLimiter | None,
    started_at_utc: str,
    seed_count: int,
    existing_count_at_start: int,
    fetched_this_run: int,
    failed_this_run: int,
    completed_batches: int,
    total_batches: int,
    ec2_metadata: dict[str, Any],
) -> None:
    write_json(
        path,
        {
            "phase": phase,
            "started_at_utc": started_at_utc,
            "updated_at_utc": utc_now_iso(),
            "seed_csv": str(args.seed_csv),
            "state_dir": str(args.state_dir),
            "seed_match_ids": int(seed_count),
            "existing_payloads_at_start": int(existing_count_at_start),
            "fetched_this_run": int(fetched_this_run),
            "failed_this_run": int(failed_this_run),
            "completed_batches": int(completed_batches),
            "total_batches": int(total_batches),
            "stopped": STOP_EVENT.is_set(),
            "rate_limiter": limiter.snapshot() if limiter else None,
            "ec2": ec2_metadata,
            "disk": disk_snapshot(args.work_dir),
        },
    )


def run_stratz_enrichment(args: argparse.Namespace, ec2_metadata: dict[str, Any]) -> dict[str, Any]:
    token = os.getenv("STRATZ_API_TOKEN")
    if not token:
        raise RuntimeError("STRATZ_API_TOKEN not found in environment/.env")

    args.state_dir.mkdir(parents=True, exist_ok=True)
    seed_ids = load_seed_match_ids(args.seed_csv)
    existing_ids = existing_state_ids(args.state_dir)
    remaining_ids = [match_id for match_id in seed_ids if match_id not in existing_ids]
    if args.max_stratz_matches:
        remaining_ids = remaining_ids[: args.max_stratz_matches]
    batches = chunked(remaining_ids, max(1, int(args.batch_size)))
    if args.max_batches:
        batches = batches[: args.max_batches]

    limiter = WindowRateLimiter(
        per_second=args.max_requests_per_second,
        per_minute=args.max_requests_per_minute,
        per_hour=args.max_requests_per_hour,
        per_day=args.max_requests_per_day,
    )
    started_at_utc = utc_now_iso()
    fetched_this_run = 0
    failed_this_run = 0
    completed_batches = 0
    last_checkpoint = time.monotonic()

    print(
        json.dumps(
            {
                "phase": "stratz_enrichment",
                "seed_match_ids": len(seed_ids),
                "existing_payloads": len(existing_ids),
                "remaining_match_ids": len(remaining_ids),
                "batches": len(batches),
                "batch_size": args.batch_size,
                "workers": args.workers,
            },
            indent=2,
        ),
        flush=True,
    )

    def handle_result(result: BatchResult) -> None:
        nonlocal fetched_this_run, failed_this_run, completed_batches, last_checkpoint
        for payload in result.payloads:
            write_payload(args.state_dir, payload)
            fetched_this_run += 1
        if result.failed_match_ids:
            failed_this_run += len(result.failed_match_ids)
            append_failed_batch(args.failed_batches_path, result)
        completed_batches += 1
        if (
            completed_batches % max(1, args.checkpoint_every_batches) == 0
            or time.monotonic() - last_checkpoint >= args.checkpoint_every_seconds
        ):
            write_checkpoint(
                args.checkpoint_path,
                phase="stratz_enrichment",
                args=args,
                limiter=limiter,
                started_at_utc=started_at_utc,
                seed_count=len(seed_ids),
                existing_count_at_start=len(existing_ids),
                fetched_this_run=fetched_this_run,
                failed_this_run=failed_this_run,
                completed_batches=completed_batches,
                total_batches=len(batches),
                ec2_metadata=ec2_metadata,
            )
            last_checkpoint = time.monotonic()
        if completed_batches % max(1, args.progress_every_batches) == 0:
            print(
                f"STRATZ batches {completed_batches}/{len(batches)}; "
                f"fetched={fetched_this_run}; failed={failed_this_run}",
                flush=True,
            )

    pending: set[concurrent.futures.Future[BatchResult]] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        batch_iter = iter(batches)
        while not STOP_EVENT.is_set():
            while len(pending) < max(1, args.workers) and not STOP_EVENT.is_set():
                try:
                    batch = next(batch_iter)
                except StopIteration:
                    break
                pending.add(
                    executor.submit(
                        fetch_stratz_batch,
                        batch,
                        token=token,
                        limiter=limiter,
                        timeout_seconds=args.stratz_timeout_seconds,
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

    write_checkpoint(
        args.checkpoint_path,
        phase="stratz_enrichment_complete",
        args=args,
        limiter=limiter,
        started_at_utc=started_at_utc,
        seed_count=len(seed_ids),
        existing_count_at_start=len(existing_ids),
        fetched_this_run=fetched_this_run,
        failed_this_run=failed_this_run,
        completed_batches=completed_batches,
        total_batches=len(batches),
        ec2_metadata=ec2_metadata,
    )
    summary = {
        "seed_match_ids": int(len(seed_ids)),
        "existing_payloads_at_start": int(len(existing_ids)),
        "requested_match_ids_this_run": int(len(remaining_ids)),
        "batches_this_run": int(len(batches)),
        "fetched_this_run": int(fetched_this_run),
        "failed_this_run": int(failed_this_run),
        "completed_batches": int(completed_batches),
        "state_dir": str(args.state_dir),
        "checkpoint_path": str(args.checkpoint_path),
        "failed_batches_path": str(args.failed_batches_path),
        "stopped": STOP_EVENT.is_set(),
        "started_at_utc": started_at_utc,
        "finished_at_utc": utc_now_iso(),
    }
    write_json(args.stratz_summary_path, summary)
    return summary


def iter_state_payload_paths(state_dir: Path) -> list[Path]:
    if not state_dir.exists():
        return []
    return sorted(path for path in state_dir.rglob("*.json") if not path.name.endswith(".tmp"))


def observed_rows_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if payload.get("gameMode") not in {None, "TURBO"}:
        return []
    rows: list[dict[str, Any]] = []
    match_id = payload.get("match_id")
    start_time = payload.get("start_time")
    dt = partition_date_from_start_time(start_time)
    rank_band = stratz_bracket_rank_band(payload.get("bracket"))
    for player in payload.get("players", []) or []:
        hero_id = player.get("heroId")
        lane_style = normalize_observed_lane_style(
            player.get("position"),
            player.get("lane"),
            player.get("role"),
            player.get("roleBasic"),
        )
        if not hero_id or lane_style is None:
            continue
        rows.append(
            {
                "match_id": int(match_id),
                "start_time": start_time,
                "rank_band": rank_band,
                "hero_id": int(hero_id),
                "team_win": int(bool(player.get("isVictory"))),
                "lane": player.get("lane"),
                "role": player.get("role"),
                "role_basic": player.get("roleBasic"),
                "position": player.get("position"),
                "lane_style": lane_style,
                "source": "stratz_player_position",
                "dt": dt,
            }
        )
    return rows


def raw_state_row_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    start_time = payload.get("start_time")
    return {
        "match_id": int(payload["match_id"]),
        "start_time": start_time,
        "duration": payload.get("duration"),
        "didRadiantWin": payload.get("didRadiantWin"),
        "gameMode": payload.get("gameMode"),
        "bracket": payload.get("bracket"),
        "averageRank": payload.get("averageRank"),
        "gameVersionId": payload.get("gameVersionId"),
        "payload_json": json.dumps(payload, separators=(",", ":")),
        "dt": partition_date_from_start_time(start_time),
    }


def materialize_state_parquet_outputs(
    state_dir: Path,
    *,
    observed_output_dir: Path,
    raw_output_dir: Path,
) -> dict[str, Any]:
    replace_output_path(observed_output_dir)
    replace_output_path(raw_output_dir)
    observed_output_dir.mkdir(parents=True, exist_ok=True)
    raw_output_dir.mkdir(parents=True, exist_ok=True)
    payload_paths = iter_state_payload_paths(state_dir)
    observed_row_count = 0
    raw_row_count = 0
    match_ids_with_positions: set[int] = set()
    min_start_time: int | None = None
    max_start_time: int | None = None
    observed_partitions = 0
    raw_partitions = 0
    raw_rows_by_dt: dict[str, list[dict[str, Any]]] = {}
    observed_rows_by_dt: dict[str, list[dict[str, Any]]] = {}

    def flush_raw_rows() -> int:
        written = 0
        for dt, raw_rows in sorted(raw_rows_by_dt.items()):
            if raw_rows:
                write_parquet_partition(raw_rows, raw_output_dir, dt, RAW_STATE_COLUMNS)
                written += 1
        raw_rows_by_dt.clear()
        return written

    def flush_observed_rows() -> int:
        written = 0
        for dt, observed_rows in sorted(observed_rows_by_dt.items()):
            if observed_rows:
                write_parquet_partition(observed_rows, observed_output_dir, dt, OBSERVED_POSITION_COLUMNS)
                written += 1
        observed_rows_by_dt.clear()
        return written

    raw_flush_rows = 5_000
    observed_flush_rows = 50_000
    raw_buffered = 0
    observed_buffered = 0

    for path in payload_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("gameMode") in {None, "TURBO"}:
            raw_row = raw_state_row_from_payload(payload)
            raw_rows_by_dt.setdefault(str(raw_row["dt"]), []).append(raw_row)
            raw_row_count += 1
            raw_buffered += 1
        for row in observed_rows_from_payload(payload):
            observed_rows_by_dt.setdefault(str(row["dt"]), []).append(row)
            observed_row_count += 1
            observed_buffered += 1
            match_ids_with_positions.add(int(row["match_id"]))
        start_time = parse_int(payload.get("start_time"))
        if start_time is not None:
            min_start_time = start_time if min_start_time is None else min(min_start_time, start_time)
            max_start_time = start_time if max_start_time is None else max(max_start_time, start_time)
        if raw_buffered >= raw_flush_rows:
            raw_partitions += flush_raw_rows()
            raw_buffered = 0
        if observed_buffered >= observed_flush_rows:
            observed_partitions += flush_observed_rows()
            observed_buffered = 0

    if raw_rows_by_dt:
        raw_partitions += flush_raw_rows()
    if observed_rows_by_dt:
        observed_partitions += flush_observed_rows()

    if raw_partitions == 0:
        write_parquet_partition([], raw_output_dir, "empty", RAW_STATE_COLUMNS)
    if observed_partitions == 0:
        write_parquet_partition([], observed_output_dir, "empty", OBSERVED_POSITION_COLUMNS)

    summary = {
        "state_payload_files": int(len(payload_paths)),
        "raw_state_rows": int(raw_row_count),
        "raw_state_partitions": int(raw_partitions),
        "raw_flush_rows": int(raw_flush_rows),
        "raw_states_parquet_dir": str(raw_output_dir),
        "observed_position_rows": int(observed_row_count),
        "observed_position_matches": int(len(match_ids_with_positions)),
        "observed_position_partitions": int(observed_partitions),
        "observed_flush_rows": int(observed_flush_rows),
        "observed_positions_parquet_dir": str(observed_output_dir),
        "min_start_time_utc": (
            datetime.fromtimestamp(min_start_time, timezone.utc).isoformat() if min_start_time else None
        ),
        "max_start_time_utc": (
            datetime.fromtimestamp(max_start_time, timezone.utc).isoformat() if max_start_time else None
        ),
        "finished_at_utc": utc_now_iso(),
    }
    write_json(observed_output_dir.with_suffix(".summary.json"), summary)
    return summary


def upload_outputs(args: argparse.Namespace, final_summary_path: Path) -> dict[str, Any]:
    s3_prefix = args.s3_prefix
    uploads: dict[str, str | int | None] = {}
    required_paths = {
        "opendota_seed_parquet": args.seed_parquet_dir,
        "opendota_seed_summary": args.seed_summary_path,
        "stratz_summary": args.stratz_summary_path,
        "checkpoint": args.checkpoint_path,
        "raw_stratz_payloads_parquet": args.raw_states_parquet_dir,
        "observed_positions_parquet": args.observed_positions_parquet_dir,
        "observed_positions_summary": args.observed_positions_parquet_dir.with_suffix(".summary.json"),
        "final_summary": final_summary_path,
    }
    if args.failed_batches_path.exists():
        required_paths["failed_batches_jsonl"] = args.failed_batches_path

    for label, path in required_paths.items():
        if path.exists():
            uri = s3_join(s3_prefix, path.name)
            uploaded_files = upload_path_to_s3(path, uri)
            uploads[label] = uri
            uploads[f"{label}_uploaded_files"] = uploaded_files
        else:
            uploads[label] = None

    databricks_inputs = {
        "opendota_bronze_input_uri": uploads.get("opendota_seed_parquet"),
        "stratz_observed_positions_uri": uploads.get("observed_positions_parquet"),
        "stratz_raw_states_uri": uploads.get("raw_stratz_payloads_parquet"),
        "catalog": args.databricks_catalog,
        "schema": args.databricks_schema,
        "created_at_utc": utc_now_iso(),
    }
    args.databricks_inputs_path.write_text(json.dumps(databricks_inputs, indent=2), encoding="utf-8")
    databricks_inputs_uri = s3_join(s3_prefix, args.databricks_inputs_path.name)
    upload_file_to_s3(args.databricks_inputs_path, databricks_inputs_uri)
    uploads["databricks_inputs_json"] = databricks_inputs_uri
    return uploads


def infer_databricks_job_id(path: Path) -> str | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    run_page_url = str(payload.get("run_page_url", ""))
    match = re.search(r"#job/(\d+)/run/", run_page_url)
    return match.group(1) if match else None


def databricks_notebook_params(
    args: argparse.Namespace,
    bronze_input_uri: str,
    observed_positions_uri: str | None,
) -> dict[str, str]:
    manifest_prefix = s3_join(args.s3_prefix, "manifests")
    notebook_bronze_uri = bronze_input_uri
    notebook_observed_uri = observed_positions_uri or ""
    if bronze_input_uri.startswith("s3://") and not bronze_input_uri.lower().endswith((".csv", ".csv.gz")):
        notebook_bronze_uri = create_presigned_parquet_manifest(
            dataset_uri=bronze_input_uri,
            manifest_prefix=manifest_prefix,
            label="opendota_seed_parquet",
        )
    if notebook_observed_uri.startswith("s3://") and not notebook_observed_uri.lower().endswith((".csv", ".csv.gz")):
        notebook_observed_uri = create_presigned_parquet_manifest(
            dataset_uri=notebook_observed_uri,
            manifest_prefix=manifest_prefix,
            label="stratz_observed_positions_parquet",
        )
    return {
        "bronze_input_uri": notebook_bronze_uri,
        "observed_positions_uri": notebook_observed_uri,
        "catalog": args.databricks_catalog,
        "schema": args.databricks_schema,
        "prior_strength": "50.0",
        "recent_days": str(args.databricks_recent_days),
        "aws_secret_scope": "",
    }


def submit_databricks_job(
    args: argparse.Namespace,
    bronze_input_uri: str | None,
    observed_positions_uri: str | None,
) -> dict[str, Any] | None:
    if not bronze_input_uri:
        raise RuntimeError("Cannot submit Databricks job without an uploaded bronze input URI.")
    host = os.getenv("DATABRICKS_HOST", "").strip().rstrip("/")
    token = os.getenv("DATABRICKS_TOKEN", "").strip()
    if not host or not token:
        raise RuntimeError("DATABRICKS_HOST and DATABRICKS_TOKEN are required for --submit-databricks.")
    if not host.startswith("http"):
        host = "https://" + host

    params = databricks_notebook_params(args, bronze_input_uri, observed_positions_uri)
    if args.databricks_job_id:
        endpoint = "/api/2.1/jobs/run-now"
        body = {
            "job_id": int(args.databricks_job_id),
            "notebook_params": params,
        }
    else:
        endpoint = "/api/2.1/jobs/runs/submit"
        body = {
            "run_name": "turbo_meta_picker_ytd_stratz_presigned_manifest",
            "tasks": [
                {
                    "task_key": "build_medallion",
                    "notebook_task": {
                        "notebook_path": "/Users/james.liu27@ncf.edu/project2/turbo_meta_medallion",
                        "base_parameters": params,
                        "source": "WORKSPACE",
                    },
                }
            ],
        }
    response = requests.post(
        f"{host}{endpoint}",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json=body,
        timeout=30,
    )
    response.raise_for_status()
    result = response.json()
    result["submitted_at_utc"] = utc_now_iso()
    result["submit_endpoint"] = endpoint
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    now_utc = datetime.now(timezone.utc)
    default_start = datetime(now_utc.year, 1, 1, tzinfo=timezone.utc).date().isoformat()
    default_end = now_utc.isoformat()
    parser = argparse.ArgumentParser(description="One-time YTD Turbo STRATZ backfill.")
    parser.add_argument("--start-utc", default=default_start, help="Inclusive UTC start. Default: Jan 1 current year.")
    parser.add_argument("--end-utc", default=default_end, help="Exclusive UTC end. Default: now.")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--seed-csv", type=Path, default=None)
    parser.add_argument("--seed-parquet-dir", type=Path, default=None)
    parser.add_argument("--state-dir", type=Path, default=None)
    parser.add_argument("--raw-states-parquet-dir", type=Path, default=None)
    parser.add_argument("--observed-positions-parquet-dir", type=Path, default=None)
    parser.add_argument("--skip-seed", action="store_true", help="Use the existing seed CSV and skip OpenDota seeding.")
    parser.add_argument("--seed-only", action="store_true")
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Only rebuild Parquet outputs and summaries from existing STRATZ states.",
    )
    parser.add_argument("--no-finalize", action="store_true")
    parser.add_argument("--seed-window-days", type=int, default=1)
    parser.add_argument("--seed-page-size", type=int, default=1000)
    parser.add_argument("--seed-sleep-seconds", type=float, default=0.25)
    parser.add_argument("--max-seed-rows", type=int, default=0, help="0 means no cap.")
    parser.add_argument("--source-min-rank-tier", type=int, default=None)
    parser.add_argument("--source-max-rank-tier", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-batches", type=int, default=0, help="Debug cap. 0 means no cap.")
    parser.add_argument("--max-stratz-matches", type=int, default=0, help="Debug cap. 0 means no cap.")
    parser.add_argument("--retry-attempts", type=int, default=6)
    parser.add_argument("--base-backoff-seconds", type=float, default=3.0)
    parser.add_argument("--stratz-timeout-seconds", type=int, default=90)
    parser.add_argument("--max-requests-per-second", type=int, default=6)
    parser.add_argument("--max-requests-per-minute", type=int, default=120)
    parser.add_argument("--max-requests-per-hour", type=int, default=1200)
    parser.add_argument("--max-requests-per-day", type=int, default=12000)
    parser.add_argument("--checkpoint-every-batches", type=int, default=25)
    parser.add_argument("--checkpoint-every-seconds", type=int, default=120)
    parser.add_argument("--progress-every-batches", type=int, default=25)
    parser.add_argument("--upload-s3", action="store_true")
    parser.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    parser.add_argument("--submit-databricks", action="store_true")
    parser.add_argument("--databricks-job-id", default=None)
    parser.add_argument("--databricks-catalog", default="workspace")
    parser.add_argument("--databricks-schema", default="turbo_meta_picker")
    parser.add_argument("--databricks-recent-days", type=int, default=7)
    return parser


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.seed_csv = args.seed_csv or args.work_dir / "opendota_turbo_ytd_matches.csv"
    args.seed_parquet_dir = args.seed_parquet_dir or args.work_dir / "opendota_turbo_ytd_matches_parquet"
    args.state_dir = args.state_dir or args.work_dir / "stratz_public_states"
    args.raw_states_parquet_dir = args.raw_states_parquet_dir or args.work_dir / "stratz_raw_payloads_parquet"
    args.observed_positions_parquet_dir = (
        args.observed_positions_parquet_dir or args.work_dir / "stratz_observed_positions_parquet"
    )
    args.seed_summary_path = args.seed_csv.with_suffix(".summary.json")
    args.stratz_summary_path = args.work_dir / "stratz_enrichment.summary.json"
    args.checkpoint_path = args.work_dir / "backfill_checkpoint.json"
    args.failed_batches_path = args.work_dir / "failed_stratz_batches.jsonl"
    args.databricks_inputs_path = args.work_dir / "databricks_backfill_inputs.json"
    return args


def main() -> None:
    install_signal_handlers()
    parser = build_arg_parser()
    args = resolve_paths(parser.parse_args())
    ec2_metadata = detect_ec2_environment()
    started_at_utc = utc_now_iso()

    if args.finalize_only:
        seed_summary = read_json_if_exists(args.seed_summary_path)
        stratz_summary = read_json_if_exists(args.stratz_summary_path)
    else:
        seed_summary = {}
        if args.skip_seed:
            if not args.seed_csv.exists():
                raise FileNotFoundError(f"--skip-seed requested but seed CSV does not exist: {args.seed_csv}")
            seed_summary = {
                "seed_csv": str(args.seed_csv),
                "known_match_ids": len(load_seed_match_ids(args.seed_csv)),
                "skipped": True,
            }
        else:
            seed_summary = seed_opendota_matches(args, args.checkpoint_path)

        if args.seed_only or STOP_EVENT.is_set():
            stratz_summary = {}
        else:
            stratz_summary = run_stratz_enrichment(args, ec2_metadata)

    seed_parquet_summary = {}
    if args.seed_csv.exists():
        seed_parquet_summary = materialize_seed_parquet(args.seed_csv, args.seed_parquet_dir)

    state_parquet_summary = {}
    if not args.no_finalize and not args.seed_only:
        state_parquet_summary = materialize_state_parquet_outputs(
            args.state_dir,
            observed_output_dir=args.observed_positions_parquet_dir,
            raw_output_dir=args.raw_states_parquet_dir,
        )

    final_summary = {
        "script": "project2.pipeline.backfill_stratz_ytd_turbo",
        "started_at_utc": started_at_utc,
        "finished_at_utc": utc_now_iso(),
        "start_utc": parse_utc_datetime(args.start_utc).isoformat(),
        "end_utc": parse_utc_datetime(args.end_utc).isoformat(),
        "work_dir": str(args.work_dir),
        "seed_summary": seed_summary,
        "seed_parquet_summary": seed_parquet_summary,
        "stratz_summary": stratz_summary,
        "state_parquet_summary": state_parquet_summary,
        "ec2": ec2_metadata,
        "disk": disk_snapshot(args.work_dir),
        "s3_uploads": None,
        "databricks_submission": None,
        "stopped": STOP_EVENT.is_set(),
    }
    final_summary_path = args.work_dir / "backfill_final_summary.json"
    write_json(final_summary_path, final_summary)

    if args.upload_s3:
        uploads = upload_outputs(args, final_summary_path)
        final_summary["s3_uploads"] = uploads
        if args.submit_databricks:
            try:
                final_summary["databricks_submission"] = submit_databricks_job(
                    args,
                    str(uploads.get("opendota_seed_parquet") or ""),
                    str(uploads.get("observed_positions_parquet") or ""),
                )
            except Exception as exc:
                final_summary["databricks_submission"] = {
                    "error": str(exc),
                    "failed_at_utc": utc_now_iso(),
                }
        write_json(final_summary_path, final_summary)
    elif args.submit_databricks:
        raise RuntimeError("--submit-databricks requires --upload-s3 so Databricks has a bronze input URI.")

    print(json.dumps(final_summary, indent=2))
    if STOP_EVENT.is_set():
        sys.exit(130)


if __name__ == "__main__":
    main()
