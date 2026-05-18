"""Watch the lean STRATZ player-result pull and emit a completion marker.

The player-result pull can leave a small number of seed match ids unresolved
because STRATZ returns HTTP 200 but no player payload for that match. For the
one-time Statistics 2 backfill, those ids should not keep the completion hook
open forever. This watcher treats fetched ids plus those permanent no-payload
ids as covered, writes a JSON marker, uploads it to S3 when requested, and can
optionally run a follow-up command.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from project2.pipeline.backfill_stratz_ytd_turbo import s3_join, upload_file_to_s3


DEFAULT_WORK_DIR = Path("project2/sample_data/statistics2")
DEFAULT_SEED_CSV = Path("project2/sample_data/stratz_ytd_backfill/opendota_turbo_ytd_matches.csv")
DEFAULT_S3_PREFIX = (
    "s3://dota-analytics-project2-993445502942-us-east-1/"
    "project2/statistics2/player_match_rows/"
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def count_seed_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def load_permanent_failed_ids(path: Path) -> set[int]:
    """Return failed ids from successful STRATZ responses with no match payload.

    Network/DNS/5xx failures are intentionally ignored because they are retryable
    and should not count toward completion.
    """

    failed: set[int] = set()
    if not path.exists():
        return failed
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("status_code") != 200 or payload.get("error"):
                continue
            for match_id in payload.get("failed_match_ids") or []:
                try:
                    failed.add(int(match_id))
                except (TypeError, ValueError):
                    continue
    return failed


def write_marker(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_status(args: argparse.Namespace) -> dict[str, Any]:
    seed_rows = count_seed_rows(args.seed_csv)
    fetched_ids = count_lines(args.fetched_ids_path)
    permanent_failed_ids = load_permanent_failed_ids(args.failed_batches_path)
    covered_rows = fetched_ids + len(permanent_failed_ids)
    remaining_rows = max(0, seed_rows - covered_rows)
    complete = seed_rows > 0 and remaining_rows <= args.remaining_tolerance
    return {
        "phase": "stratz_player_results_completion_watch",
        "checked_at_utc": utc_now_iso(),
        "seed_csv": str(args.seed_csv),
        "seed_rows": seed_rows,
        "fetched_id_lines": fetched_ids,
        "permanent_failed_match_ids": len(permanent_failed_ids),
        "covered_rows": covered_rows,
        "remaining_rows": remaining_rows,
        "remaining_tolerance": args.remaining_tolerance,
        "complete": complete,
        "marker_path": str(args.marker_path),
    }


def run_hook(command: str, marker_path: Path) -> int:
    if not command:
        return 0
    env = dict(os.environ)
    env["PLAYER_RESULTS_COMPLETION_MARKER"] = str(marker_path)
    completed = subprocess.run(
        command,
        shell=True,
        check=False,
        env=env,
    )
    return int(completed.returncode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch STRATZ player-result completion.")
    parser.add_argument("--seed-csv", type=Path, default=DEFAULT_SEED_CSV)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--remaining-tolerance", type=int, default=0)
    parser.add_argument("--once", action="store_true", help="Check once and exit.")
    parser.add_argument("--upload-s3", action="store_true")
    parser.add_argument("--s3-prefix", default=DEFAULT_S3_PREFIX)
    parser.add_argument("--hook-command", default="")
    args = parser.parse_args()

    args.fetched_ids_path = args.work_dir / "player_results_fetched_match_ids.txt"
    args.failed_batches_path = args.work_dir / "player_results_failed_batches.jsonl"
    args.marker_path = args.work_dir / "player_results_may_complete.json"

    while True:
        status = build_status(args)
        write_marker(args.marker_path, status)
        print(json.dumps(status, sort_keys=True), flush=True)

        if status["complete"]:
            if args.upload_s3:
                upload_file_to_s3(args.marker_path, s3_join(args.s3_prefix, args.marker_path.name))
            hook_rc = run_hook(args.hook_command, args.marker_path)
            if hook_rc:
                raise SystemExit(hook_rc)
            return

        if args.once:
            return
        time.sleep(max(1, int(args.poll_seconds)))


if __name__ == "__main__":
    main()
