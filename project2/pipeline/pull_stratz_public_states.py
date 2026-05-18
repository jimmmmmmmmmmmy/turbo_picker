"""Pull slim STRATZ public-state payloads for observed player positions.

The OpenDota public Turbo match feed used by Project 2 gives teams and winners,
but not player lane assignment. This puller keeps the Project 2 lane pipeline
honest by fetching match-derived STRATZ player fields such as `lane`, `role`,
`roleBasic`, and `position` for a bounded subset of those same match ids.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cloudscraper
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

STRATZ_URL = "https://api.stratz.com/graphql"
STRATZ_TOKEN = os.getenv("STRATZ_API_TOKEN")
DEFAULT_PUBLIC_MATCHES = Path("project2/sample_data/opendota_public_turbo_matches_week_stratified.csv")
DEFAULT_OUTPUT_DIR = Path("project2/sample_data/stratz_public_states")
DEFAULT_QUERY_PATH = Path("queries/stratz_public_state_query.graphql")
RATE_LIMIT_DELAY = 0.5
MAX_RETRIES = 5
INITIAL_BACKOFF = 2.0

MATCH_FRAGMENT = """
{
  id
  didRadiantWin
  durationSeconds
  startDateTime
  gameMode
  bracket
  averageRank
  gameVersionId
  topLaneOutcome
  midLaneOutcome
  bottomLaneOutcome
  players {
    heroId
    isRadiant
    isVictory
    lane
    role
    roleBasic
    position
    playerSlot
  }
}
"""


def load_public_matches(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"match_id", "start_time"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required public match columns: {sorted(missing)}")
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(int)
    df["start_time"] = pd.to_numeric(df["start_time"], errors="coerce")
    return df.sort_values(["start_time", "match_id"], ascending=[False, False]).reset_index(drop=True)


def existing_match_ids(output_dir: Path) -> set[int]:
    return {int(path.stem) for path in output_dir.glob("*.json") if path.stem.isdigit()}


def choose_match_ids(
    public_matches: pd.DataFrame,
    *,
    existing_ids: set[int],
    limit: int,
    sample: str,
    seed: int,
) -> list[int]:
    candidates = [int(match_id) for match_id in public_matches["match_id"] if int(match_id) not in existing_ids]
    if limit > 0:
        if sample == "random":
            rng = random.Random(seed)
            return rng.sample(candidates, min(limit, len(candidates)))
        return candidates[:limit]
    return candidates


def create_scraper():
    return cloudscraper.create_scraper()


def api_call_with_backoff(scraper, query: str, match_id: int) -> dict[str, Any] | None:
    backoff = INITIAL_BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = scraper.post(
                STRATZ_URL,
                json={"query": query, "variables": {"matchId": int(match_id)}},
                headers={
                    "Authorization": f"Bearer {STRATZ_TOKEN}",
                    "Content-Type": "application/json",
                },
                timeout=60,
            )
            if response.status_code == 200:
                payload = response.json()
                return payload.get("data", {}).get("match")
            if response.status_code not in {429, 500, 502, 503, 504}:
                print(f"\n    HTTP {response.status_code}; not retrying.", end="", flush=True)
                return None
        except Exception as exc:
            print(f"\n    Error: {exc}.", end="", flush=True)

        if attempt < MAX_RETRIES:
            print(f" retrying in {backoff:.0f}s...", end="", flush=True)
            time.sleep(backoff)
            backoff *= 2.0
    return None


def batched_api_call_with_backoff(scraper, match_ids: list[int]) -> dict[int, dict[str, Any] | None]:
    aliases = "\n".join(
        f"m{index}: match(id: {int(match_id)}) {MATCH_FRAGMENT}" for index, match_id in enumerate(match_ids)
    )
    query = f"query BatchMatches {{\n{aliases}\n}}"
    backoff = INITIAL_BACKOFF
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = scraper.post(
                STRATZ_URL,
                json={"query": query},
                headers={
                    "Authorization": f"Bearer {STRATZ_TOKEN}",
                    "Content-Type": "application/json",
                },
                timeout=90,
            )
            if response.status_code == 200:
                payload = response.json()
                data = payload.get("data") or {}
                return {
                    int(match_id): data.get(f"m{index}")
                    for index, match_id in enumerate(match_ids)
                }
            if response.status_code not in {429, 500, 502, 503, 504}:
                print(f"\n    Batch HTTP {response.status_code}; not retrying.", end="", flush=True)
                return {int(match_id): None for match_id in match_ids}
        except Exception as exc:
            print(f"\n    Batch error: {exc}.", end="", flush=True)

        if attempt < MAX_RETRIES:
            print(f" retrying batch in {backoff:.0f}s...", end="", flush=True)
            time.sleep(backoff)
            backoff *= 2.0
    return {int(match_id): None for match_id in match_ids}


def slim_match_payload(match_data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not match_data or not match_data.get("players"):
        return None
    start_time = match_data.get("startDateTime")
    return {
        "match_id": int(match_data["id"]),
        "duration": match_data.get("durationSeconds"),
        "didRadiantWin": match_data.get("didRadiantWin"),
        "start_time": start_time,
        "date": datetime.utcfromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S") if start_time else None,
        "gameMode": match_data.get("gameMode"),
        "bracket": match_data.get("bracket"),
        "averageRank": match_data.get("averageRank"),
        "gameVersionId": match_data.get("gameVersionId"),
        "topLaneOutcome": match_data.get("topLaneOutcome"),
        "midLaneOutcome": match_data.get("midLaneOutcome"),
        "bottomLaneOutcome": match_data.get("bottomLaneOutcome"),
        "players": [
            {
                "heroId": player.get("heroId"),
                "isRadiant": player.get("isRadiant"),
                "isVictory": player.get("isVictory"),
                "lane": player.get("lane"),
                "role": player.get("role"),
                "roleBasic": player.get("roleBasic"),
                "position": player.get("position"),
                "playerSlot": player.get("playerSlot"),
            }
            for player in match_data.get("players", [])
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull STRATZ observed player positions for Project 2.")
    parser.add_argument("--public-matches", type=Path, default=DEFAULT_PUBLIC_MATCHES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--query-file", type=Path, default=DEFAULT_QUERY_PATH)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--sample", choices=["recent", "random"], default="recent")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rate-limit-delay", type=float, default=RATE_LIMIT_DELAY)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--summary-path",
        type=Path,
        default=None,
        help="Optional JSON summary path. Defaults to <output-dir>.summary.json.",
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    if not STRATZ_TOKEN:
        raise RuntimeError("STRATZ_API_TOKEN not found in environment/.env")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    public_matches = load_public_matches(args.public_matches)
    existing_ids = existing_match_ids(args.output_dir)
    if args.check_only:
        print(
            json.dumps(
                {
                    "public_matches": int(len(public_matches)),
                    "already_fetched": int(len(existing_ids)),
                    "output_dir": str(args.output_dir),
                },
                indent=2,
            )
        )
        return

    match_ids = choose_match_ids(
        public_matches,
        existing_ids=existing_ids,
        limit=args.limit,
        sample=args.sample,
        seed=args.seed,
    )
    query = args.query_file.read_text(encoding="utf-8")
    scraper = create_scraper()
    fetched = 0
    failed: list[int] = []
    batch_size = max(1, int(args.batch_size))
    if batch_size == 1:
        for index, match_id in enumerate(match_ids, start=1):
            print(f"[{index}/{len(match_ids)}] {match_id}...", end=" ", flush=True)
            payload = slim_match_payload(api_call_with_backoff(scraper, query, match_id))
            if payload is None:
                failed.append(match_id)
                print("FAILED")
            else:
                (args.output_dir / f"{match_id}.json").write_text(json.dumps(payload), encoding="utf-8")
                fetched += 1
                observed = sum(1 for player in payload["players"] if player.get("position"))
                print(f"OK ({observed}/10 positions)")
            if index < len(match_ids):
                time.sleep(max(0.0, args.rate_limit_delay))
    else:
        for start_index in range(0, len(match_ids), batch_size):
            batch = match_ids[start_index : start_index + batch_size]
            end_index = start_index + len(batch)
            print(f"[{start_index + 1}-{end_index}/{len(match_ids)}] batch...", end=" ", flush=True)
            results = batched_api_call_with_backoff(scraper, batch)
            observed_counts: list[int] = []
            batch_failed: list[int] = []
            for match_id in batch:
                payload = slim_match_payload(results.get(int(match_id)))
                if payload is None:
                    failed.append(int(match_id))
                    batch_failed.append(int(match_id))
                    continue
                (args.output_dir / f"{match_id}.json").write_text(json.dumps(payload), encoding="utf-8")
                fetched += 1
                observed_counts.append(sum(1 for player in payload["players"] if player.get("position")))
            print(f"OK {len(observed_counts)}/{len(batch)} fetched; positions={observed_counts}")
            if batch_failed:
                print(f"    failed: {batch_failed[:10]}{'...' if len(batch_failed) > 10 else ''}")
            if end_index < len(match_ids):
                time.sleep(max(0.0, args.rate_limit_delay))

    summary = {
        "public_matches": int(len(public_matches)),
        "requested": int(len(match_ids)),
        "fetched": int(fetched),
        "failed": failed,
        "output_dir": str(args.output_dir),
        "batch_size": int(batch_size),
        "rate_limit_delay": float(args.rate_limit_delay),
        "total_payloads_in_output_dir": int(len(existing_match_ids(args.output_dir))),
    }
    summary_path = args.summary_path or args.output_dir.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
