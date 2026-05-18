"""
Test Script for Turbo Meta Picker
=================================
End-to-end contract test for the deployed AWS EC2 Turbo Meta Picker app.

Default target:
  http://35.153.132.53:8000

Run from the repository root:
  uv run python test_project.py
"""

from __future__ import annotations

import os
import sys

import requests


LIVE_BASE_URL = "http://35.153.132.53:8000"
EXPECTED_MODEL_NAME = "turbo_meta_picker_v1"
MIN_EXPECTED_MATCHES = 2_000_000
EXPECTED_HERO_COUNT = 127

BASE_URL = os.environ.get("TURBO_META_BASE_URL", LIVE_BASE_URL).rstrip("/")

SAMPLE_RECOMMEND_REQUEST = {
    "rank_band": "legend_ancient",
    "lane_style": "mid",
    "ally_heroes": [20, 53],
    "excluded_heroes": [76],
    "top_k": 5,
}


def fail(message: str, details: object | None = None) -> int:
    print(f"FAIL: {message}")
    if details is not None:
        print(details)
    return 1


def validate_health(payload: dict) -> int:
    if payload.get("status") != "ok":
        return fail("/health did not report status=ok", payload)
    if payload.get("model_name") != EXPECTED_MODEL_NAME:
        return fail(
            f"/health model_name was not {EXPECTED_MODEL_NAME!r}",
            payload.get("model_name"),
        )
    if payload.get("hero_count") != EXPECTED_HERO_COUNT:
        return fail(
            f"/health hero_count was not {EXPECTED_HERO_COUNT}",
            payload.get("hero_count"),
        )

    data_window = payload.get("data_window") or {}
    matches = data_window.get("matches", 0)
    if matches < MIN_EXPECTED_MATCHES:
        return fail(
            f"/health reported too few matches: expected at least {MIN_EXPECTED_MATCHES}",
            data_window,
        )
    source = data_window.get("source", "")
    if "workspace.turbo_meta_picker" not in source:
        return fail("/health data source does not match the Databricks project source", source)
    return 0


def validate_recommendations(payload: dict) -> int:
    if payload.get("model_name") != EXPECTED_MODEL_NAME:
        return fail(
            f"/api/recommend model_name was not {EXPECTED_MODEL_NAME!r}",
            payload.get("model_name"),
        )

    request = payload.get("request") or {}
    if request.get("rank_band") != SAMPLE_RECOMMEND_REQUEST["rank_band"]:
        return fail("response request rank_band did not echo the project sample request", request)
    if request.get("lane_style") != "position_2":
        return fail("response did not normalize mid to position_2", request)
    if request.get("sort_metric") != "team_comp_score":
        return fail("team-aware request did not sort by team_comp_score", request)

    team_comp = payload.get("team_comp") or {}
    if team_comp.get("team_comp_hero_count") != len(SAMPLE_RECOMMEND_REQUEST["ally_heroes"]):
        return fail("team_comp summary did not include the selected ally heroes", team_comp)

    recommendations = payload.get("recommendations") or []
    if len(recommendations) < SAMPLE_RECOMMEND_REQUEST["top_k"]:
        return fail("not enough recommendations returned", payload)

    forbidden_heroes = set(SAMPLE_RECOMMEND_REQUEST["ally_heroes"])
    forbidden_heroes.update(SAMPLE_RECOMMEND_REQUEST["excluded_heroes"])
    for rec in recommendations:
        hero_id = rec.get("hero_id")
        if hero_id in forbidden_heroes:
            return fail("recommendation included an ally or excluded hero", rec)
        for field in (
            "hero_name",
            "score",
            "estimated_win_rate",
            "matches",
            "confidence",
            "team_comp_score",
        ):
            if field not in rec:
                return fail(f"recommendation missing required field {field!r}", rec)
    return 0


def main() -> int:
    try:
        print(f"Testing Turbo Meta Picker at {BASE_URL}")

        health = requests.get(f"{BASE_URL}/health", timeout=30)
        if health.status_code != 200:
            return fail(f"/health returned status {health.status_code}", health.text)

        health_payload = health.json()
        health_error = validate_health(health_payload)
        if health_error:
            return health_error

        data_window = health_payload["data_window"]
        print(
            "Health OK: "
            f"model={health_payload['model_name']}, "
            f"heroes={health_payload['hero_count']}, "
            f"matches={data_window['matches']}"
        )

        response = requests.post(
            f"{BASE_URL}/api/recommend",
            json=SAMPLE_RECOMMEND_REQUEST,
            timeout=30,
        )
        if response.status_code != 200:
            return fail(f"/api/recommend returned status {response.status_code}", response.text)

        result = response.json()
        recommendation_error = validate_recommendations(result)
        if recommendation_error:
            return recommendation_error

        recommendations = result["recommendations"]

        print("\nTop recommendations:")
        for rec in recommendations[:3]:
            print(
                f"- {rec['hero_name']}: score={rec['score']:.3f}, "
                f"team_comp_score={rec['team_comp_score']:.3f}, "
                f"est_win_rate={rec['estimated_win_rate']:.3f}, "
                f"matches={rec['matches']}"
            )
        print("\nPASS: live AWS EC2 app returned healthy project metadata and recommendations")
        return 0
    except requests.RequestException as exc:
        return fail(f"request error: {exc}")


if __name__ == "__main__":
    sys.exit(main())
