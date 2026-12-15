"""Client for the public Fantasy Premier League API.

Read-only. No credentials are ever stored or sent: every endpoint used here
is public. Responses are cached on disk with a TTL so repeated runs during a
single deadline window do not hammer the API.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import requests

from ..config import CACHE, ENTRY_ID, FPL_BASE, LEAGUE_ID
from ..config import SEASON as SEASON_CURRENT

HEADERS = {"User-Agent": "Mozilla/5.0 (fpl-edge research client)"}
DEFAULT_TTL = 3600.0  # seconds


def _cache_path(key: str) -> Path:
    return CACHE / f"{key.replace('/', '_')}.json"


def get(endpoint: str, *, ttl: float = DEFAULT_TTL, force: bool = False) -> Any:
    """GET an FPL endpoint, using the disk cache when it is still fresh."""
    key = endpoint.strip("/")
    path = _cache_path(key.replace("?", "_").replace("=", "-"))
    if not force and path.exists() and (time.time() - path.stat().st_mtime) < ttl:
        return json.loads(path.read_text())

    # FPL wants a trailing slash on path endpoints, but not after a query
    # string -- appending one there returns 404.
    url = f"{FPL_BASE}/{key}" if "?" in key else f"{FPL_BASE}/{key}/"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    path.write_text(json.dumps(data))
    return data


# --- endpoints ------------------------------------------------------------
def bootstrap(**kw) -> dict:
    """Players, teams, gameweeks, scoring rules and chip definitions."""
    return get("bootstrap-static", **kw)


def fixtures(event: int | None = None, **kw) -> list[dict]:
    ep = "fixtures" if event is None else f"fixtures?event={event}"
    return get(ep, **kw)


def element_summary(element_id: int, **kw) -> dict:
    """Per-gameweek history, prior-season totals and upcoming fixtures."""
    return get(f"element-summary/{element_id}", **kw)


def entry(entry_id: int = ENTRY_ID, **kw) -> dict:
    return get(f"entry/{entry_id}", **kw)


def entry_history(entry_id: int = ENTRY_ID, **kw) -> dict:
    return get(f"entry/{entry_id}/history", **kw)


def entry_picks(event: int, entry_id: int = ENTRY_ID, **kw) -> dict:
    return get(f"entry/{entry_id}/event/{event}/picks", **kw)


def entry_transfers(entry_id: int = ENTRY_ID, **kw) -> list[dict]:
    return get(f"entry/{entry_id}/transfers", **kw)


def league_standings(league_id: int = LEAGUE_ID, **kw) -> dict:
    return get(f"leagues-classic/{league_id}/standings", **kw)


# --- convenience ----------------------------------------------------------
def current_event(boot: dict | None = None) -> int:
    boot = boot or bootstrap()
    cur = [e for e in boot["events"] if e["is_current"]]
    if cur:
        return cur[0]["id"]
    nxt = [e for e in boot["events"] if e["is_next"]]
    return nxt[0]["id"] if nxt else 1


def next_event(boot: dict | None = None) -> dict | None:
    boot = boot or bootstrap()
    nxt = [e for e in boot["events"] if e["is_next"]]
    return nxt[0] if nxt else None


def all_element_summaries(element_ids: list[int], *, ttl: float = 1800.0,
                          progress: bool = False) -> dict[int, dict]:
    """Per-gameweek history for every player in the current season.

    There is no bulk endpoint, so this is one request per player. Responses
    are cached, so the cost is paid once per deadline window.
    """
    out = {}
    for i, pid in enumerate(element_ids):
        out[pid] = element_summary(pid, ttl=ttl)
        if progress and i % 100 == 0:
            print(f"  fetched {i}/{len(element_ids)}", flush=True)
    return out


def current_season_rows(boot: dict | None = None, *, ttl: float = 1800.0,
                        progress: bool = False):
    """Live season player-gameweek rows, shaped like the archive.

    Without this the models only see last season's data, which at GW3 means
    projecting a player's *old* club and role -- catastrophic for anyone who
    transferred or changed status over the summer.
    """
    import pandas as pd

    boot = boot or bootstrap()
    meta = {e["id"]: e for e in boot["elements"]}
    team_code = {t["id"]: t["code"] for t in boot["teams"]}
    summaries = all_element_summaries(list(meta), ttl=ttl, progress=progress)

    # A fixture that has not been played yet still appears in a player's
    # history with minutes=0, which is indistinguishable from being dropped.
    # Including those rows would tell the minutes model that every player in
    # the current, in-progress gameweek had been benched.
    played = {
        f["id"]: f for f in fixtures(ttl=ttl)
        if f.get("finished") or f.get("finished_provisional")
    }

    rows = []
    for pid, s in summaries.items():
        e = meta[pid]
        for h in s.get("history", []):
            if h["fixture"] not in played:
                continue
            rows.append({
                "season": SEASON_CURRENT,
                "gw": h["round"],
                "element": pid,
                "code": e["code"],
                "name": e["web_name"],
                "et": e["element_type"],
                # The club he played for in *that* fixture, not his current
                # one: a player sold mid-season keeps his old matches with
                # his old club.
                "team": team_code[played[h["fixture"]]["team_h" if h["was_home"]
                                                       else "team_a"]],
                "opponent_team": h["opponent_team"],
                "was_home": h["was_home"],
                "kickoff_time": h["kickoff_time"],
                "fixture": h["fixture"],
                "minutes": h["minutes"],
                "starts": h.get("starts", 0),
                "goals_scored": h["goals_scored"],
                "assists": h["assists"],
                "clean_sheets": h["clean_sheets"],
                "goals_conceded": h["goals_conceded"],
                "own_goals": h["own_goals"],
                "penalties_saved": h["penalties_saved"],
                "penalties_missed": h["penalties_missed"],
                "yellow_cards": h["yellow_cards"],
                "red_cards": h["red_cards"],
                "saves": h["saves"],
                "bonus": h["bonus"],
                "bps": h["bps"],
                "influence": h["influence"],
                "creativity": h["creativity"],
                "threat": h["threat"],
                "expected_goals": h.get("expected_goals"),
                "expected_assists": h.get("expected_assists"),
                "expected_goal_involvements": h.get("expected_goal_involvements"),
                "expected_goals_conceded": h.get("expected_goals_conceded"),
                "tackles": h.get("tackles"),
                "clearances_blocks_interceptions": h.get("clearances_blocks_interceptions"),
                "recoveries": h.get("recoveries"),
                "defensive_contribution": h.get("defensive_contribution"),
                "total_points": h["total_points"],
                "value": h["value"],
                "selected": h["selected"],
                "transfers_in": h["transfers_in"],
                "transfers_out": h["transfers_out"],
            })
    return pd.DataFrame(rows)
