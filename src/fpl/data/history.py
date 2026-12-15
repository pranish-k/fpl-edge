"""Loader for the multi-season per-gameweek archive.

Source: vaastav/Fantasy-Premier-League, which publishes per-gameweek player
rows back to 2016-17. Feature availability differs by season (expected-goals
stats begin 2022-23, defensive contribution 2025-26), so every load records a
manifest and callers assert on it rather than silently training on nulls.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from ..config import (
    ARCHIVE_BASE,
    ARCHIVE_SEASONS,
    FIRST_DC_SEASON,
    FIRST_XG_SEASON,
    FIXTURE_SEASONS,
    RAW,
)
from .scoring import DEF, FWD, GKP, MID

HEADERS = {"User-Agent": "Mozilla/5.0 (fpl-edge research client)"}
POSITION_MAP = {"GK": GKP, "GKP": GKP, "DEF": DEF, "MID": MID, "FWD": FWD}

XG_COLS = ["expected_goals", "expected_assists", "expected_goal_involvements",
           "expected_goals_conceded"]
DC_COLS = ["tackles", "clearances_blocks_interceptions", "recoveries",
           "defensive_contribution"]


def _download(season: str, name: str) -> Path:
    dest = RAW / season / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = f"{ARCHIVE_BASE}/{season}/{name}"
    resp = requests.get(url, headers=HEADERS, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def load_season(season: str) -> pd.DataFrame:
    """Per-gameweek player rows for one season, normalised."""
    path = _download(season, "gws/merged_gw.csv")
    # Seasons before ~2020 are latin-1 encoded (accented player names).
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise UnicodeDecodeError(f"could not decode {path}")
    df.columns = [c.strip() for c in df.columns]

    if "GW" in df.columns:
        df["gw"] = df["GW"]
    elif "round" in df.columns:
        df["gw"] = df["round"]
    df["season"] = season

    # Position naming drifted across seasons; seasons before 2020-21 omit
    # the column entirely, so backfill element_type from players_raw.csv.
    if "position" in df.columns:
        df["et"] = df["position"].map(POSITION_MAP)
    else:
        raw = pd.read_csv(_download(season, "players_raw.csv"),
                          encoding="latin-1", low_memory=False)
        df["et"] = df["element"].map(dict(zip(raw["id"], raw["element_type"])))
    df["et"] = pd.to_numeric(df["et"], errors="coerce")

    for col in XG_COLS + DC_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    for col in ("minutes", "total_points", "goals_scored", "assists",
                "clean_sheets", "goals_conceded", "saves", "bonus", "bps",
                "yellow_cards", "red_cards", "own_goals", "penalties_saved",
                "penalties_missed", "starts", "value", "selected"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def manifest(df: pd.DataFrame, season: str) -> dict:
    """What this season's data actually supports."""
    has = lambda cols: bool(df[cols].notna().any().any())
    return {
        "season": season,
        "rows": len(df),
        "gameweeks": int(df["gw"].nunique()) if "gw" in df else 0,
        "has_position": bool(df["et"].notna().any()),
        "has_xg": has(XG_COLS) and season >= FIRST_XG_SEASON,
        "has_dc": has(DC_COLS) and season >= FIRST_DC_SEASON,
    }


def load_all(seasons: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load every archive season. Returns (rows, manifest)."""
    seasons = seasons or ARCHIVE_SEASONS
    frames, mani = [], []
    for s in seasons:
        df = load_season(s)
        mani.append(manifest(df, s))
        frames.append(df)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(mani)


def load_teams(season: str) -> pd.DataFrame:
    """Team id -> code/name for a season (ids are re-assigned yearly)."""
    df = pd.read_csv(_download(season, "teams.csv"), encoding="latin-1")
    return df[["id", "code", "name", "short_name"]].copy()


def load_fixtures(season: str) -> pd.DataFrame:
    """Finished matches for a season, keyed by stable team *names*.

    FPL re-numbers team ids every season, so anything spanning seasons must
    join on name rather than id.
    """
    fx = pd.read_csv(_download(season, "fixtures.csv"), encoding="latin-1",
                     usecols=lambda c: c != "stats")
    teams = load_teams(season)
    name = dict(zip(teams["id"], teams["name"]))
    code = dict(zip(teams["id"], teams["code"]))
    fx = fx[fx["finished"] == True].copy()
    # Key on FPL's stable team `code`, not the display name: the archive says
    # "Ipswich" where the live API says "Ipswich Town", and joining on name
    # would wrongly treat them as different clubs.
    fx["home"] = fx["team_h"].map(code)
    fx["away"] = fx["team_a"].map(code)
    fx["home_name"] = fx["team_h"].map(name)
    fx["away_name"] = fx["team_a"].map(name)
    fx["home_goals"] = pd.to_numeric(fx["team_h_score"], errors="coerce")
    fx["away_goals"] = pd.to_numeric(fx["team_a_score"], errors="coerce")
    fx["date"] = pd.to_datetime(fx["kickoff_time"], format="ISO8601", utc=True)
    fx["season"] = season
    fx = fx.dropna(subset=["home", "away", "home_goals", "away_goals", "date"])
    fx["fixture"] = fx["id"]
    return fx[["season", "event", "fixture", "date", "home", "away", "home_name",
               "away_name", "home_goals", "away_goals"]].reset_index(drop=True)


def load_all_fixtures(seasons: list[str] | None = None) -> pd.DataFrame:
    seasons = seasons or FIXTURE_SEASONS
    return pd.concat([load_fixtures(s) for s in seasons], ignore_index=True)


def load_player_codes(season: str) -> pd.DataFrame:
    """Map a season's element ids to FPL's stable player `code`.

    Element ids are re-assigned every season, so joining player history
    across seasons on `element` silently mixes different players together.
    `code` is stable for a player's whole FPL career and is the only safe
    cross-season key.
    """
    raw = pd.read_csv(_download(season, "players_raw.csv"),
                      encoding="latin-1", low_memory=False)
    out = raw[["id", "code", "element_type"]].copy()
    out.columns = ["element", "code", "et_raw"]
    out["season"] = season
    return out


def load_all_player_codes(seasons: list[str] | None = None) -> pd.DataFrame:
    seasons = seasons or ARCHIVE_SEASONS
    return pd.concat([load_player_codes(s) for s in seasons], ignore_index=True)
