"""Canonical local data store: Parquet on disk, queried through DuckDB.

One row per (season, gameweek, player). No server to run and no schema
migrations: the Parquet files are the source of truth and DuckDB reads them
directly.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from ..config import ARCHIVE_SEASONS, DATA, SEASON
from . import scoring as S
from .history import load_player_codes, load_season, manifest

PARQUET_DIR = DATA / "parquet"
PARQUET_DIR.mkdir(parents=True, exist_ok=True)

KEEP = [
    "season", "gw", "element", "code", "name", "et", "team", "opponent_team",
    "was_home", "kickoff_time", "fixture", "minutes", "starts",
    "goals_scored", "assists", "clean_sheets", "goals_conceded", "own_goals",
    "penalties_saved", "penalties_missed", "yellow_cards", "red_cards",
    "saves", "bonus", "bps", "influence", "creativity", "threat",
    "expected_goals", "expected_assists", "expected_goal_involvements",
    "expected_goals_conceded", "tackles", "clearances_blocks_interceptions",
    "recoveries", "defensive_contribution", "total_points", "value",
    "selected", "transfers_in", "transfers_out",
]


def connect() -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB with views over the Parquet files.

    The views are created on every connection from the current location of
    PARQUET_DIR, rather than persisted in a database file, so moving or
    cloning the project never leaves them pointing at a stale absolute path.
    """
    con = duckdb.connect()
    con.execute(
        f"CREATE VIEW player_gw AS "
        f"SELECT * FROM read_parquet('{PARQUET_DIR}/2*.parquet', union_by_name=true)"
    )
    con.execute(
        f"CREATE VIEW manifest AS "
        f"SELECT * FROM read_parquet('{PARQUET_DIR}/_manifest.parquet')"
    )
    return con


def build(seasons: list[str] | None = None, *, validate: bool = True,
          include_live: bool = True) -> pd.DataFrame:
    """Ingest archive seasons into Parquet, validating the scoring engine."""
    seasons = seasons or ARCHIVE_SEASONS
    manis = []
    for season in seasons:
        df = load_season(season)
        m = manifest(df, season)

        if validate:
            m |= _validate(df, season)

        # Element ids are re-assigned every season, so attach FPL's stable
        # player `code` -- the only safe key for joining across seasons.
        codes = load_player_codes(season)
        df = df.merge(codes[["element", "code"]], on="element", how="left")
        m["code_coverage"] = float(df["code"].notna().mean())

        for col in KEEP:
            if col not in df.columns:
                df[col] = pd.NA
        out = df[KEEP].copy()
        out.to_parquet(PARQUET_DIR / f"{season}.parquet", index=False)
        manis.append(m)

    _write_manifest(manis)
    if include_live:
        refresh_live()
    return _read_manifest()


def refresh_live(*, validate: bool = True) -> dict | None:
    """Re-ingest the season in progress from the live API.

    The archive is static, but this season changes every gameweek, so it is
    refreshed on every sync. At GW3 the live API is the only source that
    knows a player's *current* club and role, which is exactly what matters
    most for the next deadline.
    """
    from . import fpl_api

    live = fpl_api.current_season_rows()
    if live.empty:
        return None
    for col in KEEP:
        if col not in live.columns:
            live[col] = pd.NA
    live[KEEP].to_parquet(PARQUET_DIR / f"{SEASON}.parquet", index=False)
    m = {"season": SEASON, "rows": len(live),
         "gameweeks": int(live["gw"].nunique()),
         "has_position": True, "has_xg": True, "has_dc": True,
         "code_coverage": 1.0}
    if validate:
        m |= _validate(live, SEASON)
    _write_manifest([m])
    return m


def live_gameweeks() -> int:
    """Latest gameweek present in the stored live-season data (0 if none)."""
    path = PARQUET_DIR / f"{SEASON}.parquet"
    if not path.exists():
        return 0
    gw = pd.read_parquet(path, columns=["gw"])["gw"]
    return int(gw.max()) if not gw.empty else 0


def _read_manifest() -> pd.DataFrame:
    path = PARQUET_DIR / "_manifest.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()


def _write_manifest(rows: list[dict]) -> None:
    """Upsert manifest rows by season, keeping seasons not being rewritten."""
    new = pd.DataFrame(rows)
    old = _read_manifest()
    if not old.empty:
        old = old[~old["season"].isin(new["season"])]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values("season").reset_index(drop=True)
    new.to_parquet(PARQUET_DIR / "_manifest.parquet", index=False)


def _validate(df: pd.DataFrame, season: str) -> dict:
    """Assert the scoring engine reproduces this season's points exactly."""
    d = df[(df["minutes"] > 0) & df["et"].notna()]
    if d.empty:
        return {"scored_rows": 0, "scoring_mismatches": 0}
    rules = S.rules_for(season)
    recs = d.to_dict("records")
    bad = sum(
        1 for r in recs if r["total_points"] != S.points(r, int(r["et"]), rules)
    )
    if bad:
        raise ValueError(
            f"{season}: scoring engine failed to reproduce {bad}/{len(recs)} rows. "
            "A scoring rule is missing or wrong -- fix before modelling."
        )
    return {"scored_rows": len(recs), "scoring_mismatches": 0}


def query(sql: str) -> pd.DataFrame:
    con = connect()
    try:
        return con.execute(sql).df()
    finally:
        con.close()
