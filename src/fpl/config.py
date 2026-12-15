"""Paths, identifiers and time handling for the FPL engine."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    from .private_config import ENTRY_ID, LEAGUE_ID
except ImportError:
    ENTRY_ID = None
    LEAGUE_ID = None

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"

for _d in (DATA, RAW, CACHE):
    _d.mkdir(parents=True, exist_ok=True)

# --- identity -------------------------------------------------------------
# Keep account-specific identifiers in the ignored private_config module.
SEASON = "2026-27"

# Seasons available in the vaastav archive with per-gameweek granularity.
ARCHIVE_SEASONS = [
    "2016-17", "2017-18", "2018-19", "2019-20", "2020-21",
    "2021-22", "2022-23", "2023-24", "2024-25", "2025-26",
]
# Expected-goals stats (xG/xA/xGC) only exist from this season onward.
FIRST_XG_SEASON = "2022-23"
# Defensive contribution was introduced with the 2025/26 scoring change.
FIRST_DC_SEASON = "2025-26"
# Match results need fixtures.csv + teams.csv, which the archive only carries
# from 2019-20. Exponential time decay weights anything older to near zero
# anyway, so the team-strength model loses nothing by starting here.
FIXTURE_SEASONS = [
    "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26",
]

FPL_BASE = "https://fantasy.premierleague.com/api"
ARCHIVE_BASE = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
)

# --- time -----------------------------------------------------------------
EASTERN = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")


def to_eastern(ts: str | datetime) -> datetime:
    """Convert an FPL UTC timestamp to US Eastern.

    Uses zoneinfo rather than a fixed offset so the Nov 1 2026 EDT->EST
    switch (which moves Friday deadlines from 1:30 PM to 12:30 PM) is
    handled automatically.
    """
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts.astimezone(EASTERN)


def fmt_eastern(ts: str | datetime | None) -> str:
    if ts is None:
        return "-"
    dt = to_eastern(ts)
    return dt.strftime("%a %b %-d, %-I:%M %p %Z")
