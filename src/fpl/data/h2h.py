"""How each player has done against each opponent.

Shown as context, never fed to the projections: `scripts_test_h2h.py` finds
that a good record against a club does not predict the next meeting once the
player's own level and the opponent's strength are accounted for (D24).
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..config import FIXTURE_SEASONS, SEASON
from .history import load_teams
from .scoring import FWD, MID
from .store import query


@dataclass(frozen=True)
class Record:
    apps: int
    goals: int
    assists: int
    avg: float

    def text(self, et: int) -> str:
        """Goals and assists for attackers, average points for everyone."""
        avg = f"{self.avg:.1f} avg"
        if et in (MID, FWD):
            return f"{self.goals}G {self.assists}A in {self.apps}, {avg}"
        return f"{avg} in {self.apps}"


def appearances(boot: dict) -> pd.DataFrame:
    """Every appearance since 2019-20, with the opponent's stable club code.

    The archive has no team list before 2019-20, so older opponents cannot be
    identified and are left out.
    """
    seasons = ", ".join(f"'{s}'" for s in [*FIXTURE_SEASONS, SEASON])
    df = query(
        "SELECT season, code, et, opponent_team, was_home, kickoff_time, minutes, "
        "goals_scored AS goals, assists, total_points AS pts FROM player_gw "
        f"WHERE season IN ({seasons}) AND minutes > 0 AND code IS NOT NULL"
    )
    code = {(SEASON, t["id"]): t["code"] for t in boot["teams"]}
    for s in FIXTURE_SEASONS:
        t = load_teams(s)
        code.update({(s, i): c for i, c in zip(t["id"], t["code"])})
    df["opp"] = [code[s, int(o)] for s, o in zip(df["season"], df["opponent_team"])]
    return df


def records(apps: pd.DataFrame) -> dict[tuple[int, int], Record]:
    """{(player code, opponent code): Record}"""
    g = apps.groupby(["code", "opp"]).agg(
        n=("pts", "size"), goals=("goals", "sum"), assists=("assists", "sum"),
        avg=("pts", "mean"))
    return {(int(c), int(o)): Record(int(r.n), int(r.goals), int(r.assists), float(r.avg))
            for (c, o), r in zip(g.index, g.itertuples())}
