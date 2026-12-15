"""FPL scoring engine.

Points are a deterministic function of countable match events, so we compute
them explicitly rather than treating "total_points" as an opaque target. The
engine is validated by exact reproduction of historical totals: any mismatch
means a rule we have not yet derived.

Scoring rules change between seasons (2026/27 raised goalkeeper goals to 10
and 2025/26 introduced Defensive Contribution), so rules are season-scoped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

GKP, DEF, MID, FWD = 1, 2, 3, 4
POS_NAME = {GKP: "GKP", DEF: "DEF", MID: "MID", FWD: "FWD"}


@dataclass(frozen=True)
class Rules:
    """A season's scoring table."""

    goals: dict[int, int]
    clean_sheets: dict[int, int]
    assists: int = 3
    long_play: int = 2
    short_play: int = 1
    saves_per_point: int = 3
    penalties_saved: int = 5
    penalties_missed: int = -2
    yellow_cards: int = -1
    red_cards: int = -3
    own_goals: int = -2
    goals_conceded_per: int = 2  # -1 point per N conceded, GKP/DEF only
    # Defensive Contribution: {element_type: (threshold, points)}. Empty
    # before 2025/26, when the rule did not exist.
    defensive_contribution: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Which raw stats feed the DC count, by position.
    dc_components: dict[int, tuple[str, ...]] = field(default_factory=dict)


# Components verified empirically against live 2026/27 data: defenders count
# tackles + clearances/blocks/interceptions; midfielders and forwards also
# count recoveries. (Gabriel DEF: 0 tackles + 4 CBI = DC 4, recoveries
# excluded. Cherki MID: 0 + 0 + 3 recoveries = DC 3.)
DC_COMPONENTS = {
    DEF: ("tackles", "clearances_blocks_interceptions"),
    MID: ("tackles", "clearances_blocks_interceptions", "recoveries"),
    FWD: ("tackles", "clearances_blocks_interceptions", "recoveries"),
}

# Thresholds DERIVED from the 2025-26 archive by residual decomposition
# (see derive_dc_thresholds). Perfect separation over 11,498 player-gameweeks
# with zero violations: defenders need 10+, midfielders and forwards 12+.
# Forwards cleared it only 9 times in 1,434 appearances all season.
DC_THRESHOLDS = {DEF: (10, 2), MID: (12, 2), FWD: (12, 2)}

_CLASSIC_GOALS = {GKP: 6, DEF: 6, MID: 5, FWD: 4}
_CLEAN_SHEETS = {GKP: 4, DEF: 4, MID: 1, FWD: 0}


def rules_for(season: str, dc_thresholds: dict[int, tuple[int, int]] | None = None) -> Rules:
    """Scoring rules in force for a given season."""
    if season >= "2026-27":
        goals = {GKP: 10, DEF: 6, MID: 5, FWD: 4}
    else:
        goals = dict(_CLASSIC_GOALS)

    if season >= "2025-26":
        dc = dict(dc_thresholds or DC_THRESHOLDS)
        comps = dict(DC_COMPONENTS)
    else:
        dc, comps = {}, {}

    return Rules(
        goals=goals,
        clean_sheets=dict(_CLEAN_SHEETS),
        defensive_contribution=dc,
        dc_components=comps,
    )


def rules_from_bootstrap(boot: dict, dc_thresholds=None) -> Rules:
    """Build rules from the live API's own scoring table, so the current
    season is read from source rather than hardcoded."""
    s = boot["game_config"]["scoring"]
    name_to_et = {"GKP": GKP, "DEF": DEF, "MID": MID, "FWD": FWD}
    goals = {name_to_et[k]: v for k, v in s["goals_scored"].items()}
    cs = {name_to_et[k]: v for k, v in s["clean_sheets"].items()}
    dc_pts = {name_to_et[k]: v for k, v in s["defensive_contribution"].items()}
    thr = dc_thresholds or DC_THRESHOLDS
    dc = {et: (thr[et][0], p) for et, p in dc_pts.items() if p > 0 and et in thr}
    return Rules(
        goals=goals,
        clean_sheets=cs,
        assists=s["assists"],
        long_play=s["long_play"],
        short_play=s["short_play"],
        penalties_saved=s["penalties_saved"],
        penalties_missed=s["penalties_missed"],
        yellow_cards=s["yellow_cards"],
        red_cards=s["red_cards"],
        own_goals=s["own_goals"],
        defensive_contribution=dc,
        dc_components=dict(DC_COMPONENTS),
    )


def dc_count(row: dict, element_type: int, rules: Rules) -> int:
    """The raw Defensive Contribution count for a player-gameweek."""
    comps = rules.dc_components.get(element_type)
    if not comps:
        return 0
    return sum(int(row.get(c) or 0) for c in comps)


def points_breakdown(row: dict, element_type: int, rules: Rules, *,
                     include_dc: bool = True) -> dict[str, int]:
    """FPL points for one player-gameweek, split by where they came from.

    `points` is the sum of these, so the exact-reproduction check on
    historical totals validates the breakdown too.
    """
    g = lambda k: int(row.get(k) or 0)
    out = dict.fromkeys(BREAKDOWN_KEYS, 0)
    minutes = g("minutes")
    if minutes <= 0:
        # A player who does not appear scores nothing, though FPL still
        # applies red cards carried into the match in rare cases.
        return out

    out["appearance"] = rules.long_play if minutes >= 60 else rules.short_play
    out["goals"] = g("goals_scored") * rules.goals[element_type]
    out["assists"] = g("assists") * rules.assists

    if minutes >= 60:
        out["clean_sheets"] = g("clean_sheets") * rules.clean_sheets[element_type]

    if element_type in (GKP, DEF):
        out["conceded"] = -(g("goals_conceded") // rules.goals_conceded_per)

    if element_type == GKP:
        out["saves"] = (g("saves") // rules.saves_per_point
                        + g("penalties_saved") * rules.penalties_saved)

    out["bonus"] = g("bonus")
    out["discipline"] = (g("yellow_cards") * rules.yellow_cards
                         + g("red_cards") * rules.red_cards
                         + g("own_goals") * rules.own_goals
                         + g("penalties_missed") * rules.penalties_missed)

    if include_dc and element_type in rules.defensive_contribution:
        threshold, pts = rules.defensive_contribution[element_type]
        if dc_count(row, element_type, rules) >= threshold:
            out["defensive_contribution"] = pts
    return out


BREAKDOWN_KEYS = ("appearance", "goals", "assists", "clean_sheets", "conceded",
                  "saves", "bonus", "discipline", "defensive_contribution")


def points(row: dict, element_type: int, rules: Rules, *, include_dc: bool = True) -> int:
    """Total FPL points for one player-gameweek from raw match stats."""
    return sum(points_breakdown(row, element_type, rules, include_dc=include_dc).values())


def derive_dc_thresholds(df, *, season: str = "2025-26") -> dict[int, tuple[int, int]]:
    """Recover the Defensive Contribution thresholds from observed data.

    Reconstructs every non-DC scoring component and reads the residual: rows
    where the residual is the DC award must have a DC count at or above the
    threshold, and rows where it is zero must be below. Raises if the two
    groups are not perfectly separable, which would mean our understanding of
    some other rule is wrong.
    """
    rules = rules_for(season, dc_thresholds={DEF: (0, 2), MID: (0, 2), FWD: (0, 2)})
    out: dict[int, tuple[int, int]] = {}
    for et in (DEF, MID, FWD):
        sub = [r for r in df if r["et"] == et and int(r["minutes"] or 0) > 0]
        awarded, missed = [], []
        for r in sub:
            resid = r["total_points"] - points(r, et, rules, include_dc=False)
            (awarded if resid else missed).append(dc_count(r, et, rules))
        if not awarded:
            raise ValueError(f"no DC awards observed for {POS_NAME[et]}")
        thr = min(awarded)
        if max(missed) >= thr:
            raise ValueError(
                f"{POS_NAME[et]}: DC groups not separable "
                f"(unawarded max {max(missed)} >= threshold {thr})"
            )
        out[et] = (thr, 2)
    return out
