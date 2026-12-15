"""The scoring engine is the foundation: if it is wrong, everything is."""
import pytest

from fpl.data import scoring as S
from fpl.data.history import load_season


def test_appearance_points():
    r = {"minutes": 59}
    assert S.points(r, S.MID, S.rules_for("2025-26")) == 1
    assert S.points({"minutes": 60}, S.MID, S.rules_for("2025-26")) == 2
    assert S.points({"minutes": 0}, S.MID, S.rules_for("2025-26")) == 0


def test_goal_values_differ_by_season():
    """2026/27 raised goalkeeper goals from 6 to 10."""
    r = {"minutes": 90, "goals_scored": 1}
    assert S.points(r, S.GKP, S.rules_for("2025-26")) == 2 + 6
    assert S.points(r, S.GKP, S.rules_for("2026-27")) == 2 + 10
    # Outfield values are unchanged.
    assert S.points(r, S.FWD, S.rules_for("2026-27")) == 2 + 4
    assert S.points(r, S.DEF, S.rules_for("2026-27")) == 2 + 6
    # A defender who also keeps a clean sheet collects both.
    scored_and_clean = {"minutes": 90, "goals_scored": 1, "clean_sheets": 1}
    assert S.points(scored_and_clean, S.DEF, S.rules_for("2026-27")) == 2 + 6 + 4


def test_clean_sheet_requires_60_minutes():
    rules = S.rules_for("2025-26")
    assert S.points({"minutes": 90, "clean_sheets": 1}, S.DEF, rules) == 2 + 4
    assert S.points({"minutes": 45, "clean_sheets": 1}, S.DEF, rules) == 1


def test_goals_conceded_is_per_two():
    rules = S.rules_for("2025-26")
    assert S.points({"minutes": 90, "goals_conceded": 3}, S.DEF, rules) == 2 - 1
    assert S.points({"minutes": 90, "goals_conceded": 4}, S.DEF, rules) == 2 - 2
    # Midfielders and forwards are unaffected.
    assert S.points({"minutes": 90, "goals_conceded": 4}, S.MID, rules) == 2


def test_dc_is_a_threshold_not_a_rate():
    """Defensive Contribution is a step function, not points per action."""
    rules = S.rules_for("2025-26")
    below = {"minutes": 90, "tackles": 5, "clearances_blocks_interceptions": 4}
    at = {"minutes": 90, "tackles": 6, "clearances_blocks_interceptions": 4}
    way_over = {"minutes": 90, "tackles": 15, "clearances_blocks_interceptions": 8}
    assert S.points(below, S.DEF, rules) == 2
    assert S.points(at, S.DEF, rules) == 4
    assert S.points(way_over, S.DEF, rules) == 4  # capped: still just +2


def test_dc_components_differ_by_position():
    """Defenders exclude recoveries; midfielders and forwards include them."""
    rules = S.rules_for("2025-26")
    row = {"tackles": 2, "clearances_blocks_interceptions": 3, "recoveries": 7}
    assert S.dc_count(row, S.DEF, rules) == 5
    assert S.dc_count(row, S.MID, rules) == 12
    assert S.dc_count(row, S.GKP, rules) == 0


def test_dc_did_not_exist_before_2025_26():
    rules = S.rules_for("2024-25")
    row = {"minutes": 90, "tackles": 20, "clearances_blocks_interceptions": 20}
    assert S.points(row, S.DEF, rules) == 2


@pytest.mark.parametrize("season", ["2022-23", "2024-25", "2025-26"])
def test_engine_reproduces_history_exactly(season):
    """Zero tolerance: any mismatch means a rule we have not derived."""
    df = load_season(season)
    df = df[(df["minutes"] > 0) & df["et"].notna()]
    rules = S.rules_for(season)
    recs = df.to_dict("records")
    bad = [r for r in recs if r["total_points"] != S.points(r, int(r["et"]), rules)]
    assert not bad, f"{season}: {len(bad)}/{len(recs)} mismatches"


def test_dc_thresholds_are_derivable_from_data():
    """Re-derive the thresholds rather than trusting the constant."""
    df = load_season("2025-26")
    df = df[(df["minutes"] > 0) & df["et"].notna()].copy()
    df["et"] = df["et"].astype(int)
    derived = S.derive_dc_thresholds(df.to_dict("records"))
    assert derived == S.DC_THRESHOLDS
    assert derived[S.DEF][0] == 10
    assert derived[S.MID][0] == 12


def test_selling_price_applies_the_sell_on_fee():
    """You keep only half of a price rise, rounded down to 0.1m."""
    from fpl.squad import selling_price
    assert selling_price(75, 76) == 75      # +0.1 rise -> keep nothing
    assert selling_price(75, 77) == 76      # +0.2 rise -> keep 0.1
    assert selling_price(75, 79) == 77      # +0.4 rise -> keep 0.2
    assert selling_price(75, 73) == 73      # falls are taken in full
    assert selling_price(75, 75) == 75


def test_breakdown_attributes_every_point_to_one_source():
    """A goalkeeper with a bit of everything: each source lands in its bucket."""
    rules = S.rules_for("2026-27")
    r = {"minutes": 90, "goals_scored": 1, "assists": 1, "clean_sheets": 0,
         "goals_conceded": 3, "saves": 7, "penalties_saved": 1, "bonus": 3,
         "yellow_cards": 1}
    b = S.points_breakdown(r, S.GKP, rules)
    assert b["appearance"] == 2
    assert b["goals"] == 10
    assert b["assists"] == 3
    assert b["conceded"] == -1
    assert b["saves"] == 7 // 3 + 5
    assert b["bonus"] == 3
    assert b["discipline"] == -1
    assert sum(b.values()) == S.points(r, S.GKP, rules)
    assert set(b) == set(S.BREAKDOWN_KEYS)
