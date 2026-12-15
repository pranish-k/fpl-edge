"""Simulator invariants.

These are the checks that catch a simulator which produces plausible-looking
means but wrong correlation structure -- the failure mode that would quietly
break every P(win) calculation downstream.
"""
import numpy as np
import pandas as pd
import pytest

from fpl.data.scoring import DEF, FWD, GKP, MID, rules_for
from fpl.models import simulate as SIM

N = 400


@pytest.fixture(scope="module")
def toy():
    """Two teams, one fixture, a full complement of players."""
    rng = np.random.default_rng(0)
    rows = []
    for team in (1, 2):
        for et, count in ((GKP, 1), (DEF, 4), (MID, 4), (FWD, 2)):
            for _ in range(count):
                rows.append({
                    "code": len(rows) + 1, "et": et, "team": team,
                    "p_none": 0.05, "p_short": 0.10, "p_long": 0.85,
                    "exp_long_minutes": 85.0,
                    "expected_goals_p90": {GKP: 0.0, DEF: 0.05, MID: 0.15, FWD: 0.45}[et],
                    "expected_assists_p90": {GKP: 0.0, DEF: 0.08, MID: 0.18, FWD: 0.15}[et],
                    "defensive_contribution_p90": {GKP: 0.0, DEF: 7.0, MID: 6.0, FWD: 2.0}[et],
                    "saves_p90": 3.0 if et == GKP else 0.0,
                    # Vary BPS so ties are rare: identical rates would make
                    # every match a mass tie and hide real ranking bugs.
                    "bps_p90": 12.0 + len(rows) * 1.7,
                    "yellow_cards_p90": 0.15,
                })
    players = pd.DataFrame(rows)
    fx = pd.DataFrame([{"home": 1, "away": 2}])
    fx["home_goals_sim"] = [rng.integers(0, 4, N)]
    fx["away_goals_sim"] = [rng.integers(0, 4, N)]
    return players, fx


def test_simulator_rejects_mismatched_sim_counts(toy):
    players, fx = toy
    with pytest.raises(ValueError, match="sampled scorelines"):
        SIM.simulate_gameweek(
            SIM.SimInputs(players, fx, rules_for("2026-27")), n_sims=N + 1
        )


def test_bonus_totals_six_per_match(toy):
    """FPL awards exactly 3+2+1 per match, so simulated bonus must too."""
    players, fx = toy
    rules = rules_for("2026-27")
    rng = np.random.default_rng(1)
    n = len(players)
    minutes = np.full((n, N), 85.0)
    is_long = np.ones((n, N), bool)
    is_short = np.zeros((n, N), bool)
    zeros = np.zeros((n, N), dtype=np.int16)
    bonus = SIM._bonus(
        rng, players, players["et"].to_numpy(), SIM.SimInputs(players, fx, rules),
        minutes, is_long, is_short, zeros, zeros, np.zeros((n, N), bool),
        zeros, minutes / 90.0, np.zeros(n, int), N,
    )
    totals = bonus.sum(axis=0)
    # Ties can push a match above 6 (FPL duplicates the award), never below.
    assert totals.min() >= 6.0
    assert np.median(totals) == 6.0


def test_goals_allocated_match_the_scoreline(toy):
    """Player goals must sum to the sampled team score, not exceed it."""
    players, fx = toy
    rng = np.random.default_rng(2)
    n = len(players)
    frac90 = np.full((n, N), 1.0)
    goals = np.zeros((n, N), dtype=np.int16)
    assists = np.zeros((n, N), dtype=np.int16)
    idx = np.where(players["team"].to_numpy() == 1)[0]
    team_goals = fx["home_goals_sim"].iloc[0]
    SIM._allocate(rng, idx, team_goals, players, frac90, goals, assists, N)
    assert (goals[idx].sum(axis=0) == team_goals).all()
    # Assists can never exceed goals.
    assert (assists[idx].sum(axis=0) <= team_goals).all()


def test_nobody_assists_their_own_goal(toy):
    players, _fx = toy
    rng = np.random.default_rng(3)
    n = len(players)
    goals = np.zeros((n, N), dtype=np.int16)
    assists = np.zeros((n, N), dtype=np.int16)
    idx = np.where(players["team"].to_numpy() == 1)[0]
    tg = np.ones(N, dtype=int)
    SIM._allocate(rng, idx, tg, players, np.full((n, N), 1.0), goals, assists, N)
    both = (goals[idx] > 0) & (assists[idx] > 0)
    assert not both.any()


def test_teammates_are_correlated(toy):
    """The whole point of match-level sampling: defenders co-move.

    Independent per-player simulation would give ~zero correlation here, and
    would understate squad variance, which is exactly what P(win) depends on.
    """
    players, fx = toy
    pts, _ = SIM.simulate_gameweek(
        SIM.SimInputs(players, fx, rules_for("2026-27")), n_sims=N, seed=5
    )
    defs = np.where((players["team"] == 1) & (players["et"] == DEF))[0]
    c = np.corrcoef(pts[defs])
    off = c[np.triu_indices_from(c, 1)]
    assert off.mean() > 0.2, f"defenders barely correlated: {off.mean():.3f}"

    # A team's defender and the *opposing* forward should move oppositely.
    d1 = np.where((players["team"] == 1) & (players["et"] == DEF))[0][0]
    f2 = np.where((players["team"] == 2) & (players["et"] == FWD))[0][0]
    assert np.corrcoef(pts[d1], pts[f2])[0, 1] < 0


def test_defensive_contribution_is_capped_at_two(toy):
    """Doubling the DC rate must not double the points: it is a threshold."""
    players, fx = toy
    hi = players.copy()
    hi["defensive_contribution_p90"] = hi["defensive_contribution_p90"] * 4
    rules = rules_for("2026-27")
    base, _ = SIM.simulate_gameweek(SIM.SimInputs(players, fx, rules), n_sims=N, seed=6)
    boost, _ = SIM.simulate_gameweek(SIM.SimInputs(hi, fx, rules), n_sims=N, seed=6)
    d = players["et"] == DEF
    gain = boost[d].mean() - base[d].mean()
    assert 0 < gain <= 2.0, f"DC gain {gain:.2f} exceeds the 2pt cap"


def test_absent_players_score_nothing(toy):
    players, fx = toy
    out = players.copy()
    out["p_none"], out["p_short"], out["p_long"] = 1.0, 0.0, 0.0
    pts, _ = SIM.simulate_gameweek(
        SIM.SimInputs(out, fx, rules_for("2026-27")), n_sims=N, seed=8
    )
    assert (pts == 0).all()
