"""Chip scheduling: value functions and the stopping rule.

The stopping rule is the part most easily got wrong. A threshold that ignores
the option value of waiting will fire every chip in the first available week,
which is exactly the mistake these tests are here to catch.
"""
import numpy as np
import pandas as pd
import pytest

from fpl.optimize import chips as C


def _universe(n_per_pos=8, seed=0):
    rng = np.random.default_rng(seed)
    rows, eid = [], 1
    for et, n in ((1, n_per_pos), (2, n_per_pos * 2), (3, n_per_pos * 2), (4, n_per_pos)):
        for k in range(n):
            rows.append({
                "element": eid, "code": 1000 + eid, "web_name": f"p{eid}",
                "et": et, "team": eid % 12, "now_cost": 4.0 + (k % 6),
                "ep_3": 1.0 + rng.random() * 5,
            })
            eid += 1
    df = pd.DataFrame(rows)
    for g in range(4, 10):
        df[f"ep_{g}"] = df["ep_3"]
    return df


def _squad(players):
    return players.groupby("et", group_keys=False).apply(
        lambda d: d.nlargest({1: 2, 2: 5, 3: 5, 4: 3}[d.name], "ep_3"),
        include_groups=False,
    )["element"].tolist()


# --- value functions ------------------------------------------------------

def test_bench_boost_is_exactly_the_four_benched_players():
    p = _universe()
    sq = _squad(p)
    sub = p[p["element"].isin(sq)]
    from fpl.optimize.evaluate import best_xi
    bench = sub.drop(index=best_xi(sub, "ep_3").index)
    assert len(bench) == 4
    assert C.bench_boost_value(p, sq, 3) == pytest.approx(bench["ep_3"].sum())


def test_triple_captain_is_the_best_starter():
    p = _universe()
    sq = _squad(p)
    from fpl.optimize.evaluate import best_xi
    sub = p[p["element"].isin(sq)]
    assert C.triple_captain_value(p, sq, 3) == pytest.approx(best_xi(sub, "ep_3")["ep_3"].max())


def test_free_hit_never_negative_and_zero_when_squad_already_optimal():
    """You cannot lose points by playing a Free Hit, and if you already hold
    the best possible team it buys you nothing."""
    p = _universe()
    best = _squad(p)
    budget = int((p[p["element"].isin(best)]["now_cost"] * 10).sum())
    sell = dict(zip(p["element"], (p["now_cost"] * 10).round().astype(int)))
    v = C.free_hit_value(p, best, 3, budget=budget)
    assert v >= 0.0
    assert v == pytest.approx(0.0, abs=1e-6)

    worst = p.groupby("et", group_keys=False).apply(
        lambda d: d.nsmallest({1: 2, 2: 5, 3: 5, 4: 3}[d.name], "ep_3"),
        include_groups=False,
    )["element"].tolist()
    assert C.free_hit_value(p, worst, 3, budget=sum(sell.values())) > 0.0


def test_missing_gameweek_column_scores_zero():
    """A blank gameweek has no ep_ column; a chip is worth nothing there."""
    p = _universe()
    sq = _squad(p)
    assert C.bench_boost_value(p, sq, 99) == 0.0
    assert C.triple_captain_value(p, sq, 99) == 0.0


# --- the stopping rule ----------------------------------------------------

def test_continuation_value_rises_with_weeks_remaining():
    """More chances to use a chip can only make holding it more attractive."""
    vals = [C.continuation_value(5.0, 2.0, w) for w in (0, 1, 4, 12)]
    assert vals[0] == 0.0
    assert vals == sorted(vals)
    assert vals[1] < vals[2] < vals[3]


def test_continuation_value_rises_with_uncertainty():
    """Option value: a volatile future is worth waiting for, a flat one is not."""
    flat = C.continuation_value(5.0, 0.5, 8)
    volatile = C.continuation_value(5.0, 3.0, 8)
    assert volatile > flat


def test_continuation_value_exceeds_the_mean_but_stays_bounded():
    """E[max] must sit above E[X] and below any plausible ceiling."""
    w = C.continuation_value(5.0, 1.5, 10)
    assert w > 5.0
    assert w < 20.0


def test_expiring_chip_is_played_rather_than_lost():
    """In the final week of a window there is no future, so anything positive
    beats forfeiting the chip."""
    vals = pd.Series({19: 0.4}, dtype=float)
    plan = C._plan("bboost", "first", 19, vals, weeks_left=0, n_known=0, seed=0)
    assert plan.threshold == 0.0
    assert plan.play_now


def test_a_poor_week_is_held_when_the_window_is_long():
    vals = pd.Series({3: 2.0, 4: 9.0, 5: 10.0, 6: 11.0}, dtype=float)
    plan = C._plan("bboost", "first", 3, vals, weeks_left=16, n_known=3, seed=0)
    assert not plan.play_now
    assert plan.best_known_gw == 6


def test_an_exceptional_week_is_played_immediately():
    vals = pd.Series({3: 40.0, 4: 3.0, 5: 3.2, 6: 2.9}, dtype=float)
    plan = C._plan("3xc", "first", 3, vals, weeks_left=16, n_known=3, seed=0)
    assert plan.play_now


# --- windows --------------------------------------------------------------

def test_second_window_chips_are_not_offered_in_the_first():
    p = _universe()
    sq = _squad(p)
    plans = C.schedule(p, sq, 3, projected_gws=[4, 5, 6])
    assert plans and all(pl.window == "first" for pl in plans)
    assert all(pl.weeks_left == 19 - 3 for pl in plans)


def test_used_chips_are_not_recommended_again():
    p = _universe()
    sq = _squad(p)
    plans = C.schedule(p, sq, 3, projected_gws=[4, 5, 6],
                       chips_used={"bboost", "3xc"})
    assert [pl.chip for pl in plans] == []


def test_gameweek_outside_every_window_yields_no_plans():
    p = _universe()
    assert C.schedule(p, _squad(p), 1, projected_gws=[2, 3]) == []


# --- persistence ----------------------------------------------------------

def test_persistence_lowers_the_hold_threshold():
    """A value that barely changes week to week gives few fresh chances, so
    waiting is worth much less than the raw calendar implies."""
    independent = C.continuation_value(40.0, 14.0, 16, persistence=0.0)
    sticky = C.continuation_value(40.0, 14.0, 16, persistence=0.9)
    assert sticky < independent
    assert sticky < 1.6 * 40.0, "a persistent chip should not demand an implausible bar"


def test_full_persistence_leaves_a_single_effective_week():
    assert C.continuation_value(10.0, 3.0, 20, persistence=1.0) == pytest.approx(
        C.continuation_value(10.0, 3.0, 1, persistence=0.0), rel=0.02)


def test_wildcard_is_the_stickiest_chip():
    assert C.PERSISTENCE["wildcard"] > C.PERSISTENCE["freehit"]
    assert C.PERSISTENCE["freehit"] > C.PERSISTENCE["bboost"]


def test_worthless_chip_is_never_played():
    vals = pd.Series({3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0})
    plan = C._plan("freehit", "first", 3, vals, weeks_left=3, n_known=3, seed=0)
    assert not plan.play_now
