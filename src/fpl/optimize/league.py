"""Rank candidate plans by probability of winning the mini-league.

Expected points is the right objective for a big field. In a four-person
league it is not: what matters is the distribution of the *difference*
between your score and three specific rivals', and that depends on which
players you share with them.

Every manager is scored from the same simulated match outcomes (common
random numbers), so shared players cancel exactly and the noise in a
difference is far smaller than the noise in either total. That is what makes
1-2 point edges resolvable at all.

Scope, stated honestly: this simulates the projected horizon with squads held
fixed, then adds the current points gap. It is NOT a full-season forecast --
36 gameweeks of future transfers by four managers are not credibly
simulable, and any single transfer's effect on a final-standing probability
would be swamped by that. Treat it as "who is ahead over the next six weeks,
given where we stand today".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..optimize.evaluate import best_xi


@dataclass
class LeagueOutcome:
    p_win: float
    se: float          # Monte Carlo standard error on p_win
    p_top2: float
    mean_margin: float  # points vs the best rival, positive is ahead

    def __str__(self) -> str:
        return f"P(win)={self.p_win:.1%} +/- {self.se:.1%}"


def simulate_totals(
    projections: dict[int, object],
    squad: list[int],
    players: pd.DataFrame,
    *,
    captain_by_gw: dict[int, int] | None = None,
) -> np.ndarray:
    """Simulated points for one squad across the horizon [n_sims].

    The XI is chosen per gameweek by expected points (as a manager would),
    but scored on the simulated outcomes, so selection cannot peek at the
    realisation.
    """
    total = None
    for gw, proj in projections.items():
        col = f"ep_{gw}"
        sub = players[players["element"].isin(squad)]
        if col not in players.columns or sub.empty:
            continue
        xi = best_xi(sub.copy(), col)
        cap = (captain_by_gw or {}).get(gw)
        if cap is None or cap not in set(xi["element"]):
            cap = int(xi.sort_values(col, ascending=False)["element"].iloc[0])

        code_to_row = {c: i for i, c in enumerate(proj.players["code"].to_numpy())}
        rows, weights = [], []
        for el, code in zip(xi["element"], xi["code"]):
            r = code_to_row.get(code)
            if r is None:
                continue
            rows.append(r)
            weights.append(2.0 if el == cap else 1.0)
        if not rows:
            continue
        pts = (proj.points[rows] * np.array(weights)[:, None]).sum(axis=0)
        total = pts if total is None else total + pts
    return total if total is not None else np.zeros(1)


def evaluate(
    projections: dict[int, object],
    players: pd.DataFrame,
    my_squad: list[int],
    rivals: dict[str, list[int]],
    *,
    standings: dict[str, int],
    me: str,
    hit_cost: int = 0,
) -> LeagueOutcome:
    """P(finish ahead of every rival) over the projected horizon."""
    mine = simulate_totals(projections, my_squad, players) + standings[me] - hit_cost
    n = len(mine)
    rival_tot = []
    for name, squad in rivals.items():
        rival_tot.append(simulate_totals(projections, squad, players) + standings[name])
    R = np.vstack(rival_tot)

    best_rival = R.max(axis=0)
    wins = mine > best_rival
    p = float(wins.mean())
    se = float(np.sqrt(max(p * (1 - p), 1e-12) / n))
    rank = (R > mine[None, :]).sum(axis=0)
    return LeagueOutcome(
        p_win=p, se=se,
        p_top2=float((rank <= 1).mean()),
        mean_margin=float((mine - best_rival).mean()),
    )


def compare_plans(projections, players, plans: dict, rivals, *, standings, me):
    """Rank plans by P(win), keeping paired differences for significance.

    Because every plan is scored on identical draws, the standard error of a
    *difference* between two plans is far smaller than the error on either
    level. Differences inside the noise are reported as ties rather than
    dressed up as a winner.
    """
    results, samples = {}, {}
    for label, (squad, hits) in plans.items():
        mine = simulate_totals(projections, squad, players) + standings[me] - 4 * hits
        samples[label] = mine
        results[label] = evaluate(projections, players, squad, rivals,
                                  standings=standings, me=me, hit_cost=4 * hits)
    return results, samples


def paired_difference(samples: dict, a: str, b: str) -> tuple[float, float]:
    """Mean and standard error of (plan a - plan b) on identical draws."""
    d = samples[a] - samples[b]
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def rivals_best_response(players, rivals: dict[str, list[int]], entries: dict[str, int],
                         *, gw: int, horizon_gws: int = 6,
                         free_transfers: dict[str, int] | None = None
                         ) -> dict[str, list[int]]:
    """Let each rival take their own best free transfers before we compare.

    `free_transfers` is how many each rival has; one each when not given.

    Holding rivals static while we optimise our own squad flatters every
    plan we produce: they each have a free transfer too, and they will use
    it. Comparing our optimised squad against their frozen one would
    systematically overstate P(win).
    """
    from ..data import fpl_api
    from .squad import optimise

    out = {}
    for name, squad in rivals.items():
        eid = entries[name]
        try:
            hist = fpl_api.entry_history(eid)["current"][-1]
            bank = hist["bank"]
            now = dict(zip(players["element"], (players["now_cost"] * 10).round().astype(int)))
            sell = {p: now.get(p, 0) for p in squad}
            ft = (free_transfers or {}).get(name, 1)
            sol = optimise(players, squad, sell_price=sell, bank=bank,
                           free_transfers=ft, gw=gw, horizon=horizon_gws,
                           max_transfers=ft)
            out[name] = sol.squad if sol else squad
        except Exception:
            out[name] = squad
    return out
