"""Multi-gameweek squad optimisation as a mixed-integer program.

Expected points are linear in the selection variables, so a MILP can find the
exact optimum over a rolling horizon subject to every real FPL rule: budget,
formation, the three-per-club cap, banked free transfers, and the -4 charge
for extra transfers.

P(win the league) is deliberately NOT optimised here. It is a non-separable
function of the whole squad's joint distribution and cannot be expressed as a
linear objective. Instead this stage emits a *pool* of near-optimal squads
and the simulator ranks them -- see optimize/league.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import pulp

SQUAD_SIZE = 15
POS_QUOTA = {1: 2, 2: 5, 3: 5, 4: 3}       # GKP, DEF, MID, FWD in the 15
XI_MIN = {1: 1, 2: 3, 3: 2, 4: 1}
XI_MAX = {1: 1, 2: 5, 3: 5, 4: 3}
MAX_PER_CLUB = 3
MAX_FREE_TRANSFERS = 5
HIT_COST = 4


def _solver():
    """Return the CBC solver.

    PuLP 4 no longer bundles a CBC binary, so it comes from the `cbcbox`
    package, a declared dependency. The binary is passed by path rather than
    found on PATH, so the solver works whether or not the venv is activated.

    The optimality gap is pinned to zero, so a plan is only ever accepted as
    a proven optimum, never as "close enough".
    """
    from cbcbox import cbc_bin_path

    return pulp.COIN_CMD(path=cbc_bin_path(), msg=0, gapRel=0, gapAbs=0)


def _solve(prob: pulp.LpProblem) -> bool:
    """Solve `prob` and report whether it reached a proven optimum.

    CBC reports a finished search as "Optimal (within gap tolerance)", which
    PuLP 4 maps to GapLimit rather than Optimal. With the gap pinned to zero
    in `_solver` the two mean the same thing, so both count as solved.
    """
    stats = prob.solve(_solver())
    return stats.has_solution and stats.status in (
        pulp.LpSolveStatus.Optimal, pulp.LpSolveStatus.GapLimit)


@dataclass
class Solution:
    transfers_in: list[int]
    transfers_out: list[int]
    xi: list[int]
    bench: list[int]
    captain: int
    objective: float
    hits: int
    gw: int
    squad: list[int] = field(default_factory=list)


def optimise(
    players: pd.DataFrame,
    current_squad: list[int],
    *,
    sell_price: dict[int, int],
    bank: int,
    free_transfers: int,
    gw: int,
    horizon: int = 6,
    decay: float = 0.85,
    bench_weight: float = 0.12,
    terminal_weight: float = 0.5,
    max_transfers: int = 3,
    forbid: list[frozenset] | None = None,
) -> Solution | None:
    """Solve one multi-gameweek plan.

    `decay` discounts later gameweeks, since projections degrade with
    distance. `terminal_weight` values the squad still held at the end of the
    horizon, without which the solver happily sells its best players in the
    final modelled week because nothing after it counts.
    """
    P = players.reset_index(drop=True)
    ids = P["element"].tolist()
    idx = {e: i for i, e in enumerate(ids)}
    et = dict(zip(P["element"], P["et"]))
    team = dict(zip(P["element"], P["team"]))
    cost = dict(zip(P["element"], (P["now_cost"] * 10).round().astype(int)))
    held = set(current_squad)

    gws = [gw + k for k in range(horizon)]
    ep = {g: dict(zip(P["element"], P.get(f"ep_{g}", pd.Series(0.0, index=P.index))))
          for g in gws}

    prob = pulp.LpProblem("fpl", pulp.LpMaximize)
    # Squad membership only changes at `gw`: this is a one-step decision with
    # a lookahead valuation, which is what a weekly recommendation needs.
    # PuLP 4 API: variables are attached to the model on creation.
    x = prob.add_variable_dicts("x", ids, cat="Binary")
    y = {g: prob.add_variable_dicts(f"y{g}", ids, cat="Binary") for g in gws}
    c = {g: prob.add_variable_dicts(f"c{g}", ids, cat="Binary") for g in gws}
    tin = prob.add_variable_dicts("in", ids, cat="Binary")
    tout = prob.add_variable_dicts("out", ids, cat="Binary")
    hits = prob.add_variable("hits", lowBound=0, cat="Integer")

    # --- objective --------------------------------------------------------
    obj = []
    for k, g in enumerate(gws):
        w = decay ** k
        for p in ids:
            obj.append(w * ep[g][p] * (y[g][p] + c[g][p]))
            obj.append(w * bench_weight * ep[g][p] * (x[p] - y[g][p]))
    # Terminal value: what the squad is still worth after the horizon.
    last = gws[-1]
    for p in ids:
        obj.append(terminal_weight * ep[last][p] * x[p])
    obj.append(-HIT_COST * hits)
    prob += pulp.lpSum(obj)

    # --- squad structure --------------------------------------------------
    prob += pulp.lpSum(x[p] for p in ids) == SQUAD_SIZE
    for pos, n in POS_QUOTA.items():
        prob += pulp.lpSum(x[p] for p in ids if et[p] == pos) == n
    for t in set(team.values()):
        prob += pulp.lpSum(x[p] for p in ids if team[p] == t) <= MAX_PER_CLUB

    for g in gws:
        prob += pulp.lpSum(y[g][p] for p in ids) == 11
        prob += pulp.lpSum(c[g][p] for p in ids) == 1
        for pos in POS_QUOTA:
            prob += pulp.lpSum(y[g][p] for p in ids if et[p] == pos) >= XI_MIN[pos]
            prob += pulp.lpSum(y[g][p] for p in ids if et[p] == pos) <= XI_MAX[pos]
        for p in ids:
            prob += y[g][p] <= x[p]
            prob += c[g][p] <= y[g][p]

    # --- transfers --------------------------------------------------------
    for p in ids:
        prev = 1 if p in held else 0
        prob += x[p] == prev + tin[p] - tout[p]
        if prev:
            prob += tin[p] == 0
        else:
            prob += tout[p] == 0
    n_transfers = pulp.lpSum(tin[p] for p in ids)
    prob += n_transfers <= max_transfers
    prob += hits >= n_transfers - free_transfers

    # --- budget -----------------------------------------------------------
    # Money out is the *selling* price (after the sell-on fee); money in is
    # the current market price.
    prob += (
        pulp.lpSum(cost[p] * tin[p] for p in ids)
        <= bank + pulp.lpSum(sell_price.get(p, cost[p]) * tout[p] for p in ids)
    )

    # --- no-good cuts for the solution pool -------------------------------
    for banned in (forbid or []):
        if banned:
            prob += pulp.lpSum(tin[p] for p in banned if p in idx) <= len(banned) - 1
        else:
            prob += n_transfers >= 1  # exclude the "do nothing" plan

    if not _solve(prob):
        return None

    sq = [p for p in ids if x[p].value() > 0.5]
    return Solution(
        transfers_in=[p for p in ids if tin[p].value() > 0.5],
        transfers_out=[p for p in ids if tout[p].value() > 0.5],
        xi=[p for p in ids if y[gw][p].value() > 0.5],
        bench=[p for p in sq if y[gw][p].value() < 0.5],
        captain=next(p for p in ids if c[gw][p].value() > 0.5),
        objective=float(pulp.value(prob.objective)),
        hits=int(round(hits.value() or 0)),
        gw=gw,
        squad=sq,
    )


def solution_pool(players, current_squad, *, k: int = 12, **kw) -> list[Solution]:
    """Top-K distinct plans, via no-good cuts on the transfers-in set.

    The MILP optimum is the best plan *under the expected-points objective*.
    Because we ultimately care about P(win), we need a set of strong
    candidates to re-rank by simulation, not just the single EV winner.
    """
    out, forbid = [], []
    for _ in range(k):
        sol = optimise(players, current_squad, forbid=forbid, **kw)
        if sol is None:
            break
        out.append(sol)
        forbid.append(frozenset(sol.transfers_in))
    return out
