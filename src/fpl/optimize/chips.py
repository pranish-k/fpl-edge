"""Chip scheduling as an optimal-stopping problem.

A chip is not a "play it on the best gameweek" decision, because the best
gameweek is not known when the decision is made. It is a stopping problem:
each week you observe this week's chip value and choose between taking it and
holding for a better one, with the chip lost if the window closes unused.

The optimal rule is a threshold rule. Let V_g be the value of the chip in
gameweek g and W_g the value of still holding it entering g. Then

    W_g = E[ max(V_g, W_{g+1}) ],      W_{last+1} = 0

and you play in g exactly when the *observed* V_g clears the continuation
value W_{g+1}. Everything below exists to estimate V_g for the gameweeks we
can project and the distribution of V_g for the ones we cannot.

Honest limitation, stated rather than hidden: double and blank gameweeks are
what make Bench Boost and Triple Captain worth playing, and the GW20-38
fixture calendar does not exist in August -- it is created by cup progression
and postponements through the season. The second-window chips are therefore
scheduled against a *prior* on double gameweeks, not a schedule. Their
thresholds are advisory and must be recomputed once real fixtures land.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pulp

from .evaluate import best_xi, squad_points
from .squad import MAX_PER_CLUB, POS_QUOTA, SQUAD_SIZE, XI_MAX, XI_MIN, _solve, optimise

# One of each chip per window; the windows do not overlap and unused chips
# expire at the boundary.
CHIP_WINDOWS = {"first": (2, 19), "second": (20, 38)}
CHIP_LABEL = {"wildcard": "Wildcard", "freehit": "Free Hit",
              "bboost": "Bench Boost", "3xc": "Triple Captain"}
CHIPS = tuple(CHIP_LABEL)

# Weeks beyond the published fixture list carry extra spread, because a
# double gameweek roughly doubles a chip's value and we cannot yet see which
# weeks will double. Fitted loosely from how often DGWs historically appear
# in the run-in; deliberately generous rather than falsely precise.
UNKNOWN_WEEK_SD_INFLATION = 1.6
DGW_PRIOR_RATE = 0.12          # P(any given second-window GW is a double)

# How strongly a chip's value carries over from one week to the next. The
# stopping rule's option value comes from getting *fresh* draws, so a value
# that barely changes week to week offers far less reason to wait than the
# calendar suggests. Bench Boost, Triple Captain and Free Hit are driven by
# that week's fixtures and are close to independent. A wildcard is not: if
# your squad needs rebuilding this week it still needs rebuilding next week,
# so sixteen remaining gameweeks are nothing like sixteen independent shots.
PERSISTENCE = {"bboost": 0.15, "3xc": 0.15, "freehit": 0.25, "wildcard": 0.90}


@dataclass
class ChipPlan:
    chip: str
    window: str
    value_now: float           # expected point gain if played in `gw`
    threshold: float           # continuation value of holding
    play_now: bool
    best_known_gw: int         # best gameweek among those we can project
    best_known_value: float
    weeks_left: int
    note: str = ""

    def __str__(self) -> str:
        verb = "PLAY" if self.play_now else "HOLD"
        return (f"{self.chip:9s} {verb:5s}  now {self.value_now:+5.1f} pts "
                f"vs hold-threshold {self.threshold:5.1f}  "
                f"(best projected: GW{self.best_known_gw} at {self.best_known_value:+.1f})")


# --------------------------------------------------------------------------
# Per-gameweek chip values
# --------------------------------------------------------------------------

def bench_boost_value(players: pd.DataFrame, squad: list[int], gw: int) -> float:
    """Points the four benched players would add if they all counted.

    This is the whole squad minus the XI, so it is exactly the bench, chosen
    the way it will actually be chosen: whoever the optimal XI leaves out.
    """
    col = f"ep_{gw}"
    if col not in players.columns:
        return 0.0
    sub = players[players["element"].isin(squad)]
    if sub.empty:
        return 0.0
    xi = best_xi(sub, col)
    return float(pd.to_numeric(sub[col]).sum() - pd.to_numeric(xi[col]).sum())


def triple_captain_value(players: pd.DataFrame, squad: list[int], gw: int) -> float:
    """One extra copy of the captain, who is the best starter that week."""
    col = f"ep_{gw}"
    if col not in players.columns:
        return 0.0
    sub = players[players["element"].isin(squad)]
    if sub.empty:
        return 0.0
    return float(pd.to_numeric(best_xi(sub, col)[col]).max())


def free_hit_value(players: pd.DataFrame, squad: list[int], gw: int,
                   *, budget: int) -> float:
    """Best legal one-week squad, minus what the real squad would score.

    Free Hit buys a throwaway team for a single gameweek at market prices,
    funded by the sell value of the current squad plus the bank -- that total
    is `budget`, in tenths of a million. Transfers are unlimited and there is
    no sell-on fee to model, because nothing is actually sold.
    """
    col = f"ep_{gw}"
    if col not in players.columns:
        return 0.0
    P = players.reset_index(drop=True)
    ids = P["element"].tolist()
    et = dict(zip(P["element"], P["et"]))
    team = dict(zip(P["element"], P["team"]))
    cost = dict(zip(P["element"], (P["now_cost"] * 10).round().astype(int)))
    ep = dict(zip(P["element"], pd.to_numeric(P[col], errors="coerce").fillna(0.0)))

    prob = pulp.LpProblem("freehit", pulp.LpMaximize)
    x = prob.add_variable_dicts("x", ids, cat="Binary")
    y = prob.add_variable_dicts("y", ids, cat="Binary")
    c = prob.add_variable_dicts("c", ids, cat="Binary")

    # Only the XI and the captain score: a Free Hit bench is worthless, so
    # the solver is free to fill it with the cheapest legal fodder.
    prob += pulp.lpSum(ep[p] * (y[p] + c[p]) for p in ids)

    prob += pulp.lpSum(x[p] for p in ids) == SQUAD_SIZE
    for pos, n in POS_QUOTA.items():
        prob += pulp.lpSum(x[p] for p in ids if et[p] == pos) == n
    for t in set(team.values()):
        prob += pulp.lpSum(x[p] for p in ids if team[p] == t) <= MAX_PER_CLUB
    prob += pulp.lpSum(y[p] for p in ids) == 11
    prob += pulp.lpSum(c[p] for p in ids) == 1
    for pos in POS_QUOTA:
        prob += pulp.lpSum(y[p] for p in ids if et[p] == pos) >= XI_MIN[pos]
        prob += pulp.lpSum(y[p] for p in ids if et[p] == pos) <= XI_MAX[pos]
    for p in ids:
        prob += y[p] <= x[p]
        prob += c[p] <= y[p]
    prob += pulp.lpSum(cost[p] * x[p] for p in ids) <= budget

    if not _solve(prob):
        return 0.0
    fh = float(pulp.value(prob.objective))

    sub = players[players["element"].isin(squad)]
    xi = best_xi(sub, col)
    held = float(pd.to_numeric(xi[col]).sum() + pd.to_numeric(xi[col]).max())
    return max(fh - held, 0.0)


def wildcard_value(players: pd.DataFrame, squad: list[int], gw: int, *,
                   sell_price: dict[int, int], bank: int, free_transfers: int,
                   horizon: int = 6, **kw) -> float:
    """Gain from unlimited free transfers over the horizon, versus playing on.

    A wildcard is worth the difference between the best squad you could hold
    and the best squad your banked transfers can reach without hits. Both
    sides are scored on the *same* horizon by the same MILP, so the units
    cancel and the difference is meaningful even though the objective itself
    is not in points.
    """
    common = dict(sell_price=sell_price, bank=bank, gw=gw, horizon=horizon, **kw)
    normal = optimise(players, squad, free_transfers=free_transfers,
                      max_transfers=max(free_transfers, 1), **common)
    wild = optimise(players, squad, free_transfers=SQUAD_SIZE,
                    max_transfers=SQUAD_SIZE, **common)
    if normal is None or wild is None:
        return 0.0
    # Re-score both in real points. The MILP objective mixes a bench weight,
    # a decay and a terminal term, so its units are not points and its
    # differences must never be shown to a human as such.
    gws = [gw + k for k in range(horizon)]
    base = squad_points(players, squad, gws)
    gain_normal = squad_points(players, normal.squad, gws) - base - 4 * normal.hits
    gain_wild = squad_points(players, wild.squad, gws) - base
    return max(gain_wild - gain_normal, 0.0)


# --------------------------------------------------------------------------
# Optimal stopping
# --------------------------------------------------------------------------

def continuation_value(mean: float, sd: float, weeks: int, *,
                       n_sims: int = 20_000, seed: int = 0,
                       unknown_from: int | None = None,
                       persistence: float = 0.0) -> float:
    """W = E[max over `weeks` future draws], by backward recursion.

    Values are strictly positive and right-skewed -- a double gameweek is a
    large upside with no matching downside -- so they are drawn lognormal
    rather than normal. A normal draw would put mass below zero and
    understate exactly the tail that makes holding worthwhile.
    """
    if weeks <= 0 or mean <= 0:
        return 0.0
    # Correlated weeks are not separate opportunities. Collapse the calendar
    # to the number of effectively independent draws before taking the max;
    # treating an autocorrelated value as i.i.d. inflates E[max] badly and
    # would counsel holding a chip forever.
    weeks = max(1, int(round(weeks * (1.0 - persistence))))
    sd = max(sd, 1e-6)
    rng = np.random.default_rng(seed)

    # Lognormal parameters matching the target mean and standard deviation.
    var = np.log1p((sd / mean) ** 2)
    mu = np.log(mean) - var / 2

    w = 0.0
    for k in range(weeks - 1, -1, -1):
        s = np.sqrt(var)
        if unknown_from is not None and k >= unknown_from:
            s *= UNKNOWN_WEEK_SD_INFLATION
        draws = rng.lognormal(mu, s, n_sims)
        w = float(np.maximum(draws, w).mean())
    return w


def _value_series(fn, players, squad, gws) -> pd.Series:
    return pd.Series({g: fn(players, squad, g) for g in gws}, dtype=float)


def schedule(players: pd.DataFrame, squad: list[int], gw: int, *,
             projected_gws: list[int], chips_used: set[str] | None = None,
             sell_price: dict[int, int] | None = None, bank: int = 0,
             free_transfers: int = 1, seed: int = 0) -> list[ChipPlan]:
    """Play-or-hold call for every chip still available in the live window.

    Only chips in the window containing `gw` are considered: a second-window
    chip cannot be played early, and holding a first-window chip past GW19
    forfeits it, which the recursion already accounts for by shortening the
    number of weeks left.
    """
    chips_used = chips_used or set()
    window = next((k for k, (a, b) in CHIP_WINDOWS.items() if a <= gw <= b), None)
    if window is None:
        return []
    _, window_end = CHIP_WINDOWS[window]
    weeks_left = window_end - gw          # weeks after this one, before expiry
    known = [g for g in projected_gws if g > gw and g <= window_end]

    plans: list[ChipPlan] = []
    for chip, fn in (("bboost", bench_boost_value), ("3xc", triple_captain_value)):
        if chip in chips_used:
            continue
        vals = _value_series(fn, players, squad, [gw] + known)
        plans.append(_plan(chip, window, gw, vals, weeks_left, len(known), seed))

    if "freehit" not in chips_used and sell_price is not None:
        budget = bank + sum(sell_price.get(p, 0) for p in squad)
        vals = _value_series(
            lambda pl, sq, g: free_hit_value(pl, sq, g, budget=budget),
            players, squad, [gw] + known)
        plans.append(_plan("freehit", window, gw, vals, weeks_left, len(known), seed))

    if "wildcard" not in chips_used and sell_price is not None:
        v = wildcard_value(players, squad, gw, sell_price=sell_price, bank=bank,
                           free_transfers=free_transfers,
                           horizon=max(len(known), 1))
        vals = pd.Series({gw: v}, dtype=float)
        plans.append(_plan("wildcard", window, gw, vals, weeks_left, 0, seed,
                           note="Wildcard value is a horizon gain, not a "
                                "single-gameweek score, and it persists: a squad "
                                "that needs rebuilding this week still needs it "
                                "next week. The threshold discounts the remaining "
                                "weeks accordingly rather than treating each as a "
                                "fresh chance."))
    return plans


def _plan(chip, window, gw, vals: pd.Series, weeks_left: int,
          n_known: int, seed: int, note: str = "") -> ChipPlan:
    now = float(vals.loc[gw])
    future = vals.drop(index=gw)

    # The forward distribution is estimated from the weeks we *can* project.
    # With too few of those to measure spread, fall back to a coefficient of
    # variation typical of weekly chip values rather than pretending sd=0,
    # which would make every chip look worth playing immediately.
    if len(future) >= 3:
        mean, sd = float(future.mean()), float(future.std(ddof=1))
    else:
        mean, sd = now, 0.35 * max(now, 1e-6)
    sd = max(sd, 0.15 * max(mean, 1e-6))

    # Beyond the projected weeks the calendar is unknown, and a double
    # gameweek would roughly double the chip's value.
    mean_far = mean * (1 + DGW_PRIOR_RATE)
    blended = mean if weeks_left <= n_known else (
        (n_known * mean + (weeks_left - n_known) * mean_far) / max(weeks_left, 1))

    thr = continuation_value(blended, sd, weeks_left, seed=seed,
                             persistence=PERSISTENCE.get(chip, 0.0),
                             unknown_from=n_known if weeks_left > n_known else None)
    best_gw = int(vals.idxmax())
    return ChipPlan(chip=chip, window=window, value_now=now, threshold=thr,
                    play_now=now > 0 and now >= thr, best_known_gw=best_gw,
                    best_known_value=float(vals.max()),
                    weeks_left=weeks_left, note=note)
