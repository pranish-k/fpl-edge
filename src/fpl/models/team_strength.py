"""Dixon-Coles bivariate Poisson team strength.

Each team gets an attack and a defence parameter; goals are Poisson with a
low-score correction, because independent Poisson systematically misprices
0-0, 1-0, 0-1 and 1-1. Matches are weighted by exponential time decay, and
the decay rate is chosen by held-out likelihood rather than by hand.

The output is a joint distribution over scorelines for a fixture, which is
what the match-level simulator needs -- not a point estimate of expected
goals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

MAX_GOALS = 10

# Daily exponential decay and the weight on expected goals, chosen jointly by
# walk-forward held-out log-likelihood of the *actual* scorelines over
# 2023-24..2026-27 (refit every 3 gameweeks; see scripts_tune_xi.py and
# data/xi_tuning.csv). Fitting mostly to xG beat goals alone in every
# held-out season, by 0.038 nats per match overall and 0.22 on 2026-27 so
# far, and it prefers twice the decay: a half-life of about 173 days rather
# than a year, because xG is clean enough to trust recent form sooner.
# Weights 0.9 and 1.0 tie; 0.9 keeps a little of the finishing signal that
# xG leaves out.
XI_DEFAULT = 0.004
XG_WEIGHT_DEFAULT = 0.9

# Pooled attack/defence of teams in their first archive season, used as the
# prior for newly promoted sides who have no Premier League history at all.
# Promoted teams are systematically worse than average, so shrinking them to
# the league mean would badly overrate them.
PROMOTED_ATTACK = -0.155
PROMOTED_DEFENCE = 0.298


def _tau(x, y, lh, la, rho):
    """Dixon-Coles low-score correction."""
    t = np.ones_like(lh, dtype=float)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    t[m00] = 1 - lh[m00] * la[m00] * rho
    t[m01] = 1 + lh[m01] * rho
    t[m10] = 1 + la[m10] * rho
    t[m11] = 1 - rho
    return np.clip(t, 1e-10, None)


@dataclass
class TeamStrength:
    teams: list[str]
    attack: np.ndarray
    defence: np.ndarray
    home_adv: float
    rho: float
    xi: float
    ref_date: pd.Timestamp

    def _idx(self, team: str) -> int:
        return self.teams.index(team)

    def rates(self, home: str, away: str) -> tuple[float, float]:
        """Expected goals for (home, away)."""
        i, j = self._idx(home), self._idx(away)
        lh = np.exp(self.attack[i] + self.defence[j] + self.home_adv)
        la = np.exp(self.attack[j] + self.defence[i])
        return float(lh), float(la)

    def score_matrix(self, home: str, away: str, max_goals: int = MAX_GOALS) -> np.ndarray:
        """Joint probability over scorelines, with the DC correction applied."""
        lh, la = self.rates(home, away)
        h = poisson.pmf(np.arange(max_goals + 1), lh)
        a = poisson.pmf(np.arange(max_goals + 1), la)
        m = np.outer(h, a)
        m[0, 0] *= 1 - lh * la * self.rho
        m[0, 1] *= 1 + lh * self.rho
        m[1, 0] *= 1 + la * self.rho
        m[1, 1] *= 1 - self.rho
        return m / m.sum()

    def table(self) -> pd.DataFrame:
        return (
            pd.DataFrame({
                "team": self.teams,
                "attack": self.attack,
                "defence": self.defence,
            })
            .assign(rating=lambda d: d["attack"] - d["defence"])
            .sort_values("rating", ascending=False)
            .reset_index(drop=True)
        )


def fit(
    matches: pd.DataFrame,
    *,
    xi: float = XI_DEFAULT,
    ridge: float = 0.05,
    ref_date: pd.Timestamp | None = None,
    prior_attack: dict[str, float] | None = None,
    prior_defence: dict[str, float] | None = None,
    xg_weight: float = XG_WEIGHT_DEFAULT,
) -> TeamStrength:
    """Fit by time-weighted, ridge-penalised maximum likelihood.

    `xi` is the daily exponential decay rate. `ridge` shrinks teams toward
    their prior mean, which both regularises and gives newly promoted sides
    (who have no Premier League history) a sane starting point.

    `xg_weight` blends in a Poisson quasi-likelihood on each match's expected
    goals (`home_xg`/`away_xg` columns), where those exist. Goals are a noisy
    read of how well a team actually played; xG is a much less noisy one, so
    it lets the ratings react to a real change in form within weeks rather
    than months. Matches without xG fall back to goals alone.
    """
    teams = sorted(set(matches["home"]) | set(matches["away"]))
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}

    hi = matches["home"].map(idx).to_numpy()
    ai = matches["away"].map(idx).to_numpy()
    x = matches["home_goals"].to_numpy(float)
    y = matches["away_goals"].to_numpy(float)
    if xg_weight > 0 and "home_xg" in matches:
        xx = matches["home_xg"].to_numpy(float)
        xy = matches["away_xg"].to_numpy(float)
        has_xg = ~(np.isnan(xx) | np.isnan(xy))
        xx, xy = np.nan_to_num(xx), np.nan_to_num(xy)
    else:
        has_xg = np.zeros(len(matches), dtype=bool)
        xx = xy = np.zeros(len(matches))
    lam = np.where(has_xg, xg_weight, 0.0)

    ref_date = ref_date or matches["date"].max()
    days = (ref_date - matches["date"]).dt.total_seconds().to_numpy() / 86400.0
    w = np.exp(-xi * np.clip(days, 0, None))

    pa = np.array([(prior_attack or {}).get(t, 0.0) for t in teams])
    pd_ = np.array([(prior_defence or {}).get(t, 0.0) for t in teams])

    def unpack(p):
        attack = np.empty(n)
        attack[:-1] = p[: n - 1]
        attack[-1] = -attack[:-1].sum()  # identifiability: attack sums to zero
        defence = p[n - 1 : 2 * n - 1]
        return attack, defence, p[-2], p[-1]

    def nll(p):
        attack, defence, home_adv, rho = unpack(p)
        if not (-1.0 < rho < 1.0):
            return 1e10
        lh = np.exp(attack[hi] + defence[ai] + home_adv)
        la = np.exp(attack[ai] + defence[hi])
        lh = np.clip(lh, 1e-8, 20)
        la = np.clip(la, 1e-8, 20)
        tau = _tau(x, y, lh, la, rho)
        ll_goals = np.log(tau) + x * np.log(lh) - lh + y * np.log(la) - la
        ll_xg = xx * np.log(lh) - lh + xy * np.log(la) - la
        ll = (1 - lam) * ll_goals + lam * ll_xg
        pen = ridge * (((attack - pa) ** 2).sum() + ((defence - pd_) ** 2).sum())
        return -(w * ll).sum() + pen

    p0 = np.concatenate([np.zeros(n - 1), np.zeros(n), [0.25], [-0.05]])
    res = minimize(nll, p0, method="L-BFGS-B", options={"maxiter": 5000})
    attack, defence, home_adv, rho = unpack(res.x)
    return TeamStrength(teams, attack, defence, float(home_adv), float(rho),
                        xi, ref_date)


def promoted_priors(matches: pd.DataFrame, seasons: list[str]) -> tuple[float, float]:
    """Average attack/defence of teams in their first season in the archive.

    Newly promoted sides have no Premier League history, so an unregularised
    fit gives them meaningless ratings. Shrinking them toward the pooled
    first-season promoted average is a far better prior than the league mean,
    because promoted teams are systematically worse than average.
    """
    first_seen = matches.groupby("home")["season"].min().to_dict()
    atk, dfc = [], []
    for season in seasons[1:]:
        promoted = [t for t, s in first_seen.items() if s == season]
        if not promoted:
            continue
        hist = matches[matches["season"] <= season]
        ts = fit(hist, ridge=0.05)
        for t in promoted:
            if t in ts.teams:
                atk.append(ts.attack[ts._idx(t)])
                dfc.append(ts.defence[ts._idx(t)])
    if not atk:
        return 0.0, 0.0
    return float(np.mean(atk)), float(np.mean(dfc))
