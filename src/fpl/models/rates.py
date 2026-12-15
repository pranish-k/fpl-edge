"""Per-90 event rates with empirical-Bayes shrinkage.

Raw per-90 rates are hopeless for small samples: a defender with one goal in
90 minutes does not score 1.0 goals per game. We model counts as
Gamma-Poisson (negative binomial), which gives a closed-form posterior mean

    rate = (events + alpha) / (exposure_90 + beta)

that shrinks toward a position prior. The prior strength (alpha, beta) is
estimated by method of moments from the observed cross-player spread rather
than hand-tuned, and shrinkage is on *minutes*, not appearances, because a
20-minute substitute carries far less evidence than a 90-minute starter.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Rates we model. xG/xA are far more predictive than actual goals/assists.
RATE_STATS = [
    "expected_goals", "expected_assists", "defensive_contribution",
    "saves", "bps", "yellow_cards",
]

# Floor on the estimated dispersion phi. Kept well below 1 on purpose: xG and
# xA are smoothed sums of shot probabilities, not raw counts, and run at
# roughly 0.3x and 0.2x Poisson variance. Clamping them up to 1 would treat
# each match as several times noisier than it is and over-shrink every
# attacker toward his position mean.
PHI_MIN = 0.1


@dataclass
class Prior:
    alpha: float
    beta: float

    @property
    def mean(self) -> float:
        return self.alpha / self.beta


def estimate_prior(counts: np.ndarray, exposure: np.ndarray,
                   min_exposure: float = 3.0,
                   max_prior_ninetys: float = 40.0,
                   min_cv: float = 0.25) -> Prior:
    """Method-of-moments Gamma prior from cross-player dispersion.

    The observed spread of per-90 rates is inflated by Poisson sampling
    noise, so that component is subtracted before attributing variance to
    genuine between-player differences.

    Two guards matter. If the subtraction lands at or below zero the prior
    would collapse to a point mass and shrink every player to the league
    mean, so between-player variation is floored at `min_cv` of the mean.
    And the prior's strength is capped at `max_prior_ninetys`, so it can
    never outweigh more than that many 90-minute performances of real
    evidence.
    """
    keep = exposure >= min_exposure
    c, e = counts[keep], exposure[keep]
    if len(c) < 10 or e.sum() <= 0:
        return Prior(1.0, 1.0)

    m = float(c.sum() / e.sum())                     # pooled rate per 90
    if m <= 0:
        return Prior(1e-6, 1.0)

    r = c / e
    var_obs = float(np.var(r))
    poisson_var = float(np.mean(m / e))              # sampling-noise component
    true_var = max(var_obs - poisson_var, (min_cv * m) ** 2)

    beta = m / true_var
    beta = float(np.clip(beta, 0.5, max_prior_ninetys))
    alpha = m * beta                                 # keeps prior mean == m
    return Prior(alpha, beta)


def canonical_position(df: pd.DataFrame) -> pd.Series:
    """One position per player: the one they most recently played.

    Players get reclassified between seasons (a wing-back becoming a
    midfielder, say). Grouping by (code, position) would then split one
    player into two rows and duplicate them on every downstream merge.
    """
    latest = (df.sort_values(["season", "gw"])
                .groupby("code")["et"].last())
    return df["code"].map(latest)


def overdispersion(df: pd.DataFrame, stat: str, min_matches: int = 6) -> float:
    """Pearson dispersion of a per-match count around each player's own rate.

    The Gamma-Poisson posterior treats one 90-minute match as one full unit
    of evidence. That is only right if match counts are Poisson given the
    player's rate, and for football they emphatically are not: a defender
    facing sustained pressure racks up clearances, so match-to-match variance
    runs several times Poisson. Left uncorrected, a single big game becomes a
    player's career rate.

    We estimate that inflation factor and later divide both counts and
    exposure by it, which is the standard quasi-Poisson correction: it keeps
    the estimated rate unchanged while correctly reducing how much any single
    match moves the posterior.
    """
    d = df[(df["minutes"] > 0) & df[stat].notna()].copy()
    d["_e"] = d["minutes"] / 90.0
    grp = d.groupby("code").agg(c=(stat, "sum"), e=("_e", "sum"), n=(stat, "size"))
    grp = grp[(grp["n"] >= min_matches) & (grp["c"] > 0)]
    if grp.empty:
        return 1.0
    rate = (grp["c"] / grp["e"]).rename("rate")
    d = d.join(rate, on="code").dropna(subset=["rate"])
    if d.empty:
        return 1.0
    expected = d["rate"] * d["_e"]
    expected = expected.clip(lower=1e-6)
    chi2 = ((d[stat] - expected) ** 2 / expected).sum()
    dof = max(len(d) - grp.shape[0], 1)
    return float(np.clip(chi2 / dof, PHI_MIN, 12.0))


def season_weights(seasons: pd.Series, current: str, decay: float = 0.5) -> np.ndarray:
    """Geometric decay by seasons-ago, so older evidence counts for less."""
    order = {s: i for i, s in enumerate(sorted(seasons.unique()))}
    cur = order.get(current, max(order.values()) if order else 0)
    ago = seasons.map(order).fillna(0).astype(int).rsub(cur).clip(lower=0)
    return decay ** ago.to_numpy()


def shrunk_rates(
    history: pd.DataFrame,
    *,
    current_season: str,
    stats: list[str] | None = None,
    season_decay: float = 0.5,
    recency_halflife_gw: float = 12.0,
) -> pd.DataFrame:
    """Posterior per-90 rate for every player, by position-specific prior.

    `history` is player-gameweek rows with columns: element, et, season, gw,
    minutes, and the stat columns.
    """
    stats = stats or RATE_STATS
    df = history[history["minutes"] > 0].copy()
    df = df[df["code"].notna()].copy()
    df["et"] = canonical_position(df).astype(int)

    w_season = season_weights(df["season"], current_season, season_decay)
    max_gw = df.loc[df["season"] == current_season, "gw"].max()
    if pd.isna(max_gw):
        max_gw = 0
    gw_ago = np.where(df["season"] == current_season, max_gw - df["gw"], 0)
    w_recency = 0.5 ** (np.clip(gw_ago, 0, None) / recency_halflife_gw)
    df["w"] = w_season * w_recency
    df["exposure"] = df["minutes"] / 90.0 * df["w"]

    out = df.groupby(["code", "et"], as_index=False).agg(
        exposure=("exposure", "sum"),
        minutes=("minutes", "sum"),
        apps=("minutes", "size"),
    )

    for stat in stats:
        if stat not in df.columns:
            continue
        vals = pd.to_numeric(df[stat], errors="coerce").fillna(0.0)
        # Discount evidence by how far the stat is from Poisson.
        phi = overdispersion(df.assign(**{stat: vals}), stat)
        df["_c"] = vals * df["w"]
        agg = df.groupby(["code", "et"], as_index=False)["_c"].sum()
        out = out.merge(agg.rename(columns={"_c": f"{stat}_count"}),
                        on=["code", "et"], how="left")

        col = np.zeros(len(out))
        for et in sorted(out["et"].unique()):
            mask = (out["et"] == et).to_numpy()
            prior = estimate_prior(
                out.loc[mask, f"{stat}_count"].to_numpy(float) / phi,
                out.loc[mask, "exposure"].to_numpy(float) / phi,
            )
            col[mask] = (
                (out.loc[mask, f"{stat}_count"].to_numpy(float) / phi + prior.alpha)
                / (out.loc[mask, "exposure"].to_numpy(float) / phi + prior.beta)
            )
        out[f"{stat}_p90"] = col
        out[f"{stat}_phi"] = phi
    return out
