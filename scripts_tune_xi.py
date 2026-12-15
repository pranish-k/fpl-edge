"""Choose the time decay and the xG weight by walk-forward held-out likelihood.

Each configuration is refitted every BLOCK gameweeks on everything before
the block, then scored on the log-likelihood of the *actual* scorelines in
the block. Fitting to xG is only worth it if it predicts real goals better.
"""
import itertools
import sys
from multiprocessing import Pool

sys.path.insert(0, "src")
import numpy as np
import pandas as pd

from fpl.data import fpl_api
from fpl.data.history import load_all_fixtures
from fpl.models import team_strength as TS
from fpl.project import attach_xg, live_results

HELD = ["2023-24", "2024-25", "2025-26", "2026-27"]
BLOCK = 3
XG_WEIGHTS = [0.0, 0.3, 0.6, 0.8, 0.9, 1.0]
XIS = [0.002, 0.003, 0.004, 0.005, 0.006]

fx = attach_xg(pd.concat([load_all_fixtures(), live_results(fpl_api.bootstrap())],
                         ignore_index=True))
fx["date"] = pd.to_datetime(fx["date"], utc=True)
fx = fx.sort_values("date").reset_index(drop=True)


def match_ll(model, rows):
    out = []
    for r in rows.itertuples():
        if r.home not in model.teams or r.away not in model.teams:
            continue
        m = model.score_matrix(r.home, r.away)
        out.append(np.log(max(m[int(r.home_goals), int(r.away_goals)], 1e-12)))
    return out


def run(cfg):
    lam, xi = cfg
    lls = []
    for season in HELD:
        s = fx[fx["season"] == season]
        for start in range(1, 39, BLOCK):
            block = s[(s["event"] >= start) & (s["event"] < start + BLOCK)]
            if block.empty:
                continue
            train = fx[fx["date"] < block["date"].min()]
            model = TS.fit(train, xi=xi, ref_date=block["date"].min(), xg_weight=lam)
            lls += match_ll(model, block)
    return lam, xi, float(np.mean(lls)), len(lls)


if __name__ == "__main__":
    with Pool() as pool:
        rows = pool.map(run, list(itertools.product(XG_WEIGHTS, XIS)))
    df = pd.DataFrame(rows, columns=["xg_weight", "xi", "mean_loglik", "n"])
    print(df.sort_values("mean_loglik", ascending=False).to_string(index=False))
    best = df.loc[df["mean_loglik"].idxmax()]
    print(f"\nBEST xg_weight={best['xg_weight']} xi={best['xi']} "
          f"(half-life {np.log(2) / best['xi']:.0f} days)")
    df.to_csv("data/xi_tuning.csv", index=False)
