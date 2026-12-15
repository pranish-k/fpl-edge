"""Does a player's record against a club predict the next meeting?

Walk-forward, on starts of 60+ minutes. Each match's points are measured
against what was already expected from the player's own recent level and from
how many points that opponent had been giving his position. The question is
whether what is left over repeats against the same club.
"""
import sys

sys.path.insert(0, "src")
import numpy as np
import pandas as pd

from fpl.data import fpl_api
from fpl.data.h2h import appearances

PLAYER_WINDOW, PLAYER_PRIOR = 38, 8
OPP_WINDOW, OPP_PRIOR = 60, 15


def past(df, keys, col, window):
    """Sum and count of `col` over earlier rows only."""
    g = df.groupby(keys)[col]
    s = g.transform(lambda x: x.shift().rolling(window, min_periods=1).sum())
    n = g.transform(lambda x: x.shift().rolling(window, min_periods=1).count())
    return s.fillna(0.0), n.fillna(0.0)


df = appearances(fpl_api.bootstrap())
df = df[(df["minutes"] >= 60) & df["et"].notna()].copy()
df["t"] = pd.to_datetime(df["kickoff_time"], utc=True)
df = df.sort_values("t").reset_index(drop=True)

s, df["n"] = past(df, "code", "pts", PLAYER_WINDOW)
level = (s + PLAYER_PRIOR * df.groupby("et")["pts"].transform("mean")) / (df["n"] + PLAYER_PRIOR)
venue = df.groupby("was_home")["pts"].transform("mean") - df["pts"].mean()
df["r0"] = df["pts"] - level - venue
s, n = past(df, ["opp", "et"], "r0", OPP_WINDOW)
df["r"] = df["r0"] - s / (n + OPP_PRIOR)

pair = df.groupby(["code", "opp"])
df["before"] = pair["r"].transform(lambda x: x.shift().expanding().mean())
df["meetings"] = pair.cumcount()

rows = []
for label, keep in (("all", df["et"] > 0), ("MID + FWD", df["et"] >= 3), ("FWD", df["et"] == 4)):
    for least in (3, 5):
        z = df[keep & (df["meetings"] >= least) & (df["n"] >= 15)]
        top = z[z["before"] >= z["before"].quantile(0.9)]
        rows.append({
            "players": label, "earlier meetings": f"{least}+", "matches": len(z),
            "corr": np.corrcoef(z["before"], z["r"])[0, 1], "se": 1 / np.sqrt(len(z)),
            "best 10%: before": top["before"].mean(), "next time": top["r"].mean(),
            "next se": top["r"].std() / np.sqrt(len(top))})
print(pd.DataFrame(rows).round(3).to_string(index=False))
