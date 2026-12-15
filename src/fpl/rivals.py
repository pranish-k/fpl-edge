"""Scan sections that put your squad next to each rival's.

Everything here is scored on the same simulated matches as the rest of the
scan, so players you share with a rival cancel out exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data.h2h import Record
from .data.scoring import POS_NAME
from .markdown import table as _table
from .optimize import league as LG
from .optimize.chips import CHIP_LABEL
from .optimize.evaluate import best_xi
from .squad import Manager

SHOWN = 5          # players listed per side in each comparison
BIG_WIN = 25       # a week that really closes a gap
RECORD_GWS = 4     # opponents shown in the records table


@dataclass
class RivalView:
    """One rival set against your squad for a single gameweek."""
    manager: Manager
    free_transfers: int
    chips_left: list[str]
    ep: float                 # their projected points, squad unchanged
    edge_now: float           # you make no moves, neither do they
    edge_plan: float          # you make the plan, they do nothing
    edge_reply: float         # you make the plan, they use their free transfers
    win_now: float
    win_plan: float
    win_reply: float
    theirs: list[int]         # in their XI, not in your squad after the plan
    yours: list[int]          # in your XI after the plan, not in their squad
    shared: list[int]


def _xi(P: pd.DataFrame, squad: list[int], gw: int) -> list[int]:
    col = f"ep_{gw}"
    xi = best_xi(P[P["element"].isin(squad)], col)
    return xi.sort_values(col, ascending=False)["element"].astype(int).tolist()


def week_points(projs: dict, P: pd.DataFrame, squad: list[int], gw: int,
                captain: int | None = None) -> np.ndarray:
    """Simulated points for one gameweek, best XI, captain doubled."""
    caps = {gw: captain} if captain is not None else None
    return LG.simulate_totals({gw: projs[gw]}, squad, P, captain_by_gw=caps)


def compare_rivals(projs: dict, P: pd.DataFrame, squad: list[int], new: list[int],
                   hit_cost: int, rivals: list[Manager], free: dict[int, int],
                   chips_left: dict[int, list[str]], gw: int,
                   horizon_gws: int) -> list[RivalView]:
    """Every rival, strongest league position first."""
    reply = LG.rivals_best_response(
        P, {m.entry: list(m.squad) for m in rivals}, {m.entry: m.entry for m in rivals},
        gw=gw, horizon_gws=horizon_gws, free_transfers=free)
    now = week_points(projs, P, squad, gw)
    plan = week_points(projs, P, new, gw) - hit_cost
    my_xi = _xi(P, new, gw)
    out = []
    for m in sorted(rivals, key=lambda m: -m.total):
        them = week_points(projs, P, list(m.squad), gw)
        them_reply = week_points(projs, P, reply[m.entry], gw)
        their_xi = _xi(P, list(m.squad), gw)
        out.append(RivalView(
            manager=m, free_transfers=free[m.entry], chips_left=chips_left[m.entry],
            ep=float(them.mean()),
            edge_now=float((now - them).mean()), win_now=float((now > them).mean()),
            edge_plan=float((plan - them).mean()), win_plan=float((plan > them).mean()),
            edge_reply=float((plan - them_reply).mean()),
            win_reply=float((plan > them_reply).mean()),
            theirs=[p for p in their_xi if p not in new],
            yours=[p for p in my_xi if p not in m.squad],
            shared=[p for p in my_xi if p in their_xi]))
    return out


def bold_captain(projs: dict, P: pd.DataFrame, new: list[int], target: Manager,
                 captain: int, gw: int, hit_cost: int = 0) -> dict | None:
    """The best captain `target` does not own, against the default captain.

    None when the default captain is already one of those, or when every
    starter is shared.
    """
    if captain not in target.squad:
        return None
    pick = next((p for p in _xi(P, new, gw) if p not in target.squad), None)
    if pick is None:
        return None
    them = week_points(projs, P, list(target.squad), gw)
    safe = week_points(projs, P, new, gw, captain) - hit_cost - them
    bold = week_points(projs, P, new, gw, pick) - hit_cost - them
    return {"pick": pick, "cost": float((safe - bold).mean()),
            "big_safe": float((safe >= BIG_WIN).mean()),
            "big_bold": float((bold >= BIG_WIN).mean())}


# --- rendering ------------------------------------------------------------

def _record(recs: dict[tuple[int, int], Record], player: pd.Series, opp: int) -> str:
    r = recs.get((int(player["code"]), opp))
    return r.text(int(player["et"])) if r else "never faced"


def _fixture_records(recs, player, opponents, gw) -> tuple[str, str]:
    """("MUN (H)", "3.0 avg in 10"), joined with + in a double gameweek."""
    fx = opponents.get((int(player["team"]), gw), [])
    if not fx:
        return "blank", "-"
    return (" + ".join(f"{n} ({'H' if home else 'A'})" for _, n, home in fx),
            " + ".join(_record(recs, player, o) for o, _, _ in fx))


def opponents_by_team(boot: dict, fixtures: list[dict],
                      gws: list[int]) -> dict[tuple[int, int], list[tuple]]:
    """{(team code, gw): [(opponent code, short name, at home)]}"""
    t = {x["id"]: x for x in boot["teams"]}
    out: dict[tuple[int, int], list[tuple]] = {}
    for f in fixtures:
        if f["event"] not in gws:
            continue
        h, a = t[f["team_h"]], t[f["team_a"]]
        out.setdefault((h["code"], f["event"]), []).append((a["code"], a["short_name"], True))
        out.setdefault((a["code"], f["event"]), []).append((h["code"], h["short_name"], False))
    return out


def report_lines(views: list[RivalView], P: pd.DataFrame, me: Manager, gw: int,
                 opponents: dict, recs: dict, teams: dict) -> list[str]:
    X = P.set_index("element", drop=False)
    nm = X["web_name"].to_dict()
    L = ["## You against your rivals", ""]
    L.append(f"Projected for GW{gw} on the same simulated matches, everyone playing "
             "their best XI and captaining their top projection. **They stand still** "
             "leaves their squads as they are; **they reply** lets each one use all "
             "their free transfers as well as the optimiser can. The truth is "
             "usually in between.")
    L.append("")
    L += _table(
        ["Rival", "Points", "Gap to you", "Free transfers", "Chips left", f"EP GW{gw}",
         "Your edge, no moves", "Your edge, they stand still", "Your edge, they reply",
         "You outscore them"],
        [[f"**{v.manager.name}**", v.manager.total, f"{v.manager.total - me.total:+d}",
          v.free_transfers, ", ".join(CHIP_LABEL[c] for c in v.chips_left) or "none",
          f"{v.ep:.1f}", f"{v.edge_now:+.1f}", f"**{v.edge_plan:+.1f}**",
          f"{v.edge_reply:+.1f}",
          f"{v.win_now:.0%} → {v.win_plan:.0%} ({v.win_reply:.0%} if they reply)"]
         for v in views])
    for v in views:
        L += [f"### {v.manager.name}: where the week is decided", ""]
        rows = []
        for side, ids in (("Them", v.theirs), ("**You**", v.yours)):
            for p in ids[:SHOWN]:
                r = X.loc[p]
                fx, rec = _fixture_records(recs, r, opponents, gw)
                rows.append([side, r["web_name"], teams[r["team"]], fx,
                             f"{r[f'ep_{gw}']:.1f}", f"{r['p_long']:.0%}", rec])
        L += _table(["Side", "Player", "Club", f"GW{gw}", "EP", "P(60+)",
                     "Record v opponent"], rows)
        if v.shared:
            L.append("Shared, so they cancel out unless captained differently: "
                     + ", ".join(nm[p] for p in v.shared) + ".")
            L.append("")
    return L


def record_lines(P: pd.DataFrame, new: list[int], views: list[RivalView], gws: list[int],
                 opponents: dict, recs: dict) -> list[str]:
    """Your squad after the plan, then the rivals' threats, by opponent."""
    X = P.set_index("element", drop=False)
    gws = gws[:RECORD_GWS]
    L = ["## Records against the next opponents", ""]
    L.append("Appearances since 2019-20, for any club. **Use this as a tiebreak only.** "
             "Tested on past seasons, a good record against a club does not predict "
             "the next meeting once the player's level and the opponent's strength "
             "are known, so it does not change the projections.")
    L.append("")
    count: dict[int, int] = {}
    for v in views:
        for p in v.theirs[:SHOWN]:
            count[p] = count.get(p, 0) + 1
    mine = X.loc[new].sort_values(["et", "ep_total"], ascending=[True, False])
    mine = mine[mine["p_long"] >= 0.3]
    threats = X.loc[list(count)].sort_values("ep_total", ascending=False)
    rows = []
    for who, frame in (("You", mine), ("Rival", threats)):
        for _, r in frame.iterrows():
            cells = []
            for g in gws:
                fx, rec = _fixture_records(recs, r, opponents, g)
                cells.append(fx if rec == "-" else f"{fx}: {rec}")
            rows.append([who, POS_NAME[r["et"]], f"**{r['web_name']}**"] + cells)
    L += _table(["Side", "Pos", "Player"] + [f"GW{g}" for g in gws], rows)
    return L


def action_lines(views: list[RivalView], P: pd.DataFrame, gw: int, opponents: dict,
                 recs: dict) -> list[str]:
    X = P.set_index("element", drop=False)

    def who(p: int) -> str:
        r = X.loc[p]
        fx, rec = _fixture_records(recs, r, opponents, gw)
        tail = "" if rec in ("-", "never faced") else f", {rec}"
        return f"{r['web_name']} ({fx}, {r[f'ep_{gw}']:.1f}{tail})"

    L = []
    for v in views:
        s = "s" if v.free_transfers != 1 else ""
        L.append(f"- **{v.manager.name}:** {v.edge_now:+.1f} points with no moves, "
                 f"**{v.edge_plan:+.1f}** with this plan, or {v.edge_reply:+.1f} if they "
                 f"use their {v.free_transfers} free transfer{s} well. Your chance of "
                 f"outscoring them goes from {v.win_now:.0%} to {v.win_plan:.0%} "
                 f"({v.win_reply:.0%} if they reply).")
    top = views[0]
    if top.theirs:
        L.append(f"- **{top.manager.name} can hurt you with:** "
                 + "; ".join(who(p) for p in top.theirs[:3]) + ".")
    if top.yours:
        L.append(f"- **You can hurt {top.manager.name} with:** "
                 + "; ".join(who(p) for p in top.yours[:4]) + ".")
    L.append("")
    return L
