"""Deep scan: the full picture behind a gameweek's decision.

Where `fpl report` answers "what do I do", this answers "why": what wins
points under this season's rules, how every team's attack and defence stack
up, who the matchups favour over the horizon, how each player is performing,
what the budget allows, how you compare with each rival, and every transfer plan from rolling to a wildcard
with its real expected-point cost and gain. Hits are first-class options.
"""
from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from . import rivals as RV
from .config import ENTRY_ID, SEASON, fmt_eastern
from .data import fpl_api, h2h
from .data.scoring import (
    BREAKDOWN_KEYS,
    POS_NAME,
    points_breakdown,
    rules_from_bootstrap,
)
from .data.store import query
from .markdown import table as _table
from .optimize import chips as CH
from .optimize.chips import CHIP_LABEL
from .optimize.evaluate import best_xi, compare, squad_points
from .optimize.squad import MAX_PER_CLUB, SQUAD_SIZE, optimise
from .project import horizon
from .squad import free_transfers, load_league, squad_value

SOURCE_LABEL = {
    "appearance": "Minutes (appearance)", "goals": "Goals", "assists": "Assists",
    "clean_sheets": "Clean sheets", "conceded": "Goals conceded", "saves": "Saves",
    "bonus": "Bonus", "discipline": "Cards / own goals / missed pens",
    "defensive_contribution": "Defensive contribution",
}
# A swap must beat the outgoing player by this much over the horizon to be
# called a sell: a -4 hit is the price of an extra transfer.
SELL_MARGIN = 4.0
# An extra hit must buy at least this many projected points *after* paying
# its -4. Below that the gain is inside model error, and the optimiser's own
# picks run optimistic (selection bias), so a "+0.5 after the hit" is more
# likely a loss than a gain. Aggressive play takes hits that clearly pay.
HIT_MARGIN = 2.0


def _pct(x: float) -> str:
    return f"{x:.0%}"


# --- data -----------------------------------------------------------------

def _season_rows(boot: dict) -> pd.DataFrame:
    h = query(f"SELECT * FROM player_gw WHERE season = '{SEASON}'")
    # The view unions archive seasons, which store club names, so `team`
    # comes back as text; the live season stores the numeric club code.
    h["team"] = h["team"].astype(int)
    for c in ("expected_goals", "expected_assists"):
        h[c] = pd.to_numeric(h[c], errors="coerce").fillna(0.0)
    rules = rules_from_bootstrap(boot)
    parts = pd.DataFrame([points_breakdown(r, int(r["et"]), rules)
                          for r in h.to_dict("records")], index=h.index)
    # Prefixed, because several sources share a name with the raw stat
    # (`assists` the count vs `pts_assists` the points it earned).
    return pd.concat([h, parts.add_prefix("pts_")], axis=1)


def _player_stats(players: pd.DataFrame, rows: pd.DataFrame, cur: int) -> pd.DataFrame:
    g = rows.groupby("code").agg(
        pts=("total_points", "sum"), mins=("minutes", "sum"),
        G=("goals_scored", "sum"), A=("assists", "sum"),
        xG=("expected_goals", "sum"), xA=("expected_assists", "sum"),
        cs=("clean_sheets", "sum"), dc=("pts_defensive_contribution", "sum"),
        bonus=("bonus", "sum"))
    l4 = rows[rows["gw"] > cur - 4].groupby("code")["total_points"].sum().rename("pts4")
    out = players.merge(g, left_on="code", right_index=True, how="left")
    out = out.merge(l4, left_on="code", right_index=True, how="left")
    cols = list(g.columns) + ["pts4"]
    out[cols] = out[cols].fillna(0)
    out["xgi90"] = (out["xG"] + out["xA"]) / out["mins"].clip(lower=1) * 90
    return out


# --- sections -------------------------------------------------------------

def _what_wins(rows: pd.DataFrame) -> list[str]:
    L = ["## What makes a team good", ""]
    L.append("Every point in FPL comes from a countable event, so the question is "
             "which events the best players actually live on. Below: where the "
             "**top 20 scorers in each position** got their points this season.")
    L.append("")
    tot = rows.groupby("code").agg(pts=("total_points", "sum"), et=("et", "first"))
    shares = {}
    for et in (1, 2, 3, 4):
        top = tot[tot["et"] == et].nlargest(20, "pts").index
        sub = rows[rows["code"].isin(top)]
        s = sub[[f"pts_{k}" for k in BREAKDOWN_KEYS]].sum()
        s.index = list(BREAKDOWN_KEYS)
        shares[et] = s / s[s > 0].sum()
    keys = [k for k in BREAKDOWN_KEYS
            if any(abs(shares[et][k]) >= 0.005 for et in shares)]
    L += _table(["Source"] + [POS_NAME[et] for et in (1, 2, 3, 4)],
                [[SOURCE_LABEL[k]] + [_pct(shares[et][k]) for et in (1, 2, 3, 4)]
                 for k in keys])
    mid_att = shares[3]["goals"] + shares[3]["assists"]
    fwd_att = shares[4]["goals"] + shares[4]["assists"]
    def_def = shares[2]["clean_sheets"] + shares[2]["defensive_contribution"]
    L += [
        "What that means for building a squad:",
        "",
        f"- **Minutes are the floor.** Appearance points alone are "
        f"{_pct(shares[3]['appearance'])} of an elite midfielder's total and "
        f"{_pct(shares[2]['appearance'])} of an elite defender's. A player who does "
        "not start is worth roughly nothing, which is why P(60+) is in every table.",
        f"- **Attackers are paid in goals and assists**: {_pct(mid_att)} of a top "
        f"midfielder's points and {_pct(fwd_att)} of a top forward's. Pay for "
        "attacking output (xG + xA per 90) facing weak defences.",
        f"- **Defenders are paid in clean sheets and defensive contribution**: "
        f"{_pct(def_def)} combined. DefCon is a step at 10 actions, so a busy "
        "defender on a team that keeps clean sheets collects from both.",
        f"- **Bonus is real money** ({_pct(shares[4]['bonus'])} for forwards, "
        f"{_pct(shares[2]['bonus'])} for defenders) and follows the same events.",
        "- **The captain doubles one player**, so the single highest-ceiling "
        "attacker in the squad is worth more than his price suggests.",
        "",
    ]
    return L


def _team_power(model, boot: dict, rows: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    teams = {t["code"]: t["short_name"] for t in boot["teams"]}
    codes = [c for c in teams if c in model.teams]
    recs = []
    for t in codes:
        opp = [o for o in codes if o != t]
        f = np.mean([(model.rates(t, o)[0] + model.rates(o, t)[1]) / 2 for o in opp])
        a = np.mean([(model.rates(t, o)[1] + model.rates(o, t)[0]) / 2 for o in opp])
        recs.append({"code": t, "team": teams[t], "xgf": f, "xga": a})
    P = pd.DataFrame(recs)

    # This season's xG per match, with each row's club taken from the fixture.
    fx = rows.groupby(["fixture", "team"]).agg(
        xg=("expected_goals", "sum"), g=("goals_scored", "sum"), gw=("gw", "first")
    ).reset_index()
    pair = fx.merge(fx[["fixture", "team", "xg", "g"]].rename(
        columns={"team": "opp", "xg": "xga", "g": "ga"}), on="fixture")
    pair = pair[pair["team"] != pair["opp"]]
    last = pair["gw"].max()
    s = pair.groupby("team").agg(s_xg=("xg", "mean"), s_xga=("xga", "mean"),
                                 gf=("g", "sum"), ga=("ga", "sum"))
    r4 = pair[pair["gw"] > last - 4].groupby("team").agg(f_xg=("xg", "mean"),
                                                        f_xga=("xga", "mean"))
    P = P.merge(s, left_on="code", right_index=True, how="left")
    P = P.merge(r4, left_on="code", right_index=True, how="left")
    P["net"] = P["xgf"] - P["xga"]
    P = P.sort_values("net", ascending=False).reset_index(drop=True)
    P["rank"] = np.arange(1, len(P) + 1)
    P["s_rank"] = (P["s_xg"] - P["s_xga"]).rank(ascending=False).astype(int)

    L = ["## Team strength", ""]
    L.append("The model's rating is goals for and against per match against an "
             "average opponent, fitted mostly to expected goals with recent matches "
             "weighted more. Next to it, this season's raw xG and the last four "
             "matches, so you can see who is trending.")
    L.append("")
    L += _table(
        ["#", "Team", "Model GF", "Model GA", "Season xG / xGA", "Last 4 xG / xGA",
         "Goals F-A"],
        [[r["rank"], f"**{r['team']}**", f"{r['xgf']:.2f}", f"{r['xga']:.2f}",
          f"{r['s_xg']:.2f} / {r['s_xga']:.2f}", f"{r['f_xg']:.2f} / {r['f_xga']:.2f}",
          f"{int(r['gf'])}-{int(r['ga'])}"] for _, r in P.iterrows()])
    lag = P[(P["rank"] - P["s_rank"]).abs() >= 5]
    if not lag.empty:
        L.append("**Where the model and this season disagree** (5+ places apart). "
                 "The model blends in earlier seasons on purpose, but these are worth "
                 "a second look:")
        L.append("")
        for _, r in lag.iterrows():
            way = "above" if r["rank"] < r["s_rank"] else "below"
            L.append(f"- **{r['team']}**: model #{r['rank']}, this season's xG "
                     f"difference #{r['s_rank']} (model rates them {way} their form)")
        L.append("")
    return L, P


def _fixtures_by_team(model, boot: dict, gws: list[int]) -> dict:
    """Every team's fixtures over the horizon with model probabilities."""
    teams = {t["id"]: t for t in boot["teams"]}
    per = {}  # (team code, gw) -> list of (opp, home, xgf, xga, cs, win)
    for g in gws:
        for f in fpl_api.fixtures(event=g, ttl=900):
            h, a = teams[f["team_h"]], teams[f["team_a"]]
            m = model.score_matrix(h["code"], a["code"])
            lh, la = model.rates(h["code"], a["code"])
            ph, pa = np.tril(m, -1).sum(), np.triu(m, 1).sum()
            per.setdefault((h["code"], g), []).append(
                (a["short_name"], True, lh, la, m[:, 0].sum(), ph, 1 - ph - pa))
            per.setdefault((a["code"], g), []).append(
                (h["short_name"], False, la, lh, m[0, :].sum(), pa, 1 - ph - pa))
    return per


def _matchups(model, boot: dict, gw: int, power: pd.DataFrame) -> list[str]:
    teams = {t["id"]: t for t in boot["teams"]}
    form = power.set_index("code")
    L = [f"## GW{gw} matchups", ""]
    L.append("Expected goals and outcome probabilities come from the team model. "
             "The form columns are each side's season xG for/against per match.")
    L.append("")
    rows = []
    for f in fpl_api.fixtures(event=gw, ttl=900):
        h, a = teams[f["team_h"]], teams[f["team_a"]]
        m = model.score_matrix(h["code"], a["code"])
        lh, la = model.rates(h["code"], a["code"])
        ph, pa = np.tril(m, -1).sum(), np.triu(m, 1).sum()
        fh, fa = form.loc[h["code"]], form.loc[a["code"]]
        rows.append([
            f"**{h['short_name']}** v **{a['short_name']}**",
            f"{lh:.2f} - {la:.2f}",
            f"{_pct(ph)} / {_pct(1 - ph - pa)} / {_pct(pa)}",
            f"{_pct(m[:, 0].sum())} / {_pct(m[0, :].sum())}",
            f"{fh['s_xg']:.2f}/{fh['s_xga']:.2f} v {fa['s_xg']:.2f}/{fa['s_xga']:.2f}",
            fmt_eastern(f["kickoff_time"]),
        ])
    L += _table(["Match", "xG", "Home / Draw / Away", "Clean sheet H / A",
                 "Form xG/xGA", "Kickoff"], rows)
    return L


def _ticker(boot: dict, gws: list[int], per: dict, power: pd.DataFrame) -> list[str]:
    L = [f"## Fixture run, GW{gws[0]}-{gws[-1]}", ""]
    L.append("Each cell is the opponent (capital = home) and the team's expected "
             "goals in that match. Sorted by total expected goals: buy attackers "
             "from the top. The clean-sheet column is the expected number of clean "
             "sheets over the run: buy defenders and keepers from the top of that.")
    L.append("")
    rows = []
    for _, t in power.iterrows():
        cells, xgf, cs = [], 0.0, 0.0
        for g in gws:
            fx = per.get((t["code"], g), [])
            if not fx:
                cells.append("blank")
                continue
            parts = []
            for opp, home, f, _a, c, _w, _d in fx:
                parts.append(f"{opp.upper() if home else opp.lower()} {f:.1f}")
                xgf += f
                cs += c
            cells.append(" + ".join(parts))
        rows.append((xgf, [f"**{t['team']}**"] + cells + [f"{xgf:.1f}", f"{cs:.1f}"]))
    rows.sort(key=lambda r: -r[0])
    L += _table(["Team"] + [f"GW{g}" for g in gws] + ["Total xG", "Exp. clean sheets"],
                [r for _, r in rows])
    return L


def _players(P: pd.DataFrame, gw: int, mine: set[int], own: dict, n_rivals: int,
             teams: dict) -> list[str]:
    L = ["## Players", ""]
    L.append(f"Top projected players by position over the horizon. **EP** is expected "
             f"points; **P(60+)** the chance of playing an hour; **Rivals** how many of "
             f"the {n_rivals} rivals own him. ✓ marks your players.")
    L.append("")
    for et in (1, 2, 3, 4):
        sub = P[P["et"] == et].nlargest(12, "ep_total")
        att = et in (3, 4)
        hdr = ["Player", "Club", "£m", f"EP GW{gw}", "EP horizon", "Pts", "Last 4",
               "xGI/90" if att else "CS / DC pts", "P(60+)", "Rivals"]
        rows = []
        for _, r in sub.iterrows():
            stat = f"{r['xgi90']:.2f}" if att else f"{int(r['cs'])} / {int(r['dc'])}"
            rows.append([
                ("✓ " if r["element"] in mine else "") + str(r["web_name"]),
                teams[r["team"]], f"{r['now_cost']:.1f}", f"{r[f'ep_{gw}']:.1f}",
                f"**{r['ep_total']:.1f}**", int(r["pts"]), int(r["pts4"]), stat,
                _pct(r["p_long"]), f"{own.get(r['element'], 0)}/{n_rivals}"])
        L += [f"### {POS_NAME[et]}", ""] + _table(hdr, rows)

    L += ["### Best value", ""]
    L.append("Expected points per £m over the horizon, among players at least 70% "
             "likely to play an hour. These are the budget enablers.")
    L.append("")
    v = P[(P["p_long"] >= 0.7)].copy()
    v["per_m"] = v["ep_total"] / v["now_cost"]
    rows = []
    for et in (1, 2, 3, 4):
        for _, r in v[v["et"] == et].nlargest(4, "per_m").iterrows():
            rows.append([POS_NAME[et], ("✓ " if r["element"] in mine else "")
                         + str(r["web_name"]), teams[r["team"]], f"{r['now_cost']:.1f}",
                         f"{r['ep_total']:.1f}", f"{r['per_m']:.2f}"])
    L += _table(["Pos", "Player", "Club", "£m", "EP horizon", "EP per £m"], rows)
    return L


def _replacements(P: pd.DataFrame, squad: list[int], out: int, budget: int,
                  k: int = 4) -> pd.DataFrame:
    """Best same-position buys for `out`, within budget and the club cap."""
    me = P.set_index("element")
    et = me.loc[out, "et"]
    clubs = me.loc[[p for p in squad if p != out], "team"].value_counts()
    c = P[(P["et"] == et) & ~P["element"].isin(squad)
          & ((P["now_cost"] * 10).round() <= budget)].copy()
    c = c[c["team"].map(lambda t: clubs.get(t, 0) < MAX_PER_CLUB)]
    c["gain"] = c["ep_total"] - me.loc[out, "ep_total"]
    return c.nlargest(k, "ep_total")


def _squad_audit(P: pd.DataFrame, squad: list[int], sell: dict, bank: int, gw: int,
                 teams: dict) -> tuple[list[str], dict]:
    me = P[P["element"].isin(squad)].sort_values(["et", "ep_total"],
                                                 ascending=[True, False])
    L = ["## Your squad", ""]
    L.append(f"Each player against the best replacement you could afford by selling "
             f"him (his sell price plus the £{bank / 10:.1f}m bank). **Sell** means "
             f"the swap gains more than {SELL_MARGIN:.0f} points over the horizon, "
             "enough to pay for a hit.")
    L.append("")
    rows, verdicts = [], {}
    for _, r in me.iterrows():
        budget = sell.get(r["element"], int(round(r["now_cost"] * 10))) + bank
        rep = _replacements(P, squad, r["element"], budget, k=1)
        gain = float(rep["gain"].iloc[0]) if len(rep) else 0.0
        if r["p_long"] < 0.3 or r["ep_total"] < 1:
            v = "**Sell** - not playing"
        elif gain >= SELL_MARGIN:
            v = "**Sell**"
        elif gain >= SELL_MARGIN / 2:
            v = "Upgrade if spare"
        else:
            v = "Keep"
        verdicts[r["element"]] = (v, gain, rep)
        best = (f"{rep['web_name'].iloc[0]} ({gain:+.1f})" if len(rep) else "-")
        note = str(r["news"])[:40] if r["news"] else ""
        rows.append([
            POS_NAME[r["et"]], f"**{r['web_name']}**", teams[r["team"]],
            f"{r['now_cost']:.1f} / {sell.get(r['element'], 0) / 10:.1f}",
            f"{r[f'ep_{gw}']:.1f}", f"**{r['ep_total']:.1f}**", int(r["pts"]),
            int(r["pts4"]), _pct(r["p_long"]), best, v + (f" ({note})" if note else "")])
    L += _table(["Pos", "Player", "Club", "£m now / sell", f"EP GW{gw}", "EP horizon",
                 "Pts", "Last 4", "P(60+)", "Best affordable swap", "Verdict"], rows)
    return L, verdicts


def _budget(P: pd.DataFrame, squad: list[int], sell: dict, bank: int) -> list[str]:
    me = P[P["element"].isin(squad)]
    total = sum(sell.get(p, 0) for p in squad)
    lost = [(r["web_name"], r["now_cost"], sell.get(r["element"], 0) / 10)
            for _, r in me.iterrows()
            if sell.get(r["element"], 0) / 10 < r["now_cost"] - 1e-9]
    L = ["## Budget", ""]
    L.append(f"- **Bank:** £{bank / 10:.1f}m")
    L.append(f"- **Squad sell value:** £{total / 10:.1f}m, so £{(total + bank) / 10:.1f}m "
             "to spend on a wildcard")
    if lost:
        L.append("- **Price rises you only keep half of** (FPL's sell-on fee): "
                 + ", ".join(f"{n} £{now:.1f}m now, sells for £{s:.1f}m"
                             for n, now, s in lost))
    L.append("")
    return L


def choose_plan(plans: dict[str, tuple[float, int]]) -> str:
    """The plan to act on, from {label: (net gain after hits, hits taken)}.

    Free transfers are always worth using when they gain anything. Each hit
    beyond the best cheaper plan must clear HIT_MARGIN on top of its -4.
    """
    best = min(plans, key=lambda k: (plans[k][1], -plans[k][0]))
    for label, (gain, hits) in sorted(plans.items(), key=lambda kv: kv[1][1]):
        b_gain, b_hits = plans[best]
        extra = hits - b_hits
        if gain - b_gain >= HIT_MARGIN * extra and gain > b_gain:
            best = label
    return best


def _plans(P: pd.DataFrame, squad: list[int], sell: dict, bank: int, ft: int, gw: int,
           n_gw: int, max_transfers: int, nm: dict) -> tuple[list[str], dict, str]:
    gws = list(range(gw, gw + n_gw))
    cost = dict(zip(P["element"], (P["now_cost"] * 10).round().astype(int)))
    sols = {}
    for mt in range(max_transfers + 1):
        s = optimise(P, squad, sell_price=sell, bank=bank, free_transfers=ft, gw=gw,
                     horizon=n_gw, max_transfers=mt)
        if s is None or (sols and len(s.transfers_in) < mt):
            continue  # an extra transfer that the optimiser does not want
        sols[f"{mt} transfer{'s' if mt != 1 else ''}"] = s
    wc = optimise(P, squad, sell_price=sell, bank=bank, free_transfers=SQUAD_SIZE,
                  gw=gw, horizon=n_gw, max_transfers=SQUAD_SIZE)
    if wc is not None:
        sols["Wildcard"] = wc

    rows, results, prev = [], {}, None
    for label, s in sols.items():
        c = compare(P, squad, s, gws)
        if label == "Wildcard":
            c["net_gain"] = c["gross_gain"]  # a chip, so no hit is charged
            c["hit_cost"] = 0
        week = squad_points(P, s.squad, [gw]) - squad_points(P, squad, [gw])
        spent = sum(cost[p] for p in s.transfers_in)
        freed = sum(sell.get(p, cost[p]) for p in s.transfers_out)
        if label == "Wildcard":
            # Pairing outs with ins would be arbitrary across positions.
            moves = ("**Out:** " + ", ".join(nm[o] for o in s.transfers_out)
                     + "<br>**In:** " + ", ".join(nm[i] for i in s.transfers_in))
        else:
            moves = "<br>".join(f"{nm[o]} → {nm[i]}"
                                for o, i in zip(s.transfers_out, s.transfers_in)) or "-"
        marginal = ("" if prev is None or label == "Wildcard"
                    else f"{c['net_gain'] - prev:+.1f}")
        rows.append([f"**{label}**", moves, f"-{c['hit_cost']}" if c["hit_cost"] else "0",
                     f"{week - (c['hit_cost'] if label != 'Wildcard' else 0):+.1f}",
                     f"**{c['net_gain']:+.1f}**", marginal,
                     f"£{(bank + freed - spent) / 10:.1f}m"])
        results[label] = (s, c)
        if label != "Wildcard":
            prev = c["net_gain"]

    normal = {k: v for k, v in results.items() if k != "Wildcard"}
    best = choose_plan({k: (c["net_gain"], c["hits"]) for k, (_, c) in normal.items()})
    L = [f"## Transfer plans, GW{gw}-{gws[-1]}", ""]
    L.append(f"You have **{ft} free transfer{'s' if ft != 1 else ''}**; each extra one "
             "costs 4. Every plan is the optimiser's best squad for that many moves, "
             "re-scored in real points: best XI each week, captain doubled, hit "
             "taken off. **Extra transfer** is what the last move added; while it "
             "is positive, the hit pays for itself.")
    L.append("")
    L += _table(["Plan", "Moves", "Hit", f"GW{gw} net", "Horizon net", "Extra transfer",
                 "Bank after"], rows)
    if len(normal) <= max_transfers:
        L.append(f"Plans stop at {len(normal) - 1} transfers: beyond that the optimiser "
                 "finds no move worth making even before the hit.")
        L.append("")
    if "Wildcard" in results:
        wc_gain = results["Wildcard"][1]["net_gain"]
        L.append(f"The wildcard row is the best squad money can buy with no limit on "
                 f"moves: {wc_gain:+.1f} over the horizon against "
                 f"{normal[best][1]['net_gain']:+.1f} for the best normal plan. See "
                 "Chips for whether that gap is worth spending the chip on now.")
        L.append("")
    return L, results, best


def _captain(projs: dict, P: pd.DataFrame, squad: list[int], gw: int,
             teams: dict) -> tuple[list[str], int, int, dict]:
    proj = projs.get(gw)
    sub = P[P["element"].isin(squad)]
    xi = best_xi(sub.copy(), f"ep_{gw}").sort_values(f"ep_{gw}", ascending=False)
    rows = []
    row_of = ({c: i for i, c in enumerate(proj.players["code"].to_numpy())}
              if proj is not None else {})
    stats = {}
    for _, r in xi.head(6).iterrows():
        i = row_of.get(r["code"])
        pts = proj.points[i] if i is not None else np.zeros(1)
        stats[int(r["element"])] = (float(r[f"ep_{gw}"]), float((pts >= 10).mean()))
        rows.append([f"**{r['web_name']}**", teams[r["team"]], f"{r[f'ep_{gw}']:.2f}",
                     _pct((pts >= 10).mean()), _pct((pts <= 2).mean()),
                     f"{np.percentile(pts, 90):.0f}"])
    L = [f"## Captain, GW{gw}", ""]
    L.append("Captaincy doubles one player, so the ceiling matters as well as the "
             "mean. **Haul** is the chance of 10+ points before doubling; **90th "
             "percentile** is a good week.")
    L.append("")
    L += _table(["Player", "Club", "EP", "Haul (10+)", "Blank (≤2)", "90th pct"], rows)
    return L, int(xi.iloc[0]["element"]), int(xi.iloc[1]["element"]), stats


def _after_transfers(P, squad, new_squad, sell, bank) -> tuple[dict[int, int], int]:
    """Sell prices and bank (tenths of a million) once the transfers are made."""
    cost = dict(zip(P["element"], (P["now_cost"] * 10).round().astype(int)))
    price = {p: int(sell.get(p, cost[p])) for p in squad}
    new_sell = {p: price.get(p, int(cost[p])) for p in new_squad}
    new_bank = bank + sum(price.values()) - sum(new_sell.values())
    return new_sell, int(new_bank)


def _chips(P, squad, new_squad, gw, gws, used, sell, bank, ft) -> tuple[list[str], list]:
    """Play-or-hold for each chip.

    The wildcard replaces this week's transfers, so it is valued from the
    squad you hold now. Bench Boost and Free Hit are played on top of the
    transfers, so they are valued on the squad after them.
    """
    kw = dict(projected_gws=gws, chips_used=used, free_transfers=ft)
    now = CH.schedule(P, squad, gw, sell_price=sell, bank=bank, **kw)
    # Players bought this week have no entry in `sell`; they sell for what
    # they cost. Leaving them out would price them at zero and starve the
    # Free Hit of budget.
    new_sell, new_bank = _after_transfers(P, squad, new_squad, sell, bank)
    after = CH.schedule(P, new_squad, gw, sell_price=new_sell, bank=new_bank, **kw)
    plans = ([c for c in now if c.chip == "wildcard"]
             + [c for c in after if c.chip != "wildcard"])
    if not plans:
        return [], []
    plans.sort(key=lambda x: -(x.value_now - x.threshold))
    L = ["## Chips", ""]
    L.append("Play a chip only when this week clears the hold-threshold: the value "
             "of keeping it for the best remaining week in its window. The "
             "wildcard's value is what it adds *on top of* your free transfers.")
    L.append("")
    L += _table(["Chip", "This week", "Hold-threshold", "Call", "Best projected week"],
                [[CHIP_LABEL.get(c.chip, c.chip), f"{c.value_now:+.1f}",
                  f"{c.threshold:.1f}", "**PLAY**" if c.play_now else "hold",
                  f"GW{c.best_known_gw} ({c.best_known_value:+.1f})"]
                 for c in plans])
    return L, plans


def _next_fixtures(per: dict, team: int, gws: list[int], n: int = 3) -> str:
    out = []
    for g in gws[:n]:
        out += [opp.upper() if home else opp.lower()
                for opp, home, *_ in per.get((team, g), [])] or ["blank"]
    return ", ".join(out)


def _actions(*, P, gw, gws, squad, sol, gain, results, cap, vice, cap_stats,
             chip_plans, verdicts, per, own, n_rivals, leader, teams,
             deadline, bold, rival_lines) -> list[str]:
    """What to do this gameweek, each step with the reason behind it."""
    X = P.set_index("element")
    nm = X["web_name"].to_dict()
    span = f"GW{gws[0]}-{gws[-1]}"
    L = ["# Actions", ""]
    L.append(f"Do these in order before the deadline. Every number is projected "
             f"points over {span} unless it says otherwise; the Report tab has "
             "the analysis behind them.")
    L.append("")
    step = 0

    def head(title):
        nonlocal step
        step += 1
        L.extend([f"## {step}. {title}", ""])

    wc = next((c for c in chip_plans if c.chip == "wildcard" and c.play_now), None)
    if wc is not None and "Wildcard" in results:
        ws = results["Wildcard"][0]
        head("Play your Wildcard")
        L.append(f"- **Out:** {', '.join(nm[o] for o in ws.transfers_out)}")
        L.append(f"- **In:** {', '.join(nm[i] for i in ws.transfers_in)}")
        L.append(f"- **Why:** it is worth {wc.value_now:+.1f} on top of your free "
                 f"transfer, above the {wc.threshold:.1f} that keeping it is worth.")
        L.append("")
        sol = ws
    else:
        moves = list(zip(sol.transfers_out, sol.transfers_in))
        if not moves:
            head("Roll your free transfer")
            L.append("- **Why:** no move gains enough over the horizon to be worth "
                     "using it; next week you will have two.")
            L.append("")
        else:
            hit = f" (a **-{gain['hit_cost']}** hit)" if gain["hit_cost"] else " (free)"
            head(f"Make {len(moves)} transfer{'s' if len(moves) != 1 else ''}{hit}")
            for o, i in moves:
                ro, ri = X.loc[o], X.loc[i]
                why_out = [f"{ro['ep_total']:.1f} projected",
                           f"{_pct(ro['p_long'])} chance of playing 60+",
                           f"{int(ro['pts4'])} pts in his last 4"]
                if ro["news"]:
                    why_out.append(f"flagged: *{ro['news']}*")
                why_in = [f"{ri['ep_total']:.1f} projected",
                          f"{_pct(ri['p_long'])} to play 60+",
                          f"{int(ri['pts'])} pts this season",
                          f"next: {_next_fixtures(per, ri['team'], gws)}"]
                n_own = own.get(i, 0)
                diff = ("none of your rivals own him" if n_own == 0 else
                        f"{n_own}/{n_rivals} rivals own him"
                        + ("" if i in leader.squad else f", but {leader.name} does not"))
                L.append(f"- **Sell {ro['web_name']}** ({teams[ro['team']]}, "
                         f"£{ro['now_cost']:.1f}m): {', '.join(why_out)}.")
                L.append(f"- **Buy {ri['web_name']}** ({teams[ri['team']]}, "
                         f"£{ri['now_cost']:.1f}m): {', '.join(why_in)}; {diff}.")
                L.append(f"- **Gain:** {ri['ep_total'] - ro['ep_total']:+.1f} for this "
                         "swap alone.")
                L.append("")
            L.append(f"Together the plan gains **{gain['net_gain']:+.1f}** after any "
                     "hit, counting only the points that reach your starting XI.")
            L.append("")

        # Why not more: the next plan up, if it gains anything at all.
        normal = {k: v for k, v in results.items() if k != "Wildcard"}
        more = [(k, s, c) for k, (s, c) in normal.items()
                if c["hits"] > gain["hits"] and c["net_gain"] > gain["net_gain"]]
        if more:
            _k, s, c = min(more, key=lambda t: t[2]["hits"])
            moves_k = ", ".join(f"{nm[o]} → {nm[i]}"
                                for o, i in zip(s.transfers_out, s.transfers_in))
            head("Don't take a hit this week")
            L.append(f"- The best {len(s.transfers_in)}-transfer plan ({moves_k}) "
                     "beats this by only "
                     f"**{c['net_gain'] - gain['net_gain']:+.1f}** after its "
                     f"-{4 * (c['hits'] - gain['hits'])}.")
            L.append(f"- **Why:** a hit has to buy at least {HIT_MARGIN:.0f} points "
                     "after paying for itself. Smaller gains are inside the model's "
                     "error, and its favourite picks run a little optimistic, so a "
                     "tiny edge is more likely a loss than a win.")
            L.append("")

    new = sol.squad
    sub = P[P["element"].isin(new)].copy()
    xi = best_xi(sub, f"ep_{gw}")
    bench = sub.drop(index=xi.index)
    gk = bench[bench["et"] == 1]
    bench = pd.concat([gk, bench[bench["et"] != 1].sort_values(f"ep_{gw}",
                                                                ascending=False)])
    form = "-".join(str(int((xi["et"] == et).sum())) for et in (2, 3, 4))
    head(f"Pick the team ({form})")
    rows = []
    for _, r in xi.sort_values(["et", f"ep_{gw}"], ascending=[True, False]).iterrows():
        tag = " **(C)**" if r["element"] == cap else (" (V)" if r["element"] == vice else "")
        rows.append([POS_NAME[r["et"]], f"{r['web_name']}{tag}", teams[r["team"]],
                     _next_fixtures(per, r["team"], gws, 1), f"{r[f'ep_{gw}']:.1f}"])
    L += _table(["Pos", "Player", "Club", f"GW{gw}", "EP"], rows)
    out_bench = bench[bench["et"] != 1]
    L.append("**Bench:** "
             + "".join(f"{r['web_name']} (keeper sub, {r[f'ep_{gw}']:.1f}), "
                       for _, r in gk.iterrows())
             + "then " + ", ".join(f"{r['web_name']} ({r[f'ep_{gw}']:.1f})"
                                   for _, r in out_bench.iterrows()))
    L.append("")
    L.append("- **Why this order:** an outfield sub only comes on if a starter "
             "plays no minutes, and FPL takes the first eligible one, so the "
             "highest projection goes first.")
    L.append("")

    head(f"Captain {nm[cap]}, vice {nm[vice]}")
    ep, haul = cap_stats.get(cap, (0.0, 0.0))
    ep2, _ = cap_stats.get(vice, (0.0, 0.0))
    opp = _next_fixtures(per, X.loc[cap, "team"], gws, 1)
    L.append(f"- **Why:** {nm[cap]} has the highest projection in your team "
             f"({ep:.1f} vs {ep2:.1f} for {nm[vice]}) against {opp}, and scores "
             f"10+ before doubling in {_pct(haul)} of simulations.")
    if own.get(cap, 0) == n_rivals:
        L.append(f"- All {n_rivals} rivals own {nm[cap]}, so captaining him protects "
                 "your position rather than gaining ground.")
    if bold is not None:
        L.append(f"- **The bold pick is {nm[bold['pick']]}**, who {leader.name} does not "
                 f"own: a {_pct(bold['big_bold'])} chance of beating {leader.name} by "
                 f"{RV.BIG_WIN}+ this week against {_pct(bold['big_safe'])} with "
                 f"{nm[cap]}, for {bold['cost']:.1f} fewer points on average.")
    L.append("")

    head("What it does against your rivals")
    L.extend(rival_lines)

    if chip_plans:
        head("Chips: " + ", ".join(
            f"{'play' if c.play_now else 'hold'} {CHIP_LABEL.get(c.chip, c.chip)}"
            for c in chip_plans))
        for c in chip_plans:
            verb = "Play" if c.play_now else "Hold"
            L.append(f"- **{verb} {CHIP_LABEL.get(c.chip, c.chip)}:** worth "
                     f"{c.value_now:+.1f} this week against {c.threshold:.1f} for "
                     f"keeping it (best projected week GW{c.best_known_gw}, "
                     f"{c.best_known_value:+.1f}).")
        L.append("")

    held = [p for p in squad if p in new]
    dips = X.loc[held]
    dips = dips[(dips["pts4"] <= 15) & (dips["ep_total"] >= dips["ep_total"].median())]
    if not dips.empty:
        head("Don't panic-sell")
        for e, r in dips.iterrows():
            L.append(f"- **{r['web_name']}**: only {int(r['pts4'])} pts in his last 4, "
                     f"but {r['ep_total']:.1f} projected and {_pct(r['p_long'])} to "
                     f"start. "
                     + (f"His underlying attacking output is {r['xgi90']:.2f} xG+xA "
                        "per 90, so the returns should come." if r["et"] in (3, 4)
                        else "The fixtures and his minutes still hold up."))
        L.append("")

    # Rank what is left by what each swap adds to the *team*, not player
    # against player: upgrading a backup keeper barely reaches the XI.
    base = squad_points(P, new, gws)
    queue = []
    for p in new:
        if p not in squad or not verdicts[p][0].startswith("**Sell"):
            continue
        rep = verdicts[p][2]
        if not len(rep):
            continue
        r_in = int(rep["element"].iloc[0])
        team_gain = squad_points(P, [q for q in new if q != p] + [r_in], gws) - base
        queue.append((team_gain, p, r_in))
    queue = [q for q in sorted(queue, reverse=True) if q[0] > 0.5]
    if queue:
        head("Plan for next week")
        L.append("Still worth fixing with next week's free transfer, best first. "
                 "The gain is what the swap adds to your team's projected points, "
                 "after picking the best XI each week.")
        L.append("")
        for g, p, r_in in queue:
            L.append(f"- **{nm[p]} → {nm[r_in]}**: {g:+.1f} "
                     f"({verdicts[p][0].replace('**', '').replace('Sell - ', '').replace('Sell', 'weak spot')})")
        L.append("")

    head("Re-check before the deadline")
    L.append(f"- Deadline: **{deadline}**.")
    L.append("- Run `fpl sync --skip-archive` then `fpl scan` a day before it. "
             "Injury news moves these numbers more than anything else; make the "
             "transfers after that run, not before.")
    L.append("")
    return L


# --- entry point ----------------------------------------------------------

def build(gw: int | None = None, n_gw: int = 6, n_sims: int = 6000,
          max_transfers: int = 5) -> str:
    boot = fpl_api.bootstrap()
    nxt = fpl_api.next_event(boot)
    cur = fpl_api.current_event(boot)
    gw = gw or (nxt or {}).get("id") or cur
    gws = list(range(gw, gw + n_gw))

    players, projs = horizon(gw, n_gw=n_gw, n_sims=n_sims)
    model = next(iter(projs.values())).model
    rows = _season_rows(boot)
    P = _player_stats(players, rows, cur)
    teams = {t["code"]: t["short_name"] for t in boot["teams"]}
    nm = dict(zip(P["element"], P["web_name"]))

    mgrs = load_league(cur)
    me = next(m for m in mgrs if m.entry == ENTRY_ID)
    rivals = [m for m in mgrs if m.entry != ENTRY_ID]
    own: dict[int, int] = {}
    for m in rivals:
        for p in m.squad:
            own[p] = own.get(p, 0) + 1
    squad = list(me.squad)
    _, sell = squad_value()
    bank = fpl_api.entry_history()["current"][-1]["bank"]
    ft = free_transfers()
    leader = max(rivals, key=lambda m: m.total)

    power_lines, power = _team_power(model, boot, rows)
    per = _fixtures_by_team(model, boot, gws)
    plan_lines, results, best = _plans(P, squad, sell, bank, ft, gw, n_gw,
                                       max_transfers, nm)
    sol, gain = results[best]
    audit_lines, verdicts = _squad_audit(P, squad, sell, bank, gw, teams)
    chip_lines, chip_plans = _chips(P, squad, sol.squad, gw, gws,
                                    me.chips_spent(gw), sell, bank, ft)
    # When the call is to wildcard, everything after it describes that squad.
    final, hit_cost = sol.squad, gain["hit_cost"]
    if "Wildcard" in results and any(c.chip == "wildcard" and c.play_now
                                     for c in chip_plans):
        final, hit_cost = results["Wildcard"][0].squad, 0
    cap_lines, cap, vice, cap_stats = _captain(projs, P, final, gw, teams)

    opponents = RV.opponents_by_team(boot, fpl_api.fixtures(ttl=900), gws)
    recs = h2h.records(h2h.appearances(boot))
    views = RV.compare_rivals(
        projs, P, squad, final, hit_cost, rivals,
        {m.entry: free_transfers(m.entry) for m in rivals},
        {m.entry: m.chips_left(gw) for m in rivals}, gw, n_gw)
    bold = RV.bold_captain(projs, P, final, leader, cap, gw, hit_cost)
    deadline = fmt_eastern(nxt["deadline_time"]) if nxt else "-"

    L = [f"# GW{gw} - {me.name}", ""]
    L.append(f"**Deadline: {deadline}**  ·  generated "
             f"{fmt_eastern(datetime.now(UTC))}")
    L.append("")
    top = max(mgrs, key=lambda m: m.total)
    place = sorted(mgrs, key=lambda m: -m.total).index(me) + 1
    L.append(f"{place} of {len(mgrs)} on **{me.total}**"
             + (f", {top.total - me.total} behind {top.name}" if top is not me
                else ", leading")
             + f"  ·  bank £{bank / 10:.1f}m  ·  {ft} free transfer{'s' if ft != 1 else ''}")
    L.append("")

    L += _actions(P=P, gw=gw, gws=gws, squad=squad, sol=sol, gain=gain,
                  results=results, cap=cap, vice=vice,
                  cap_stats=cap_stats, chip_plans=chip_plans, verdicts=verdicts,
                  per=per, own=own, n_rivals=len(rivals), leader=leader,
                  teams=teams, deadline=deadline, bold=bold,
                  rival_lines=RV.action_lines(views, P, gw, opponents, recs))

    L += ["# Report", ""]
    L += RV.report_lines(views, P, me, gw, opponents, recs, teams)
    L += RV.record_lines(P, final, views, gws, opponents, recs)
    L += _what_wins(rows)
    L += power_lines
    L += _matchups(model, boot, gw, power)
    L += _ticker(boot, gws, per, power)
    L += _players(P, gw, set(squad), own, len(rivals), teams)
    L += audit_lines
    L += _budget(P, squad, sell, bank)
    L += plan_lines
    L += cap_lines
    L += chip_lines
    L += ["## Read this before acting", ""]
    L.append("- **Selection bias.** The players the optimiser picks are partly picked "
             "because their estimates ran high, so realised gains will come in "
             "below the projections. Trust the ranking more than the size of the "
             "numbers.")
    L.append(f"- **Horizon.** Everything here covers GW{gws[0]}-{gws[-1]}. A player "
             "with a great run after that is undervalued here, and vice versa.")
    L.append("- **Prices and news change.** Re-run `fpl sync --skip-archive` and this "
             "scan close to the deadline: injury news moves P(60+) more than "
             "anything else.")
    return "\n".join(L)
