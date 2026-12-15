"""Weekly decision report."""
from __future__ import annotations

from datetime import UTC, datetime

from .config import ENTRY_ID, fmt_eastern
from .data import fpl_api
from .optimize import chips as CH
from .optimize import league as LG
from .optimize.chips import CHIP_LABEL
from .optimize.evaluate import best_xi, compare
from .optimize.squad import optimise
from .project import horizon
from .squad import free_transfers, load_league, squad_value

POS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def rank_plans(p_win: dict[str, float], net_gain: dict[str, float]) -> list[str]:
    """Plan labels, best first.

    Ranked by P(win) at the precision the report shows (0.1%).
    Smaller differences are simulation noise, so those ties go to the plan
    with the larger projected net points gain.
    """
    return sorted(p_win, key=lambda k: (-round(p_win[k], 3), -net_gain[k]))


def build(gw: int | None = None, n_gw: int = 6, n_sims: int = 6000,
          max_transfers: int = 3) -> str:
    boot = fpl_api.bootstrap()
    nxt = fpl_api.next_event(boot)
    gw = gw or (nxt or {}).get("id") or fpl_api.current_event(boot)
    cur = fpl_api.current_event(boot)

    players, projs = horizon(gw, n_gw=n_gw, n_sims=n_sims)
    nm = {e["id"]: e["web_name"] for e in boot["elements"]}

    mgrs = load_league(cur)
    me = next(m for m in mgrs if m.entry == ENTRY_ID)
    standings = {m.name: m.total for m in mgrs}
    rivals = {m.name: list(m.squad) for m in mgrs if m.entry != ENTRY_ID}
    entries = {m.name: m.entry for m in mgrs if m.entry != ENTRY_ID}

    squad = list(me.squad)
    _, sell = squad_value()
    bank = fpl_api.entry_history()["current"][-1]["bank"]
    ft = free_transfers()
    gws = list(range(gw, gw + n_gw))

    plans, sols = {}, {}
    for mt in range(max_transfers + 1):
        s = optimise(players, squad, sell_price=sell, bank=bank,
                     free_transfers=ft, gw=gw, horizon=n_gw, max_transfers=mt)
        if s is None:
            continue
        label = "Roll the transfer" if mt == 0 else " · ".join(
            f"{nm[o]} → {nm[i]}" for o, i in zip(s.transfers_out, s.transfers_in))
        plans[label] = (s.squad, s.hits)
        sols[label] = s

    rivals_opt = LG.rivals_best_response(players, rivals, entries, gw=gw,
                                         horizon_gws=n_gw)
    res_static, samples = LG.compare_plans(projs, players, plans, rivals,
                                           standings=standings, me=me.name)
    res_resp, _ = LG.compare_plans(projs, players, plans, rivals_opt,
                                   standings=standings, me=me.name)

    L = []
    A = L.append
    A(f"# FPL GW{gw} - {me.name}")
    A("")
    if nxt:
        A(f"**Deadline: {fmt_eastern(nxt['deadline_time'])}**  ·  "
          f"generated {fmt_eastern(datetime.now(UTC))}")
    A("")
    A(f"League: **private mini-league** ({len(mgrs)} managers)  ·  "
      f"squad £{sum(sell.values())/10:.1f}m sell value  ·  bank £{bank/10:.1f}m  ·  "
      f"**{ft} free transfer{'s' if ft != 1 else ''}**")
    A("")

    # --- standings --------------------------------------------------------
    A("## Where the league stands")
    A("")
    A("| | Manager | Pts | Hits | Chips used |")
    A("|---|---|---|---|---|")
    for i, m in enumerate(sorted(mgrs, key=lambda x: -x.total), 1):
        mark = " **←you**" if m.entry == ENTRY_ID else ""
        A(f"| {i} | {m.name}{mark} | {m.total} | {m.hits} | "
          f"{', '.join(f'{c} GW{e}' for c, e in m.chips_used) or '-'} |")
    A("")

    # --- the decision -----------------------------------------------------
    A("## The call")
    A("")
    A("| Plan | Net pts (GW%d-%d) | P(win) rivals static | P(win) rivals respond |"
      % (gws[0], gws[-1]))
    A("|---|---|---|---|")
    gains = {k: compare(players, squad, sols[k], gws) for k in plans}
    ordered = rank_plans({k: res_resp[k].p_win for k in plans},
                         {k: gains[k]["net_gain"] for k in plans})
    for k in ordered:
        r = gains[k]
        A(f"| {k} | {r['net_gain']:+.1f} | {res_static[k].p_win:.1%} "
          f"± {res_static[k].se:.1%} | **{res_resp[k].p_win:.1%}** "
          f"± {res_resp[k].se:.1%} |")
    A("")
    A("The right-hand column is the honest one: it lets each rival take their own "
      "best free transfer before comparing. Freezing their squads while optimising "
      "ours inflates every plan we produce.")
    A("")

    # --- paired significance ---------------------------------------------
    base = "Roll the transfer"
    if base in samples:
        A("### Is the difference real?")
        A("")
        A("Every plan is simulated on identical match outcomes, so these paired "
          "differences are far tighter than the levels above.")
        A("")
        A("| Plan | vs rolling | Verdict |")
        A("|---|---|---|")
        for k in ordered:
            if k == base:
                continue
            d, se = LG.paired_difference(samples, k, base)
            v = "clear" if abs(d) > 2 * se else "**inside the noise**"
            A(f"| {k} | {d:+.2f} ± {se:.2f} | {v} |")
        A("")

    # --- recommended XI ---------------------------------------------------
    best = ordered[0]
    sol = sols[best]
    A(f"## Recommended XI - {best}")
    A("")
    xi = best_xi(players[players["element"].isin(sol.squad)].copy(), f"ep_{gw}")
    xi = xi.sort_values(f"ep_{gw}", ascending=False)
    cap = xi.iloc[0]
    A(f"**Captain: {cap['web_name']}** ({cap[f'ep_{gw}']:.1f} EP)  ·  "
      f"Vice: {xi.iloc[1]['web_name']}")
    A("")
    A("| Pos | Player | £m | EP | P(60+) | Owned by rivals |")
    A("|---|---|---|---|---|---|")
    own = {}
    for r_squad in rivals.values():
        for p in r_squad:
            own[p] = own.get(p, 0) + 1
    for _, r in xi.iterrows():
        c = "(C) " if r["element"] == cap["element"] else ""
        A(f"| {POS[r['et']]} | {c}{r['web_name']} | {r['now_cost']:.1f} | "
          f"{r[f'ep_{gw}']:.2f} | {r['p_long']:.0%} | {own.get(r['element'], 0)}/3 |")
    A("")
    bench = players[players["element"].isin(sol.squad) & ~players["element"].isin(xi["element"])]
    A("Bench: " + ", ".join(
        f"{r['web_name']} ({r[f'ep_{gw}']:.1f})"
        for _, r in bench.sort_values(f"ep_{gw}", ascending=False).iterrows()))
    A("")

    # --- chips ------------------------------------------------------------
    used = me.chips_spent(gw)
    plans_chip = CH.schedule(players, sol.squad, gw, projected_gws=gws,
                             chips_used=used, sell_price=sell, bank=bank,
                             free_transfers=ft)
    if plans_chip:
        A("## Chips")
        A("")
        A("A chip is a stopping decision, not a ranking. Each row compares this "
          "week's value against the *continuation value* of holding: what the best "
          "remaining week in the window is worth in expectation. Play only when "
          "this week clears that bar.")
        A("")
        A("| Chip | This week | Hold-threshold | Call | Best projected week |")
        A("|---|---|---|---|---|")
        for c in sorted(plans_chip, key=lambda x: -(x.value_now - x.threshold)):
            call = "**PLAY**" if c.play_now else "hold"
            A(f"| {CHIP_LABEL.get(c.chip, c.chip)} | {c.value_now:+.1f} pts | "
              f"{c.threshold:.1f} pts | {call} | GW{c.best_known_gw} "
              f"({c.best_known_value:+.1f}) |")
        A("")
        window = plans_chip[0].window
        end = CH.CHIP_WINDOWS[window][1]
        A(f"Window: these expire after **GW{end}**, "
          f"{plans_chip[0].weeks_left} gameweeks from now. A second set unlocks "
          "in the other half of the season.")
        A("")
        notes = [c.note for c in plans_chip if c.note]
        for n in notes:
            A(f"- {n}")
        if notes:
            A("")
        if end > max(gws):
            A(f"**Fixture caveat.** Only GW{gws[0]}-{gws[-1]} are projected. "
              "Double gameweeks, which are what make Bench Boost and Triple "
              "Captain worth playing, are created later by cup progression and "
              "postponements and cannot be seen yet. Weeks beyond the projection "
              "enter the threshold as a distribution, not a schedule, so these "
              "calls must be recomputed as the calendar firms up.")
            A("")

    # --- caveats ----------------------------------------------------------
    A("## Read this before acting")
    A("")
    A("- **Selection bias.** The optimiser picks players with the highest *estimated* "
      "points, and estimation error is part of why they rank top. Realised gains "
      "will run below the projected ones; treat the ranking as more reliable than "
      "the magnitude.")
    A("- **Horizon, not season.** P(win) covers the projected gameweeks plus the "
      f"current gap, not all the way to GW38. It answers \"who is ahead over the next "
      f"{n_gw} weeks\", not \"who wins the £200\".")
    A("- **Ownership carries no penalty.** A player is never sold because rivals own "
      "him. Where a rival's pick also shows up in our XI, it is because he is the "
      "right pick on merit.")
    return "\n".join(L)
