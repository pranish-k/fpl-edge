"""Command line interface."""
from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from . import squad as squad_mod
from .config import ENTRY_ID, fmt_eastern
from .data import fpl_api
from .data.scoring import POS_NAME
from .data.store import build, live_gameweeks, query, refresh_live

app = typer.Typer(add_completion=False, help="FPL Edge: data-driven FPL decisions.")
console = Console()


@app.command()
def sync(skip_archive: bool = typer.Option(
        False, help="Skip re-ingesting the static archive; the live season is always refreshed.")):
    """Download and validate all data."""
    boot = fpl_api.bootstrap(force=True)
    if skip_archive:
        console.print("[bold]Refreshing the live season...[/bold]")
        refresh_live()
    else:
        console.print("[bold]Ingesting archive seasons and the live season...[/bold]")
        mani = build()
        t = Table("season", "rows", "GWs", "xG", "DC", "validated", "mismatches")
        for _, r in mani.iterrows():
            t.add_row(r["season"], str(r["rows"]), str(r["gameweeks"]),
                      "yes" if r["has_xg"] else "-", "yes" if r["has_dc"] else "-",
                      str(r["scored_rows"]), str(r["scoring_mismatches"]))
        console.print(t)
    console.print(f"Live season stored through GW{live_gameweeks()}.")
    nxt = fpl_api.next_event(boot)
    console.print(f"Live data refreshed. Current GW: [bold]{fpl_api.current_event(boot)}[/bold]")
    if nxt:
        console.print(f"Next deadline: [bold]{fmt_eastern(nxt['deadline_time'])}[/bold] (GW{nxt['id']})")


@app.command()
def squad(event: int = typer.Option(None, help="Gameweek (defaults to current).")):
    """Show your squad with mini-league ownership."""
    boot = fpl_api.bootstrap()
    els = {e["id"]: e for e in boot["elements"]}
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}
    event = event or fpl_api.current_event(boot)

    managers = squad_mod.load_league(event)
    own = squad_mod.ownership(managers)
    me = next(m for m in managers if m.entry == ENTRY_ID)
    n_rivals = len(managers) - 1

    console.print(f"\n[bold]{me.name}[/bold] - GW{event} - "
                  f"£{me.value}m squad, £{me.bank}m bank, {squad_mod.free_transfers()} FT")

    picks = fpl_api.entry_picks(event, ENTRY_ID)["picks"]
    t = Table("", "pos", "player", "team", "£m", "pts", "rivals", "status")
    for p in picks:
        e = els[p["element"]]
        n = own.get(p["element"], 0)
        tag = "(C)" if p["is_captain"] else ("(V)" if p["is_vice_captain"] else "")
        bench = "B" if p["position"] > 11 else ""
        note = e["news"][:34] if e["news"] else ""
        t.add_row(f"{bench}{tag}", POS_NAME[e["element_type"]], e["web_name"],
                  teams[e["team"]], f"{e['now_cost']/10:.1f}", str(e["total_points"]),
                  f"{n}/{n_rivals}", note or e["status"])
    console.print(t)

    lt = Table("rank", "team", "manager", "pts", "hits", "chips")
    for i, m in enumerate(sorted(managers, key=lambda x: -x.total), 1):
        style = "bold cyan" if m.entry == ENTRY_ID else ""
        lt.add_row(str(i), m.name, m.manager, str(m.total), str(m.hits),
                   ",".join(f"{c} GW{e}" for c, e in m.chips_used) or "-", style=style)
    console.print(lt)


@app.command()
def report(
    gw: int = typer.Option(None, help="Gameweek (defaults to the next deadline)."),
    horizon: int = typer.Option(6, help="Gameweeks to look ahead."),
    sims: int = typer.Option(6000, help="Monte Carlo simulations."),
    out: str = typer.Option(None, help="Write the report to this path."),
):
    """Generate the weekly decision report."""
    from .report import build
    md = build(gw=gw, n_gw=horizon, n_sims=sims)
    if out:
        from pathlib import Path
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md)
        console.print(f"written to [bold]{out}[/bold]")
    else:
        console.print(md)


@app.command()
def scan(
    gw: int = typer.Option(None, help="Gameweek (defaults to the next deadline)."),
    horizon: int = typer.Option(6, help="Gameweeks to look ahead."),
    sims: int = typer.Option(6000, help="Monte Carlo simulations."),
    max_transfers: int = typer.Option(5, help="Most transfers to consider (hits allowed)."),
    out: str = typer.Option(None, help="Write the scan to this path."),
):
    """Deep scan: teams, fixtures, players, budget and every transfer plan."""
    from .scan import build
    md = build(gw=gw, n_gw=horizon, n_sims=sims, max_transfers=max_transfers)
    if out:
        from pathlib import Path
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(md)
        console.print(f"written to [bold]{out}[/bold]")
    else:
        console.print(md)


@app.command()
def chips(
    gw: int = typer.Option(None, help="Gameweek (defaults to the next deadline)."),
    horizon: int = typer.Option(6, help="Gameweeks to project."),
    sims: int = typer.Option(3000, help="Monte Carlo simulations."),
):
    """Play-or-hold call for every chip still available in the live window."""
    from .config import ENTRY_ID
    from .data import fpl_api
    from .optimize import chips as CH
    from .project import horizon as project_horizon
    from .squad import free_transfers, load_league, squad_value

    boot = fpl_api.bootstrap()
    cur = fpl_api.current_event(boot)
    gw = gw or (fpl_api.next_event(boot) or {}).get("id") or cur

    players, _ = project_horizon(gw, n_gw=horizon, n_sims=sims)
    me = next(m for m in load_league(cur) if m.entry == ENTRY_ID)
    _, sell = squad_value()
    bank = fpl_api.entry_history()["current"][-1]["bank"]

    plans = CH.schedule(players, list(me.squad), gw,
                        projected_gws=list(range(gw, gw + horizon)),
                        chips_used=me.chips_spent(gw),
                        sell_price=sell, bank=bank,
                        free_transfers=free_transfers())
    if not plans:
        console.print("No chips available in this window.")
        return
    for c in sorted(plans, key=lambda x: -(x.value_now - x.threshold)):
        console.print(str(c))


@app.command()
def serve(port: int = typer.Option(8000, help="Port to listen on.")):
    """View the reports in a browser at http://localhost:PORT."""
    from .serve import serve as run

    console.print(f"Serving reports at [bold]http://localhost:{port}[/bold] (Ctrl+C to stop)")
    run(port)


@app.command()
def validate():
    """Re-run the scoring-engine exactness check over every archived season."""
    mani = query("SELECT season, scored_rows, scoring_mismatches FROM manifest")
    total = int(mani["scored_rows"].sum())
    bad = int(mani["scoring_mismatches"].sum())
    console.print(mani.to_string(index=False))
    console.print(f"\n[bold]{total:,}[/bold] scored player-gameweeks, "
                  f"[bold]{bad}[/bold] mismatches")


if __name__ == "__main__":
    app()
