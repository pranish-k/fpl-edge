"""Current squad state and mini-league ownership overlap."""
from __future__ import annotations

from dataclasses import dataclass

from .config import ENTRY_ID, LEAGUE_ID
from .data import fpl_api
from .optimize.chips import CHIP_WINDOWS, CHIPS


@dataclass
class Manager:
    entry: int
    name: str
    manager: str
    total: int
    squad: set[int]
    xi: set[int]
    captain: int | None
    bank: float
    value: float
    chips_used: list[tuple[str, int]]   # (chip, gameweek played)
    hits: int

    def chips_spent(self, gw: int) -> set[str]:
        """Chips already used in the half of the season containing `gw`.

        A fresh set arrives in GW20, so a chip played in the first half must
        not count as gone in the second.
        """
        half = next(((a, b) for a, b in CHIP_WINDOWS.values() if a <= gw <= b), None)
        if half is None:
            return set()
        return {name for name, event in self.chips_used if half[0] <= event <= half[1]}

    def chips_left(self, gw: int) -> list[str]:
        spent = self.chips_spent(gw)
        return [c for c in CHIPS if c not in spent]


def load_league(event: int | None = None, league_id: int = LEAGUE_ID) -> list[Manager]:
    """Every manager in the league, with their squad for the given event."""
    if league_id is None:
        raise RuntimeError("Create src/fpl/private_config.py with ENTRY_ID and LEAGUE_ID")
    boot = fpl_api.bootstrap()
    event = event or fpl_api.current_event(boot)
    standings = fpl_api.league_standings(league_id)

    out = []
    for row in standings["standings"]["results"]:
        eid = row["entry"]
        picks = fpl_api.entry_picks(event, eid)
        hist = fpl_api.entry_history(eid)
        cur = hist["current"]
        caps = [p["element"] for p in picks["picks"] if p["is_captain"]]
        out.append(
            Manager(
                entry=eid,
                name=row["entry_name"],
                manager=row["player_name"],
                total=row["total"],
                squad={p["element"] for p in picks["picks"]},
                xi={p["element"] for p in picks["picks"] if p["position"] <= 11},
                captain=caps[0] if caps else None,
                bank=picks["entry_history"]["bank"] / 10,
                value=picks["entry_history"]["value"] / 10,
                chips_used=[(c["name"], c["event"]) for c in hist["chips"]],
                hits=sum(c["event_transfers_cost"] for c in cur),
            )
        )
    return out


def ownership(managers: list[Manager], me: int = ENTRY_ID) -> dict[int, int]:
    """How many *rivals* own each player."""
    rivals = [m for m in managers if m.entry != me]
    counts: dict[int, int] = {}
    for m in rivals:
        for pid in m.squad:
            counts[pid] = counts.get(pid, 0) + 1
    return counts


def count_free_transfers(history: dict) -> int:
    """Free transfers for the next gameweek, from an entry's history.

    One is granted per gameweek and up to five are kept. In a Wildcard or
    Free Hit week the saved count carries over unchanged: those transfers are
    free anyway, and no extra one is added.
    """
    chips = {c["event"]: c["name"] for c in history["chips"]}
    ft = 0
    for i, row in enumerate(history["current"]):
        if i == 0:
            ft = 1  # the first squad is free to build; one transfer follows it
        elif chips.get(row["event"]) not in ("wildcard", "freehit"):
            ft = min(5, max(0, ft - row["event_transfers"]) + 1)
    return ft


def free_transfers(entry_id: int = ENTRY_ID) -> int:
    """Free transfers available for the upcoming gameweek.

    Reconstructed from transfer history, since the API does not expose it
    for a gameweek that has not started.
    """
    return count_free_transfers(fpl_api.entry_history(entry_id))


def purchase_prices(entry_id: int = ENTRY_ID) -> dict[int, int]:
    """Reconstruct what each currently-held player cost, in FPL tenths.

    The public API does not expose purchase or selling price (that needs
    owner authentication), so we rebuild it: players bought during the season
    are priced from the transfer log, and the original squad is priced at
    season-start cost (now_cost minus cost_change_start).
    """
    boot = fpl_api.bootstrap()
    start_cost = {
        e["id"]: e["now_cost"] - e["cost_change_start"] for e in boot["elements"]
    }
    bought: dict[int, int] = {}
    for t in sorted(fpl_api.entry_transfers(entry_id), key=lambda x: x["event"]):
        bought[t["element_in"]] = t["element_in_cost"]
        bought.pop(t["element_out"], None)
    event = fpl_api.current_event(boot)
    held = [p["element"] for p in fpl_api.entry_picks(event, entry_id)["picks"]]
    return {pid: bought.get(pid, start_cost[pid]) for pid in held}


def selling_price(purchase: int, now: int) -> int:
    """FPL sell value: you keep only half of any rise, rounded down to 0.1m."""
    if now <= purchase:
        return now
    return purchase + (now - purchase) // 2


def squad_value(entry_id: int = ENTRY_ID) -> tuple[int, dict[int, int]]:
    """Total selling value of the squad, and per-player selling prices."""
    boot = fpl_api.bootstrap()
    now = {e["id"]: e["now_cost"] for e in boot["elements"]}
    pur = purchase_prices(entry_id)
    sell = {pid: selling_price(p, now[pid]) for pid, p in pur.items()}
    return sum(sell.values()), sell
