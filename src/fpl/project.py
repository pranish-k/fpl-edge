"""End-to-end gameweek projection: data -> models -> simulated points."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SEASON
from .data import fpl_api
from .data.history import load_all_fixtures
from .data.scoring import rules_from_bootstrap
from .data.store import live_gameweeks, query
from .models import minutes as M
from .models import rates as R
from .models import simulate as SIM
from .models import team_strength as TS


def live_results(boot: dict) -> pd.DataFrame:
    """Finished matches from the season in progress, keyed by team code."""
    code = {t["id"]: t["code"] for t in boot["teams"]}
    rows = []
    for f in fpl_api.fixtures(ttl=900):
        if not f["finished"]:
            continue
        rows.append({
            "season": SEASON, "event": f["event"], "fixture": f["id"],
            "date": pd.Timestamp(f["kickoff_time"]),
            "home": code[f["team_h"]], "away": code[f["team_a"]],
            "home_goals": f["team_h_score"], "away_goals": f["team_a_score"],
        })
    return pd.DataFrame(rows)


def attach_xg(matches: pd.DataFrame) -> pd.DataFrame:
    """Add each match's home and away expected goals, summed over players.

    Left missing where FPL published no xG: before 2022-23 entirely, and for
    the first 15 gameweeks of 2022-23, where every player row reads zero.
    """
    xg = query(
        "SELECT season, fixture, was_home, "
        "SUM(TRY_CAST(expected_goals AS DOUBLE)) AS xg "
        "FROM player_gw WHERE fixture IS NOT NULL GROUP BY ALL"
    )
    wide = (xg.pivot_table(index=["season", "fixture"], columns="was_home",
                           values="xg", aggfunc="sum")
              .rename(columns={True: "home_xg", False: "away_xg"})
              .reset_index())
    wide.columns.name = None
    out = matches.drop(columns=["home_xg", "away_xg"], errors="ignore").merge(
        wide, on=["season", "fixture"], how="left")
    missing = (out["home_xg"].fillna(0) + out["away_xg"].fillna(0)) <= 0
    out.loc[missing, ["home_xg", "away_xg"]] = np.nan
    return out


def upcoming(boot: dict, event: int) -> pd.DataFrame:
    code = {t["id"]: t["code"] for t in boot["teams"]}
    name = {t["id"]: t["name"] for t in boot["teams"]}
    rows = [
        {"event": event, "home": code[f["team_h"]], "away": code[f["team_a"]],
         "home_name": name[f["team_h"]], "away_name": name[f["team_a"]]}
        for f in fpl_api.fixtures(event=event, ttl=900)
    ]
    return pd.DataFrame(rows)


def fit_team_strength(boot: dict) -> TS.TeamStrength:
    """Ratings from the archive plus this season's results so far.

    Promoted sides have no Premier League history, so they are shrunk toward
    the pooled first-season rating of previously promoted teams rather than
    the league average -- promoted teams are systematically worse than
    average and starting them at par would badly overrate them.
    """
    hist = load_all_fixtures()
    cur = live_results(boot)
    allm = attach_xg(pd.concat([hist, cur], ignore_index=True))
    allm["date"] = pd.to_datetime(allm["date"], utc=True)

    seen_before = set(hist["home"]) | set(hist["away"])
    promoted = [t["code"] for t in boot["teams"] if t["code"] not in seen_before]
    pa, pdf = TS.PROMOTED_ATTACK, TS.PROMOTED_DEFENCE
    return TS.fit(
        allm,
        prior_attack={c: pa for c in promoted},
        prior_defence={c: pdf for c in promoted},
    )


def assert_live_data_fresh(boot: dict) -> None:
    """Fail loudly if the stored live season lags the gameweeks already played.

    The live season is only re-ingested by `fpl sync`. Projecting from a
    stale copy silently fits every model to weeks-old form and minutes, so
    this refuses to run rather than produce a confident, out-of-date report.
    """
    finished = [e["id"] for e in boot["events"] if e["finished"]]
    if not finished:
        return
    stored = live_gameweeks()
    if stored < max(finished):
        raise RuntimeError(
            f"Live-season data is stored through GW{stored}, but GW{max(finished)} "
            "has finished. Run `fpl sync --skip-archive` first."
        )


def player_table(boot: dict, *, history_from: str = "2024-25") -> pd.DataFrame:
    """One row per currently-registered player with rates and minutes."""
    assert_live_data_fresh(boot)
    hist = query(
        f"SELECT * FROM player_gw WHERE season >= '{history_from}' "
        "AND et IS NOT NULL AND code IS NOT NULL"
    )
    rates = R.shrunk_rates(hist, current_season=SEASON)
    mins = M.forecast(hist, boot["elements"], current_season=SEASON)

    team_code = {t["id"]: t["code"] for t in boot["teams"]}
    live = pd.DataFrame([
        {"code": e["code"], "element": e["id"], "web_name": e["web_name"],
         "et": e["element_type"], "team": team_code[e["team"]],
         "now_cost": e["now_cost"] / 10, "selected_by": float(e["selected_by_percent"]),
         "total_points": e["total_points"], "news": e["news"], "status": e["status"]}
        for e in boot["elements"]
    ])

    df = (live
          .merge(rates.drop(columns=["et"]), on="code", how="left")
          .merge(mins.drop(columns=["et"]), on="code", how="left"))

    # Players with no history at all (new signings, youth) get the position
    # prior: they are not assumed to be zero, but they are not assumed good.
    for col in [c for c in df.columns if c.endswith("_p90")]:
        df[col] = df[col].fillna(df.groupby("et")[col].transform("median")).fillna(0.0)
    df["p_none"] = df["p_none"].fillna(0.75)
    df["p_short"] = df["p_short"].fillna(0.15)
    df["p_long"] = df["p_long"].fillna(0.10)
    df["exp_long_minutes"] = df["exp_long_minutes"].fillna(75.0)
    return df


@dataclass
class Projection:
    points: np.ndarray        # [n_players, n_sims]
    players: pd.DataFrame     # aligned with rows of `points`
    event: int
    fixtures: pd.DataFrame
    model: TS.TeamStrength

    def summary(self) -> pd.DataFrame:
        p = self.players.copy()
        p["ep"] = self.points.mean(axis=1)
        p["sd"] = self.points.std(axis=1)
        p["p_haul"] = (self.points >= 10).mean(axis=1)
        p["p_blank"] = (self.points <= 2).mean(axis=1)
        p["ep_per_m"] = p["ep"] / p["now_cost"]
        return p.sort_values("ep", ascending=False).reset_index(drop=True)


def project(event: int | None = None, n_sims: int = 10_000,
            seed: int = 0, history_from: str = "2024-25") -> Projection:
    boot = fpl_api.bootstrap()
    event = event or (fpl_api.next_event(boot) or {}).get("id") or fpl_api.current_event(boot)
    model = fit_team_strength(boot)
    players = player_table(boot, history_from=history_from)
    fx = upcoming(boot, event)

    # Only players whose club actually plays this gameweek can score.
    playing = set(fx["home"]) | set(fx["away"])
    players = players[players["team"].isin(playing)].reset_index(drop=True)

    fx_sim = SIM.sample_scorelines(model, fx, n_sims, seed=seed)
    rules = rules_from_bootstrap(boot)
    pts, _ = SIM.simulate_gameweek(
        SIM.SimInputs(players=players, fixtures=fx_sim, rules=rules),
        n_sims=n_sims, seed=seed,
    )
    return Projection(pts, players, event, fx_sim, model)


def horizon(start: int, n_gw: int = 6, n_sims: int = 3000,
            seed: int = 0, history_from: str = "2024-25") -> tuple[pd.DataFrame, dict]:
    """Expected points per player for each of the next `n_gw` gameweeks.

    Models are fitted once and reused; only fixtures change per gameweek.
    Returns (players_with_ep_columns, {gw: Projection}).
    """
    boot = fpl_api.bootstrap()
    model = fit_team_strength(boot)
    base = player_table(boot, history_from=history_from)
    rules = rules_from_bootstrap(boot)

    out = base.copy()
    projections: dict[int, Projection] = {}
    for k in range(n_gw):
        gw = start + k
        fx = upcoming(boot, gw)
        if fx.empty:
            out[f"ep_{gw}"] = 0.0
            continue
        playing = set(fx["home"]) | set(fx["away"])
        # Blank gameweeks: a club with no fixture scores nothing.
        sub = base[base["team"].isin(playing)].reset_index(drop=True)
        fx_sim = SIM.sample_scorelines(model, fx, n_sims, seed=seed + k)
        pts, _ = SIM.simulate_gameweek(
            SIM.SimInputs(sub, fx_sim, rules), n_sims=n_sims, seed=seed + k
        )
        projections[gw] = Projection(pts, sub, gw, fx_sim, model)
        ep = pd.Series(pts.mean(axis=1), index=sub["code"].values)
        out[f"ep_{gw}"] = out["code"].map(ep).fillna(0.0)
    ep_cols = [f"ep_{start + k}" for k in range(n_gw)]
    out["ep_total"] = out[ep_cols].sum(axis=1)
    return out, projections
