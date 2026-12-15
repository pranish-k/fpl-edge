# fpl-edge

**FPL Edge** is a data-driven decision engine for Fantasy Premier League 2026/27, built to optimise head-to-head decisions in a private mini-league.

Recommends only.
No FPL credentials are stored and nothing is ever posted to the account.

Reports are generated locally from private account data and are not committed.

![fpl report output: ranked transfer plans with P(win) and the recommended XI](docs/demo-report.png)

*Example `fpl report` output. The team, league and numbers are made up for this screenshot.*

## Quickstart

```bash
.venv/bin/fpl sync                  # ingest 10 archive seasons + the live season
.venv/bin/fpl squad                 # your 15, with mini-league ownership
.venv/bin/fpl report --out reports/gw3.md
.venv/bin/fpl validate              # scoring-engine exactness check
.venv/bin/python -m pytest tests/
```

Big calls, with reasons and what would reverse them, are logged in
[DECISIONS.md](DECISIONS.md), along with a per-gameweek season log.

## How it works

Points are a deterministic function of countable match events, so nothing here
regresses on "FPL points" directly. Events are modelled, then composed.

1. **Team strength** - Dixon-Coles bivariate Poisson with the low-score
   correction, fitted by time-weighted maximum likelihood mostly to each
   match's expected goals (weight 0.9) rather than its scoreline. The xG
   weight and decay rate are chosen jointly by walk-forward log-likelihood of
   the actual held-out scorelines (ξ = 0.004, a 173-day half-life), not by
   hand. Promoted sides with no Premier League history are shrunk toward the
   pooled first-season promoted rating.
2. **Minutes** - a three-way categorical: P(0), P(1-59), P(60+). Tuned by
   walk-forward validation: log loss 0.285 against a 0.576 base-rate baseline,
   a 50.5% improvement, with a calibrated reliability curve. Memory is
   deliberately short: a 3-gameweek half-life that runs straight through
   season boundaries, plus a 0.10 penalty for crossing into last season. A
   player's role last season is weak evidence once he has changed club.
3. **Per-90 rates** - Gamma-Poisson empirical Bayes, with prior strength
   estimated by method of moments from cross-player spread, and a
   **quasi-Poisson overdispersion correction**. That correction matters: raw
   defensive-contribution counts are 4.3× overdispersed, and without it a
   single 21-clearance match becomes a defender's career rate.
4. **Simulation** - hierarchical and match-level. Scoreline first, then player
   events conditional on it. Simulating players independently would break the
   correlation structure that P(win) depends on entirely.
5. **Optimisation** - two stages. A MILP maximises expected points over a
   rolling horizon under every real FPL rule and emits a pool of near-optimal
   plans; the simulator then re-ranks that pool by P(win). Expectation is
   linear so it can be a MILP objective; probability is not, so it cannot.

## Design decisions worth knowing

- **Ownership carries zero penalty in the objective.** A commonly-owned player
  cancels out of the score difference and, if elite, is insurance. Selling
  quality to be different loses expected points *and* adds variance in the
  wrong direction. A test asserts that flipping a player from "no rival owns
  him" to "all three own him", with his projection unchanged, does not change
  the recommendation.
- **Common random numbers everywhere.** Every plan and every manager is scored
  on identical simulated match outcomes, so a *difference* has roughly an order
  of magnitude less noise than a level. Reported P(win) always carries its
  Monte Carlo standard error, and differences inside the noise are called ties.
- **Rivals get a best response.** P(win) is reported both with rival squads
  frozen and with each rival taking their own best free transfer. Only the
  second is honest; freezing them overstates our plans by roughly 20
  percentage points.
- **Stable keys.** FPL re-assigns player `element` ids and team ids every
  season. Everything cross-season joins on the career-stable `code`.

## Data

- 10 archive seasons (2016-17 … 2025-26) of per-gameweek player rows.
- The live season pulled per player from the API, filtered to fixtures that
  have actually finished - an unplayed fixture reports `minutes=0`, which is
  indistinguishable from a benching and would poison the minutes model.
- Feature availability differs by season (xG from 2022-23, defensive
  contribution from 2025-26) and is asserted at load time.

## Verification

The scoring engine reproduces **108,687 historical player-gameweeks exactly,
zero mismatches**, across two scoring regimes. The 2026/27 Defensive
Contribution thresholds (DEF 10, MID/FWD 12) were *derived* from data by
residual decomposition, never hardcoded.

Simulator invariants under test: bonus totals 3+2+1 per match, player goals sum
to the sampled scoreline, nobody assists their own goal, teammates correlate
positively, a defender and the opposing forward correlate negatively, and
defensive contribution is capped at 2 points however high the rate goes.
