# Decision log

Big calls only, with the reason and what would reverse them.
A decision belongs here if reversing it would change the model's answers, cost real money, or take more than an afternoon to undo.
Routine implementation choices live in the code and its docstrings, not here.

Two sections: **design decisions** (how the engine works) and the **season log** (what we actually did each gameweek and what happened).

---

## Design decisions

### D1. Recommend only, never act
**Date:** 2026-08-29 · **Decided by:** Pranish

No FPL credentials are stored and nothing is ever posted to the account.
Every endpoint used is public and read only.
The engine produces a report; a human clicks.

**Why:** an automated agent with account access can lose the season in one bad request, and the value here is in the analysis, not the clicking.

**Would reverse if:** never, without an explicit new decision.

---

### D2. CLI plus Markdown report, not a notebook or a web app
**Date:** 2026-08-29 · **Decided by:** Pranish

`fpl report` writes a Markdown file to `reports/`.
Notebooks exist for exploration only and are never in the decision path.

**Why:** the weekly output is a document to read and act on, not an interface to operate.
A report is diffable, reviewable after the fact, and cannot silently depend on hidden cell state.

---

### D3. Optimise for a private mini-league, not global rank
**Date:** 2026-08-29

The target is a locally configured private mini-league, not global rank.
The opposition is pulled from the API at runtime and simulated directly.

**Why:** these are different mathematics.
Global rank rewards template safety; a four-person field is a head to head where the variance of the *score difference* is what matters, and that is computable exactly because we can see every rival's team.

---

### D4. Report expected points and P(win) side by side
**Date:** 2026-08-29 · **Decided by:** Pranish

Both objectives are reported for every plan, and disagreement between them is flagged rather than resolved silently.

**Why:** they genuinely differ.
When behind, the P(win)-maximising play takes variance the EV-maximising play refuses.
Collapsing them to one number hides the choice being made.

---

### D5. Never sell a player because rivals own him
**Date:** 2026-08-29 · **Decided by:** Pranish · **Enforced by test**

Rival ownership carries zero direct penalty in the objective.
Ownership enters only through the correlation term in the P(win) simulation.

**Why (Pranish's words):** "some players are just worth the money and are worth having because they are good, and so we dont get left behind."
Mathematically he is right: a commonly-owned player cancels out of the score difference, so he is neutral, and if he is elite he is also insurance.
Selling quality to be different loses expected points *and* adds variance in the wrong direction, which is strictly worse on both axes.

**Enforcement:** `tests/test_objective.py::test_recommendation_ignores_rival_ownership` flips a player from "no rival owns him" to "all three own him" with his projection unchanged, and fails the build if the recommendation moves.

**Would reverse if:** never. This is a hard constraint, not a preference.

---

### D6. Model countable events, then compose them into points
**Date:** 2026-08-29

Nothing regresses on "FPL points" directly.
Goals, assists, minutes, saves, cards and defensive contributions are modelled, and points are computed from them by the scoring engine.

**Why:** points are a deterministic function of events, so regressing on them throws away structure and makes every projection unexplainable.
It also means a mid-season scoring-rule change is a one-line edit rather than a retrain.

---

### D7. Join everything on the stable `code`, never on `element`
**Date:** 2026-08-29 · **Found by debugging**

FPL reassigns `element` and team ids every season.
All cross-season joins use the career-stable `code` key.

**Why:** joining history on `element` silently merges different players.
It had a goalkeeper rated as a forward before this was caught.
Team names differ too ("Ipswich" versus "Ipswich Town"), so teams join on team `code` for the same reason.

---

### D8. Derive the Defensive Contribution thresholds, never hardcode them from memory
**Date:** 2026-08-29

Every non-DC scoring component is reconstructed and the residual is read, over all 11,498 player-gameweeks of 2025-26.
Result: **DEF 10+, MID/FWD 12+**, with perfect separation and zero violations.

**Why:** a remembered rule is an unverified rule.
The same residual decomposition also established that DEF counts tackles plus CBI while MID and FWD additionally count recoveries.

---

### D9. Defensive Contribution is a threshold probability, not a mean
**Date:** 2026-08-29

Score `P(DC count >= threshold) x 2` by integrating the negative-binomial count over the threshold.

**Why:** the points are a step function, so `expected count x 2` is simply wrong.
It matters more than it sounds: the best defensive defenders average about 9.8 DC90 against a threshold of 10, so DefCon is near a coinflip even for the best of them.
Under 2026/27's defence-skewed scoring, mispricing this mismprices the whole defence.

---

### D10. Quasi-Poisson overdispersion correction on all counting rates
**Date:** 2026-08-29 · **Found by debugging**

Counts and exposure are both divided by an estimated Pearson dispersion phi before shrinkage.

**Why:** Egan, a £4.0m Hull defender, projected at 5.56 EP, above Gabriel at £8.0m, because one 21-clearance match became his career rate.
Measured dispersion: defensive contribution **4.3x** Poisson, BPS **12x**, xG and xA **1.0x** (already smoothed; that reading was the floor, see D22).
After the correction his DC rate fell from 14.2 to 6.9 and the top ranks went to players with real evidence behind them.

**Would reverse if:** never, but phi is re-estimated from data each run rather than fixed.

---

### D11. Simulate hierarchically at match level, with common random numbers
**Date:** 2026-08-29

Sample a scoreline from the Dixon-Coles joint distribution first, then allocate player events conditional on it.
All plans and all four managers are evaluated on the same draws.

**Why:** player outcomes within a match are strongly correlated.
A defender's clean sheet is the same event as his goalkeeper's, and opposing attackers are negatively correlated with both.
P(win) depends entirely on the variance of score differences, so independent per-player simulation produces confidently wrong answers even with perfect means.
Common random numbers make every comparison paired, which shrinks the standard error of a *difference* by roughly an order of magnitude and is the only reason the simulator can resolve the one-to-two point gaps that actually decide transfers.

---

### D12. Two stages: MILP for expectation, simulation for probability
**Date:** 2026-08-29

Stage 1 is a MILP maximising discounted expected points, emitting a pool of top-K near-optimal squads via no-good cuts.
Stage 2 re-ranks that pool by simulated P(finish first of four).

**Why:** expected points are linear in the selection variables and so can be a MILP objective.
P(win) is a non-separable function of the whole squad's joint distribution and **cannot** be.
Putting it in the solver would be incoherent, so the two are separated rather than fudged.

---

### D13. Rivals best-respond; their squads are never frozen
**Date:** 2026-08-29 · **Found in review**

Each rival takes their own best free transfer before any comparison is made.

**Why:** comparing our optimised squad against static rivals is a rigged fight.
It inflated the top plan from 54.9% to a real 33.2% P(win), a 22 percentage-point overstatement.
The report shows both columns and says plainly which one is honest.

---

### D14. Terminal value term in the MILP objective
**Date:** 2026-08-29

The squad still held at the end of the horizon is valued at a discounted weight.

**Why:** a finite horizon makes the solver dump quality in the final modelled gameweek, because nothing after it counts.
Without this term the optimiser recommends selling its best players for a one-week gain.

---

### D15. Chips are an optimal-stopping problem, not a ranking
**Date:** 2026-08-29

Each week compares this week's chip value against the continuation value of holding, by backward recursion `W_g = E[max(V_g, W_g+1)]`.
Values are drawn lognormal.

**Why:** you never know the best gameweek at the moment you must decide, so "play it on the best week" is not an implementable rule.
Lognormal rather than normal because chip values are positive and right skewed, a double gameweek being large upside with no matching downside; a normal draw puts mass below zero and understates exactly the tail that makes holding worthwhile.

---

### D16. Chip values persist across weeks, so the calendar is discounted
**Date:** 2026-08-29 · **Found before shipping**

`PERSISTENCE` collapses remaining gameweeks to effectively independent draws: wildcard 0.90, Free Hit 0.25, Bench Boost and Triple Captain 0.15.

**Why:** the first implementation treated 16 remaining gameweeks as 16 fresh draws and produced a wildcard hold-threshold of 107 points against a value of 45, which would have counselled holding the chip forever.
If your squad needs rebuilding this week it still needs rebuilding next week.
Bench Boost and Triple Captain really are close to independent, because they are driven by that week's fixtures, which is why their persistence is low.

---

### D17. Chip and wildcard values are reported in real points
**Date:** 2026-08-29 · **Found before shipping**

Wildcard value is re-scored through `squad_points`, not read off the MILP objective.

**Why:** the MILP objective mixes a bench weight, a gameweek decay and a terminal term, so its units are not points and its differences must never be shown to a human as such.
`evaluate.py` exists precisely to re-score plans the way they will actually be played.

---

### D18. Filter history to finished fixtures before fitting minutes
**Date:** 2026-08-29 · **Found by debugging**

Only fixtures marked `finished` or `finished_provisional` enter the minutes model.

**Why:** an unplayed fixture appears in history with `minutes=0`, which is indistinguishable from a benching.
Mid-gameweek this made the model read "everybody got dropped": Dewsbury-Hall came out 46% likely not to play immediately after scoring 11.

---

### D19. All times US Eastern, via `zoneinfo`
**Date:** 2026-08-29 · **Decided by:** Pranish

UTC is stored; Eastern is rendered at display time.

**Why:** a fixed offset breaks on 2026-11-01, when Eastern goes from EDT to EST and every Friday deadline moves from 1:30 PM to 12:30 PM.
Covered by `tests/test_time.py`.

---

### D20. Different training windows per model, asserted at load time
**Date:** 2026-08-29

Team strength uses all 10 archive seasons of results.
xG-based rate models use 2022-23 onward, because that is when xG, xA and xGC first appear.
Defensive contribution is newer still.

**Why:** feature availability differs by season, and silently training on nulls is worse than training on less data.
The manifest asserts availability per season so this fails loudly instead of quietly.

---

### D21. Minutes memory decays per gameweek through season boundaries
**Date:** 2026-11-09 · **Found by debugging** · **Tuned by walk-forward**

Every past gameweek is weighted by how many gameweeks ago it was, counted straight through the summer, times a 0.10 penalty per season boundary crossed.
Half-life 3 gameweeks.
Previously the whole of last season was weighted flat, with no recency inside it.

**Why:** N.Jackson started nine straight games for Villa and still came out 40% likely not to play, because FPL listed him at Chelsea for all of 2025-26 while he was on loan abroad: 38 zero-minute weeks, each counted as fully as last May.
The new scheme beat the old on every split: log loss 0.295 vs 0.314 on 2025-26, and 0.328 vs 0.352 on 2026-27 GW3-10, which was not used for tuning.
Season penalties of 0.05 and 0.10 tie; 0.10 is kept as the slightly better out-of-sample value.
The Dirichlet prior was cut from 1.0 to 0.5 pseudo-matches at the same time: at 1.0, nailed starters were predicted at 0.81 to play 60+ and did so 0.88 of the time; at 0.5 it is 0.85 against 0.85, and log loss falls further to 0.285 and 0.316.

**Would reverse if:** a re-run of `scripts_tune_minutes.py` stops favouring it.

---

### D22. Dispersion floor lowered from 1.0 to 0.1
**Date:** 2026-11-09 · **Found in calibration**

The quasi-Poisson phi from D10 is now allowed below 1.

**Why:** xG and xA are smoothed probabilities, not counts, and measure at about **0.34x** and **0.18x** Poisson variance.
Clamping them to 1 discounted each match of attacking evidence three to five times over, and shrank every attacker toward his position mean.
Walk-forward, realised midfielder xG/90 varied 2 to 2.5 times as much as predicted (regression slope about 2.4); after the change the slope is 1.1 to 1.5 and squared error falls 15 to 20%.
The top decile of attacking midfielders had been projected at 0.25 xG/90 against a realised 0.34.

**Would reverse if:** forwards, which are a small and noisy sample at 16 to 32 players per split, show a consistent calibration loss across a full season.

---

### D23. Team strength is fitted mostly to xG, with faster decay
**Date:** 2026-11-09 · **Tuned by walk-forward**

The Dixon-Coles likelihood is a 0.9 / 0.1 blend of a Poisson quasi-likelihood on each match's expected goals and the usual likelihood on its scoreline.
Matches without xG (before 2022-23 GW16) use the scoreline alone.
The decay rate rose from 0.002 to 0.004 per day, a 173-day half-life instead of 347.

**Why:** goals are a noisy read of how a team played, so the goals-only model was slow to see real changes.
At GW10 it still rated Villa 7th, Chelsea 5th and Newcastle 10th while all three had a negative xG difference this season, and rated Bournemouth and Forest mid-table on clearly positive ones.
Scored on the *actual* held-out scorelines, refitting every 3 gameweeks over 2023-24 to 2026-27, the blend beat goals alone in every season: 0.038 nats per match overall, and 0.22 on 2026-27 so far.
Weights 0.9 and 1.0 tie; 0.9 keeps a little of the finishing signal xG leaves out.
The promoted-side priors were re-derived under the new fit (attack -0.155, defence 0.298).

**Would reverse if:** a re-run of `scripts_tune_xi.py` stops favouring a high xG weight.

---

### D24. Records against an opponent are shown, not modelled
**Date:** 2026-12-14 · **Tested by walk-forward**

The scan shows how each player has done against his next four opponents, for both our squad and the rivals' main threats.
None of it feeds the projections or the transfer plans.

**Why:** "he always scores against them" is tempting, so it was tested rather than assumed (`scripts_test_h2h.py`).
Over 17,127 starts since 2019-20 with at least three earlier meetings, points above expectation against a club had a correlation of -0.01 with the next meeting, once the player's own level and the opponent's strength were removed.
The best 10% of records had beaten expectation by 3.2 points a match, and beat it by 0.0 the next time.
Forwards with five or more meetings show a faint positive signal (0.08, standard error 0.04, 549 matches), which is too weak and too small a sample to act on.
Good records mostly describe good players facing weak teams, which the model already prices in.

**Would reverse if:** the forwards' correlation holds at 0.08 or more once the sample roughly doubles.

---

### D25. Every plan is compared with each rival, frozen and replying
**Date:** 2026-12-14

The scan gives our projected edge over each rival for the gameweek three ways: no moves by anyone, our plan against their current squad, and our plan against their best use of the free transfers they really have.
It also names the best captain the top rival does not own, with what that choice costs on average and what it adds to the chance of a big win.

**Why:** freezing rivals overstates us, and assuming they all play perfectly understates us, so both ends are shown.
The bold captain is information, not the default.
With many gameweeks left, giving up average points for a little more spread lowers the chance of catching the leader.

**Also fixed here:** saved free transfers now carry over unchanged through a Wildcard or Free Hit week, and chips used in the first half no longer count as spent after GW20.

---

## Open questions

- **Chip windows GW20-38 cannot be scheduled yet.** Double gameweeks are what make Bench Boost and Triple Captain worth playing, and they are created later by cup progression and postponements. Second-window chips currently enter as a prior on double-gameweek frequency, not a schedule, and must be recomputed as the calendar firms up.
- **The baseline backtest has not been run.** The plan set this as the gate before acting: beat the template team, FPL's own `ep_next`, and raw points per million over a simulated season. Until then the recommendations are unvalidated against alternatives.
- **Backtests are optimistic on minutes.** Historical injury and `chance_of_playing` snapshots were never archived, so any backtest sees availability information that was not available at the time.
- **Selection bias is not corrected, only disclosed.** The optimiser picks players with the highest *estimated* points, and estimation error is part of why they rank top, so realised gains will run below projections. Treat the ranking as more reliable than the magnitude.

---

## Season log

One row per gameweek: what was recommended, what was actually done, and what it returned.
Fill in the outcome after the gameweek settles, so the log records real calibration rather than intentions.

### GW1
**Score:** 41 · **Transfers:** none · **Chip:** none

Played before the engine existed.

### GW2
**Score:** 28 (live at time of writing) · **Transfers:** Wirtz to Dewsbury-Hall, Isidor to Gonzalo · **Hit:** -4 · **Chip:** none

Taken before the engine existed.
Dewsbury-Hall returned 11, so the hit paid for itself.
Standing after: 3rd of 4 on 65, eight behind the leaders, and the whole gap is the hit while all three rivals spent zero.

### GW3
**Deadline:** Fri Sep 4, 2026, 1:30 PM EDT · **Status:** recommended, not yet acted on

First gameweek decided by the engine.

**Recommendation:** Dewsbury-Hall to Egan, Herrington to Giles, Ouattara to Szoboszlai.
Three transfers, one free, so a **-8 hit**.
Net +26.4 points over GW3-8; P(win) 34.8% with rivals responding, against 11.5% for rolling the transfer.
Captain Haaland, vice Guehi.

**Chips:** hold all four. Nothing clears its threshold with 16 weeks left in the window.

**The tension to weigh:** the plan's own rule is that hits clear a higher bar in a four-person field, and the -8 sits against that.
The one-transfer plan (Ouattara to Egan, +14.2 net, no hit) is the conservative read of the same model.
The case for the aggressive version is that Ouattara and Herrington are £4.0m non-players, so the XI is currently forced to field João Pedro at 2.4 EP.

**Note:** two of the three rivals independently want Egan too.
Per D5 that changes nothing. It is confirmation he is correct, not a reason to avoid him.

**Outcome:** _to fill in after the gameweek_
