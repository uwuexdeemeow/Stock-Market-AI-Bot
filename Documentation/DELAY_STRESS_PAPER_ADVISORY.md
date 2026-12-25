# One-Day-Delay Stress: Paper-Only Advisory (2026-09-26)

## What happened

Daily Paper Trading run #298 (2026-09-25) was safety-blocked with
`execution_stress_review_failed`. Commit `cfa0723` made the execution stress
test use the **complete** approved configuration, including the per-regime
weights. Before that commit, the test had been stressing a slightly
different portfolio. With the real portfolio, every one-day-late scenario
loses the 2023–2026 edge over QQQ:

| Scenario | 2023–2026 alpha vs QQQ | Full-history alpha vs QQQ |
|---|---|---|
| base | +41.7% | +3146% |
| delay_1d | −8.2% | +2298% |
| delay_1d + 10 bps | −11.1% | +2116% |
| delay_1d + 25 bps | −15.4% | +1859% |

The history-based gate is very unlikely to pass again unless the strategy
changes, so the block would effectively be permanent.

## Decision (owner-approved "option 4")

1. **Paper trading continues** with this known weakness shown as a loud
   warning, so forward evidence keeps accumulating.
2. **A delay-robust replacement is researched** in parallel (see the plan
   below).
3. **Real capital stays blocked** until a strategy passes every stress
   scenario outright.

## Exactly what was relaxed (and what was not)

`robustness_review.py` treats a failed stress row as a *paper advisory*
only when **all** of these are true:

- the row is a delayed-entry scenario (`entry_delay_days > 0`);
- its only failed gate is `holdout_2023_2026_vs_qqq_pass`;
- its full-history alpha versus QQQ **and** the SPY/QQQ blend is still positive.

Everything else still blocks paper orders: base and cost-only scenarios,
any other failed gate, negative full-history alpha, a stressed drawdown
worse than −35%, and missing or mismatched reports.

Advisory rows:

- are listed in `execution_stress_review.paper_advisory_scenarios`;
- set `execution_stress_review.capital_approval_pass = false`;
- add `execution_stress_capital_evidence_incomplete` to the validation
  bundle's reasons and make `capital_approval_eligible` false;
- print a `PAPER-ONLY advisory` warning annotation on every run
  (`robustness_snapshot_gate.py`).

**Key term — "paper advisory":** a warning that is recorded and shown but
does not stop simulated (paper) orders. It can never count as permission to
trade real money.

## Activating it (owner step)

`robustness_review.py` and `validation_bundle.py` both sit in the reviewed
paper release. After you review and commit the change, re-freeze the
release, otherwise the daily run refuses to trade:

```bash
python -m pytest -q
git add robustness_review.py robustness_snapshot_gate.py validation_bundle.py \
    tests/test_medium_gap_fixes.py Documentation/DELAY_STRESS_PAPER_ADVISORY.md
git commit -m "Paper-only advisory for one-day-delay holdout stress"
python paper_validation_epoch.py --freeze-current
python paper_validation_epoch.py --check-lock
git add paper_version_lock.json && git commit -m "Freeze delay-advisory paper release" && git push
```

`--freeze-current` keeps the current epoch start. The trading logic did not
change, only the rule that decides whether the gate blocks. If you would
rather start a clean evidence period, run
`python paper_validation_epoch.py --invalidate-current --reason delay_stress_advisory`
instead.

## Replacement research plan

The rules below are fixed **before** running anything, so the results
can't steer the search:

- **Why the incumbent is fragile:** nested walk-forward selection never
  looks at late fills. It picks configurations that are tuned to the
  exact entry day.
- **Hypothesis:** configurations that are more diversified and trade less
  (the `--low-turnover-grid`: overlay 0.25/0.50, broader shapes) keep more
  of their edge when fills arrive a day late.
- **Selection:** outer years up to 2022 only, using the existing inner
  selection and approval rules. Don't publish a live config during
  research.
- **Acceptance:** every scenario in `core_satellite_execution_stress.py`
  must pass outright, **with no advisories**, plus the unchanged
  survivorship, feature-health and factor-decay checks. 2023–2026 has
  already been seen, so treat it as a diagnostic, not a clean holdout.
- **If nothing passes:** record the rejection and keep the incumbent on the
  paper advisory. Don't widen the grid in response to results.

- **Delay-aware selection (added 2026-09-26):** every inner fold is also
  replayed with fills one trading day late, and the candidate keeps the
  **worse** of its two scores (lower alpha, higher turnover). Candidates that
  need perfect timing lose inside the selector, before the final stress
  test ever sees them. TQQQ candidates are rejected in this mode, because
  the TQQQ engine can't replay late fills.

```bash
python core_satellite_nested_walkforward.py --low-turnover-grid --end-year 2022 \
    --selection-entry-delay-days 1 --no-publish-live-config \
    --output-prefix wf_delay_robust_lowturnover_20260926
```

The Colab notebook (`Colab/stockbot_walkforward.ipynb`) already uses these
settings. The notebook checks out the exact commit recorded in the data
snapshot. Make the snapshot with `python prepare_colab_walkforward.py`
**after** this change is pushed, otherwise Colab runs the old code without
the flag.

## Result: delay-aware low-turnover run (2026-09-26) — REJECTED

Run `wf_delay_robust_lowturnover_20260926` finished on Colab. The result
was unpacked into `Colab/result_20260926/signals/`. The delay flag was active:
every fold has `selection_entry_delay_days = 1`.

- **Folds:** 10 of 10 valid (outer years 2013–2022), no fallback folds.
- **Out-of-sample (OOS) performance:** 714.8% compound return, mean Sharpe
  1.41, beat QQQ in 9 of 10 years, mean alpha vs QQQ +7.3%, worst drawdown
  -16.6%.
- **Leading family:** `score=regime_adaptive, shape=top3,
  weighting=sticky_score, risk=off, tqqq=0` (chosen in 6 of 10 folds).
- **Inside the selector:** in each fold, 32 of the 64 candidates were
  TQQQ-based and were dropped because TQQQ can't replay late fills. Another
  20 failed the cost-stress gate, which left 12 valid configs.

**Approval: NOT approved** by the unchanged walk-forward approval rules:

1. `selector_alpha_correlation = -0.531` (must be > 0). A higher inner
   score went with *lower* OOS alpha vs QQQ, so the selector's ranking
   doesn't predict results.
2. `selector_sharpe_uplift = -0.258` (must be >= 0). The selector did worse
   than the frozen baseline (mean OOS Sharpe 1.41 vs 1.67).

The analyzer also flagged concentration vulnerability (FAIL): years with a
more concentrated portfolio had mean alpha of +2.3%, versus +12.4% in years
with a less concentrated one.

The `medium_risk_review` block inside the result JSON was copied from the
snapshot's existing logs. It describes the **incumbent**, not this
candidate, so it is not evidence for this candidate.

**Decision:** rejected. The incumbent stays on the paper advisory. Per the
fixed plan, the grid will not be widened in response to this result.

## Diagnostic: rebalance-day ("timing") luck (2026-09-26)

**Question:** is the one-day-delay failure really about late fills, or about
*which day* the 20-day rebalance calendar happens to fall on?

**Method:** the incumbent config was run 40 times on the current local data:
the 20-day calendar started on each of the 20 possible first days (offsets
0–19), each with on-time fills and with fills one day late. Every run ended on
the same date (30 sessions before the data ends, so all labels are complete).
Nothing was selected or tuned. Script and raw output:
`research_evidence/phase_luck_20260926/`.

| 2023–2026 alpha vs QQQ | min | median | mean | max | negative |
|---|---|---|---|---|---|
| on-time fills | −72.2 | +26.5 | +21.4 | +74.2 | 5 of 20 |
| one day late | −63.0 | +27.6 | +19.4 | +68.4 | 6 of 20 |

- The **start day** moves the 2023–2026 result by about 146 points.
- A one-day **delay** costs only about 2 points on average at the same start
  day.
- Offset 0 is +57.7 on time and +8.1 late. It is ranked 6th of 20, so the
  official stress row compares a lucky day with a less lucky one.

**Key term — "timing luck":** with only 3 stocks held for 20 days and traded
on one fixed calendar, the result depends heavily on which days you happen to
trade. The late-fill stress test mostly measures that luck, not a real
weakness in fill timing.

## Hypothesis H-tranche (pre-registered 2026-09-26, before any tranche run)

**Hypothesis:** splitting the incumbent into 4 *tranches* removes most of the
timing luck, and the resulting book passes the one-day-delay stress on merit.
Each tranche holds 25% of capital with the unchanged incumbent config, and the
tranches rebalance 5 sessions apart.

**Key term — "tranche":** a slice of the portfolio. Four slices each
rebalance every 20 days, but on different days (day 0, 5, 10, 15), so no single
day decides the result. The signal, shape and costs don't change. Only the
calendar is spread out. This also spreads the book over up to 12 names
instead of 3, which addresses the concentration FAIL above.

**Nothing else changes:** no new grid, no selector, no threshold changes. The
config is the incumbent's, fixed in advance.

### Step 1 — preview (research only, no locked file touched)

A 4-tranche book is approximated by averaging the equity of single-calendar
runs at offsets {k, k+5, k+10, k+15}. Each slice starts at 25% and drifts;
there is no netting between slices, so costs are slightly overstated
(conservative). This is done for k = 0–4 (the 5 distinct tranche calendars),
on time and one day late: 10 books.

**Preview passes only if both are true:**

1. all 10 books have positive 2023–2026 alpha vs QQQ, **and**
2. the spread (max − min) of 2023–2026 alpha vs QQQ across the 5 on-time
   books is under 73 points (half the single-calendar spread of 146).

2023–2026 has been seen before, so this is a diagnostic, not a clean holdout.

### Step 2 — only if the preview passes (owner decision needed)

Tranche support must be added to `core_satellite_alpha.py`, which is a
**locked** file, so the owner must agree before it is built. After that, the
tranche config goes through the unchanged gates: nested walk-forward in fixed
mode (outer years to 2022), `core_satellite_execution_stress.py
--candidate-json`, and the survivorship audit. Acceptance is as before: every
stress scenario must pass outright, with no advisory.

### If the preview fails

Record the rejection here. Conclusion: the incumbent's 2023–2026 edge can't
be separated from timing luck. The incumbent stays on the paper advisory, and
the next research step is a new signal, not a new grid.

### Result: H-tranche preview (2026-09-26) — REJECTED

Run with `research_evidence/phase_luck_20260926/tranche_preview.py`; the raw
output is in `tranche_preview.json` in the same folder. Data ends 2026-08-12.

| Tranche calendar k | 2023–2026 alpha vs QQQ, on time | one day late | 2013–2022 alpha vs QQQ, on time |
|---|---|---|---|
| 0 (offsets 0/5/10/15) | +12.1 | −2.7 | +647 |
| 1 (1/6/11/16) | +2.7 | +4.8 | +635 |
| 2 (2/7/12/17) | +10.2 | +7.8 | +790 |
| 3 (3/8/13/18) | +4.9 | −3.1 | +712 |
| 4 (4/9/14/19) | −12.4 | +3.7 | +569 |

- Rule 2 (spread under 73 points): **passed**, 24.6 points. Tranches do
  remove most of the timing luck.
- Rule 1 (all 10 books beat QQQ over 2023–2026): **failed**. 3 of 10 are
  negative.

**What this means:** with the timing luck averaged out, the incumbent's
2023–2026 edge over QQQ is small, about +3 points in the median book over
roughly 3.6 years, and not reliably positive. 2013–2022 alpha stays large in
every book, so the edge has faded recently. The failing delay row was mostly
timing luck on top of a thin recent edge.

**Known limit (not a reason to re-run):** the preview slices drift from 2010
without re-balancing between them. By 2023 the book leans toward whichever
slice had grown most. A real tranche engine would behave the same way unless
it re-balanced slices, which is a different design.

**Decision:** H-tranche rejected by its pre-registered rule. The incumbent
stays on the paper advisory. Tranche support will **not** be added to the
locked engine for this hypothesis. Next research step: a new signal, or
refreshing the existing one for the recent regime, pre-registered here
before any run. Not a wider grid.

## Hypothesis H-bakeoff (pre-registered 2026-09-26, before any run)

**Owner request:** "find which is the best" of the ideas in
`Documentation/SIGNAL_IDEAS_2026-09-26.md`. This section fixes the test and
the rule for "best" **before** anything is run. Script:
`research_evidence/signal_bakeoff_20260926/signal_bakeoff.py` (tests:
`tests/test_signal_bakeoff.py`, fake data only).

**Question:** which new stock-overlay signal best survives timing luck and
one-day-late fills?

**What stays fixed for every idea:** the incumbent's ETF core, regime switch,
overlay size per regime, 20-day holding, exit-rank floor, costs and cost
stress. Only the overlay's score, and the basket, change.

| Idea | Role | Score | Basket |
|---|---|---|---|
| A | candidate | average daily rank of `factor_mom_12_1` and `factor_resid_mom_sector_12_1` | top 10, equal weight, max 2 per sector |
| B | candidate | each year, features re-chosen from a fixed pool of 28 using only data whose one-day-late 20-day label ended before that year: late IC \|t\| ≥ 2, same sign as on-time IC, keeps ≥ half of it, max 8 | top 10, equal weight, max 2 per sector |
| C | candidate | 11 sector ETFs: average rank of 6-month and 12-1 month return; ETFs below their 200-day average can't be picked | top 3 ETFs, equal weight |
| R0 | control | incumbent, unchanged | top 3, sticky score |
| R1 | control | incumbent score | top 10, equal weight |
| E | control | no overlay (overlay gross 0 in every regime) | none |

**Idea D (earnings drift) is excluded before running:** `settings.py` has
`USE_EARNINGS_DATA = False`, so the local feature files hold placeholder
earnings values, not history. It can't be tested honestly.

**Runs:** each idea 40 times: calendar start offsets 0–19, each on time and
one day late. Same end date for every run (30 sessions before the data ends).

**Decision window:** 2013–2022 alpha vs QQQ. 2023–2026 is printed as a
diagnostic only and decides nothing.

**A candidate is eligible only if all are true:**

- G0: all 40 runs finished with data;
- G1: every one of the 40 runs beats QQQ over 2013–2022;
- G2: on-time spread (max − min over the 20 start days) is under 73 points;
- G3: mean delay cost (on-time minus late at the same start day) is at most 5 points;
- G4: median late alpha is above control E's (stock picks must add value).

**Best:** the eligible candidate with the highest median one-day-late alpha.
**Survivorship tie rule:** if C is eligible and its median late alpha is at
least half of the best eligible stock idea's (A or B), C is chosen instead,
because its history has no survivorship bias and A/B's does.

**If no candidate is eligible:** record "no winner"; the incumbent stays on
the paper advisory.

**What "best" does NOT mean:** it is not approval. The winner still has to go
through the unchanged gates (fixed-mode nested walk-forward to 2022,
`core_satellite_execution_stress.py --candidate-json`, survivorship audit),
and adding its score to the locked engine needs the owner's agreement first.

**How to run (project computer, which has `data/`):**

```bash
python refresh_etf_data.py --symbols XLK XLY XLF XLV XLE XLI XLP XLU XLRE XLB XLC --refresh
python research_evidence/signal_bakeoff_20260926/signal_bakeoff.py
```

It makes 240 engine runs (about 20 minutes on a cloud machine) and writes
`research_evidence/signal_bakeoff_20260926/signal_bakeoff.json`.

**Dry run (2026-09-26, fake data, no result):**
`python research_evidence/signal_bakeoff_20260926/dry_run_fake_data.py` copies
the project to a temporary folder, fills it with random prices, and runs the
bake-off with `--offsets 2`. It passed: all 24 engine runs finished and every
candidate was judged. It only proves the pipeline runs; random prices say
nothing about which idea is best. The real `data/` folder is never touched.
`--offsets 2` is a quick smoke test only; its output says
`valid_full_test: false` and must not be judged.

### Result: H-bakeoff (2026-09-26) — NO WINNER

Run on the project computer after refreshing the 11 sector ETFs, with the
engine as of `main` 4e4661f (includes the M3/M4 cost and daily-drawdown
changes). Full test: 20 start days × on time/late, 240 runs, data to
2026-08-12. Raw output: `research_evidence/signal_bakeoff_20260926/signal_bakeoff.json`.

Alpha vs QQQ in % points, added up over the decision window 2013–2022.
2023–2026 is a diagnostic only.

| Idea | Median late | Worst run | Start-day spread | Mean delay cost | 2023–26 median | Gates failed |
|---|---|---|---|---|---|---|
| A slow momentum | +70.7 | +14.4 | 168.1 | 3.1 | −44.9 (40 of 40 negative) | G2 |
| B yearly re-picked features | −63.4 | −119.3 | 104.7 | 1.8 | −80.3 | G1, G2 |
| C sector ETFs | −122.1 | −160.2 | 58.0 | 1.9 | −71.8 | G1 |
| R0 incumbent (control) | +567.4 | +298.5 | 655.3 | 7.2 | +26.3 (11 of 40 negative) | — |
| R1 incumbent score, top 10 (control) | +85.9 | +23.1 | 186.1 | 6.4 | −41.1 | — |
| E no stock overlay (control) | −146.1 | −177.1 | 44.6 | 0.1 | −75.3 | — |

**Decision (by the pre-registered rule):** no candidate passed every gate,
so there is no winner. The incumbent stays on the paper advisory.

**What the numbers say:**

- **Beating QQQ is a high bar for this design.** With no stock picks
  (control E), the core loses 146 points to QQQ over 2013–2022, because it is
  only partly invested (core gross 0.50–0.75) and holds SPY in weaker regimes.
  Any stock overlay has to earn all of that back first.
- **The incumbent's score is far stronger than every new idea** over
  2013–2022, and it is the only one whose median is still positive in
  2023–2026. But its start-day spread is huge (655 points), so its result
  depends heavily on timing luck.
- **Its edge sits in the top 3 names.** R1 uses the same score with 10 names:
  the spread drops to 186, but alpha falls to +86 and 2023–2026 turns
  negative.
- **Idea A came closest.** It failed only G2. Even so, it lost to QQQ in all
  40 runs over 2023–2026, so it would not be a useful replacement.

**Lesson for the next pre-registration (not a reason to re-judge this run):**
the G2 limit of 73 points was copied from the timing-luck study, which
measured 2023–2026 (about 3.6 years). This bake-off judges 10-year totals,
where spreads are naturally several times larger. A future spread limit
should be set relative to the window length, for example as a share of the
median alpha. It must be written down before that run.

**Open question for the owner:** none of the three new ideas beats the
incumbent. The bigger question is whether the incumbent's concentrated
top-3 edge is real or mostly timing luck plus survivorship: 24% of its
holdings were in stocks that joined the index after 2010 (see
`SURVIVORSHIP_WATCHLIST_CHECK_2026-09-26.md`).

## Hypothesis H-edge (pre-registered 2026-09-26, before any run)

**Owner request:** check whether the incumbent's edge is real before fixing
H1 (paper trading follows different rules from the backtest). Script:
`research_evidence/edge_check_20260926/edge_check.py`.

**Question:** is the incumbent's 2013–2022 edge over QQQ real, or mostly
(1) hindsight in the stock list and (2) luck? And does the live-only 8%
trailing stop help?

**What stays fixed:** the incumbent config, unchanged. The measure is the same
as H-bakeoff: alpha vs QQQ in % points, added up over the decision window
2013–2022. 2023–2026 is printed as a diagnostic only. Every run ends on the
same date (30 sessions before the data ends).

**Point-in-time list:** a stock may be picked on a date only if it (or its
known earlier ticker: META←FB, RTX←UTX, LIN←PX) was in the S&P 500 on that
date. Membership comes from the free community history (fja05680/sp500, MIT
licence, the same source as `SURVIVORSHIP_WATCHLIST_CHECK_2026-09-26.md`),
using the latest snapshot on or before the date. **Limit:** this removes
"picked before it joined the index" hindsight, but it cannot add companies
that later left the index (there is no price data for them). So it is a
partial survivorship test that still leans in the strategy's favour.

**Runs:**

| Set | What | Runs |
|---|---|---|
| R0 | incumbent, current list | 20 start days × on time/late = 40 |
| S | incumbent, point-in-time list | 40 |
| M | "random picks": S with its three score columns replaced by random numbers (seed 0–99), only where a real score exists, start day = seed mod 20, on time | 100 |
| T | S on-time runs with a simulated 8% trailing stop | 20 (no extra engine runs) |

**How T simulates the stop:** each stock trade is bought at the next day's
Open, as in the engine. The highest price since entry is tracked from daily
Highs. If a day's Low touches 92% of that high, the stock is sold at that
level, or at the Open if it gapped below. Its money then stays in cash until
the next 20-day date. Each stop exit is charged one extra stock trade at the
engine's calibrated cost. Drawdowns for T and its comparison are measured on
20-day period ends.

**Gates:**

- **S1, survivorship:** the median one-day-late alpha of S is above 0 **and**
  at least 50% of R0's median one-day-late alpha.
- **L1, luck:** the median on-time alpha of S is above the 95th percentile of
  the 100 M runs.
- **Edge verdict:** "edge shown" only if S1 and L1 both pass. Otherwise
  "edge not shown".
- **Stop verdict:** keep the 8% stop only if, over the 20 on-time S runs,
  (a) the median alpha with the stop is at least the median without it minus
  10% of the absolute value of the median without it, **and** (b) the median
  max drawdown with the stop is at least 1.0 point shallower. Otherwise the
  recommendation is to drop the stop.

**What the verdict means:** it is evidence for the owner's H1 decision, not
approval. No gate, threshold or live config changes because of it.

### Add-on H-edge-core-stop (pre-registered 2026-09-26, before any run)

**Why:** while planning the H1 fix, it turned out the live account also puts
**5% trailing stops on the core ETFs** (SPY, QQQ; TQQQ 10%), set by
`GUARD_CORE_STOP` in `alpaca_protection.py`. H-edge above only tests the 8%
stock stop. The core is most of the portfolio (gross 0.50–0.75), so the H1
design needs the same evidence for the core stop.

**Test (script `research_evidence/edge_check_20260926/edge_core_stop.py`):**
the same 20 on-time S runs (point-in-time list). The core ETF holding of each
20-day period is replayed on daily bars with the live trail (5% SPY/QQQ, 10%
TQQQ). The engine buys core ETFs at the Close of the entry day, so the
replay starts from that Close and checks the stop from the next day on, with
the same gap and high-water rules as the stock stop. Stopped ETF money stays
in cash until the next 20-day date. Each stop exit pays one extra ETF trade
at the engine's ETF cost. Stock stops are **off** in this test, so the core
stop is judged on its own.

**Rule (same as the stock stop):** keep the core stop only if the median
2013–2022 alpha with it is at least the median without it minus 10% of that
median's absolute value, **and** the median period max drawdown is at least
1.0 point shallower. Otherwise the recommendation is to drop the core stop.

### Result: H-edge (2026-09-26) — EDGE SHOWN; DROP THE 8% STOCK STOP

Full test (20 start days, 100 random-pick runs), data to 2026-08-12. Raw
output: `research_evidence/edge_check_20260926/edge_check.json` (membership
source SHA-256 recorded there). The point-in-time list removed 4.4% of the
panel rows.

Alpha vs QQQ in % points, added up over 2013–2022:

| Set | Runs | Worst | Median | Best |
|---|---|---|---|---|
| R0 incumbent, current list, on time | 20 | +298 | +570 | +954 |
| R0 incumbent, current list, one day late | 20 | +335 | +567 | +897 |
| S point-in-time list, on time | 20 | +279 | +468 | +671 |
| S point-in-time list, one day late | 20 | +343 | +445 | +642 |
| M random picks (point-in-time list, on time) | 100 | −220 | −76 | +163 |
| T = S on time + simulated 8% stock stop | 20 | −53 | +9 | +159 |

**Gates:**

- **S1 survivorship: PASS.** S keeps 78% of R0's median late alpha
  (+445 vs +567; at least 50% needed).
- **L1 luck: PASS.** S's median (+468) beats all 100 random-pick runs
  (95th percentile +26). S's *worst* run beats the *best* random run.
- **Stock stop: DROP.** The stop makes drawdowns shallower (median −21.6% →
  −17.6%) but cuts alpha from +468 to +9. It fired on about 49% of stock
  positions.

**Edge verdict: edge shown.** 2023–2026 diagnostic medians: incumbent +25,
random picks −55, with the stock stop −31.

**Caveats (recorded, not re-judged):**

- **The survivorship test is partial.** It can't add companies that left the
  index, because there is no price data for them, so the true edge is lower
  than S shows.
- **Random picks pay more costs.** New random scores every period mean about
  2.7× the incumbent's turnover. That costs tens of points over 10 years,
  far smaller than the gap measured here.
- **Timing luck is still large.** S's on-time runs range from +279 to +671
  depending on the start day.

### Result: H-edge-core-stop (2026-09-26) — DROP THE CORE ETF STOPS

Raw output: `research_evidence/edge_check_20260926/edge_core_stop.json`.
Over the 20 on-time S runs, the 5% SPY/QQQ stops cut the median alpha from
+468 to +198 (the rule allowed at most a 10% giveback). They made the median
drawdown shallower (−21.6% → −16.8%). They fired in about 44% of 20-day core
holding periods. 2023–2026 diagnostic: +25 without them, −8 with them.

**What this means for H1:** the tested strategy is the 20-day calendar with
**no** trailing stops, on the stocks or on the ETFs. Both stops cost far more
return than the drawdown they save. The emergency brakes (the −12% drawdown
halt and the −8% one-day halt) are different: they rarely fire, and they
stay.

## Hypothesis H-full-universe (pre-registered 2026-09-29, before any data download or run)

**Owner request:** close the survivorship hole left open by H-edge. H-edge's
point-in-time test (S) only removed "picked before it joined the index"
hindsight. It could not add the roughly 289 companies that were in the
S&P 500 at some point in 2013–2022 but are no longer in it (count from the
fja05680/sp500 history, some of them plain ticker changes). None of them can
be picked today, because there are no price files for them, and the 62-name
`WATCHLIST` was chosen in hindsight from companies that stayed big. Script
(to be written): `research_evidence/full_universe_20260929/full_universe_check.py`.

**Question:** does the incumbent keep its 2013–2022 edge over QQQ when it
picks from a rule-based, point-in-time list of large S&P 500 companies that
includes the ones that later left the index?

**What stays fixed:** the incumbent config, the engine, the ETF core and
regime switch, costs, the feature shortlist (`logs/feature_ic_shortlist.csv`
as committed today) and the membership source used in H-edge. The measure is
the same as H-edge: alpha vs QQQ in % points, added up over 2013–2022.
2023–2026 is printed as a diagnostic only. Every run ends on the same date
(30 sessions before the data ends).

### Step 0 — data coverage gate (judged before any engine run)

The price source for delisted stocks is **not chosen yet**. Yahoo and Stooq
both returned nothing on 2026-09-29, even for AAPL, so coverage could not be
checked in advance. The owner chooses the source. The script records its
name, the download date and a SHA-256 of every price file. Prices must be
split-adjusted daily OHLCV. Paid sources are fine if the owner agrees.
Downloads go to a separate folder (`research_evidence/full_universe_20260929/data/`,
not in Git). The real `data/` folder is never written.

**Pool:** every ticker that was an S&P 500 member on any snapshot date from
2012-10-01 to 2022-12-31 (the extra quarter gives the first universe
ranking its trailing data). Known ticker changes are merged into one company
using the predecessor map; new pairs found during download are added to the
map and listed in the output.

**Coverage gate (C1):** at least **85%** of the pool companies that are no
longer members must have prices for at least **90%** of the NYSE sessions
they were members during 2013–2022. The same must hold for at least 95% of
current members. If C1 fails, stop: the result is recorded as "not testable
with this source", and no engine run is made or looked at.

**Sector:** each company gets one of the 11 sector labels from its SEC SIC
code (EDGAR, which keeps filings of delisted companies), using a fixed
SIC→sector table written into the script before any download. Current
`SECTOR_MAP` entries are **not** used for any name, so old and new names
are treated the same way. No SIC code → sector `OTHER`.

**Features:** built by the project's own feature code over the whole pool
in the separate folder, including the cross-sectional (`xs_rank_*`) ranks,
which are recomputed across that pool. The fixed feature list is not
re-chosen.

### Universe rule (U)

On the first NYSE session of each month, the eligible list is the **62**
point-in-time S&P 500 members (the same size as `WATCHLIST`) with the
highest median daily dollar volume (Close × Volume) over the previous 63
sessions, using data up to the day before. A stock needs 63 sessions of
history to be ranked. The list gates new picks only: rows of names off the
list are removed, the same way test S removed non-member rows.

**Delisting inside a hold:** if a held stock's prices end before its 20-day
exit, it is sold at its last Close. A diagnostic row also re-runs this with
a −30% return applied at that last Close (a standard rough allowance for
delistings caused by failure). The diagnostic row decides nothing.

### Runs

| Set | What | Runs |
|---|---|---|
| R0 | incumbent, current list and data (reference) | 20 start days × on time/late = 40 |
| U | incumbent on the rule-based full universe | 40 |
| MU | random picks in U: three score columns replaced by random numbers (seed 0–99), start day = seed mod 20, on time | 100 |
| UD | U on-time runs with the −30% delisting allowance (diagnostic) | 20 |

### Gates

- **C1 (data):** as above. Fail → stop, "not testable with this source".
- **U1 (survivorship):** the median one-day-late alpha of U is above 0
  **and** at least **50%** of R0's median one-day-late alpha.
- **U2 (luck):** the median on-time alpha of U is above the 95th percentile
  of the 100 MU runs.

**Verdicts:**

- U1 and U2 pass → **"edge survives the full survivorship test"**.
- U2 passes but U1 fails → **"edge real but mostly list hindsight"**: the
  signal beats random picks, but most of the backtest's size comes from the
  hand-picked list. Backtest alpha should then not be used to set
  expectations.
- U2 fails → **"edge not shown"** on an unbiased universe.

**Recorded but not judged:** the start-day spread (the H-bakeoff lesson says
10-year spreads are large, and this is an edge test, not a candidate
selection), the mean delay cost, the 2023–2026 medians, the UD row, the
number of delisting exits, and the share of U's picks that are later-removed
companies.

**Limits (written down now):**

- The feature shortlist and the engine settings were chosen while looking at
  the 62-name list's history. A U failure may partly mean "tuned to that
  list", not only survivorship. Both mean the same thing for expectations.
- The SIC→sector map is rougher than GICS, so sector ranks and sector caps
  differ a little from live.
- A free source may miss some delisted names. C1 limits this but cannot
  rule out that the missing names are the worst ones.

**What the verdict means:** it is evidence, not approval. No gate, threshold,
universe, feature list or live config changes because of it. Switching the
live universe to the U rule would need its own pre-registered hypothesis and
the owner's agreement, and it would touch locked files.

**How to run (project computer, after the owner picks the source):**

```bash
python research_evidence/full_universe_20260929/full_universe_check.py --step coverage
# only if C1 passes:
python research_evidence/full_universe_20260929/full_universe_check.py --step runs
```

Output: `research_evidence/full_universe_20260929/full_universe_check.json`.
A smoke test (`--offsets 2 --monkeys 4`) is marked `valid_full_test: false`
and must not be judged.

### Implementation notes for H-full-universe (2026-09-29, before the coverage step)

Written when the script was built, before any coverage number or backtest
result was seen. They fill in details the rules above leave open; none of
them changes a gate.

- **Source chosen by the owner:** Tiingo end-of-day API (adjusted OHLCV for
  features and returns; raw Close × raw Volume for the dollar-volume
  ranking). A spot check of Tiingo's public ticker list found 227 of the 297
  later-removed tickers by plain ticker and date, before any renames.
- **Rename pairs** are listed in `RENAMES` in the script (35 hand-checked
  pairs such as BK→BNY, FB→META, UTX→RTX, CBS/VIAC→PARA). Acquired or
  bankrupt companies are **not** mapped to their buyer.
- **"Traded recently":** besides 63 sessions of history, a stock must have
  traded in the last 5 sessions to be ranked in a month.
- **Scores for U** are ranked within that month's 62-name list. The live
  signal ranks within its own list the same way. The ML score is empty for U
  (the incumbent's regime score doesn't use it); a run fails if it picks by
  a column outside the three regime scores.
- **Features** that need data beyond prices and SPY/QQQ/sector ETFs (VIX,
  macro, news, valuation) are neutral for U. The incumbent's 42 score
  features don't use them.
- **Sector lookup:** SEC ticker list for companies still trading. Otherwise,
  the company name from Tiingo is searched on SEC EDGAR, and the best name
  match is taken. Each match is saved for review.

Code: `research_evidence/full_universe_20260929/full_universe_check.py`,
tests: `tests/test_full_universe_check.py`, doc:
`Documentation/doc_full_universe_check.md`.

## Hypothesis H-top-names (pre-registered 2026-09-29, before any run)

**Owner request:** find out whether the incumbent's edge is spread across
many picks or rests on a few lucky names or a few big winners. NVDA alone
was 20% of overlay profit in the walk-forward report. Script (to be
written): `research_evidence/top_names_20260929/top_names_check.py`.

**Base:** the point-in-time list from H-edge (test S: a stock can be picked
only while it was in the S&P 500), the incumbent config unchanged, the same
measure (alpha vs QQQ in % points added up over 2013–2022; 2023–2026 printed
only), the same end date rule (30 sessions before the data ends), and the
same 20 start days × on time/one day late. It runs after H-full-universe
finishes and does not depend on its verdict.

**Tests:**

| Set | What | Runs |
|---|---|---|
| S | base, unchanged (reference) | 40 |
| N1 | S with the single biggest-contributing ticker removed from the list | 40 |
| N3 | S with the 3 biggest-contributing tickers removed from the list | 40 |
| P1 | S on-time runs, with each 20-day period's best-returning pick replaced by a neutral stand-in | 20 (no extra engine runs) |
| MP | 100 random-pick runs (as H-edge test M: seeds 0–99, start day = seed mod 20, on time), with the same P1 replacement | 100 |

- **Biggest contributors** are chosen once, from the 20 on-time S runs: for
  each ticker, add up weight × 20-day holding return over every period it
  was held in 2013–2022, average across the 20 runs, and rank. The chosen
  tickers are written to the output before N1/N3 run. N1 and N3 remove those
  tickers' rows from the panel, so the engine picks the next best stocks.
- **Holding return** is the panel's on-time 20-day label for that stock on
  the period's decision date (buy at the next Open, sell at the Close 20
  sessions later).
- **P1 stand-in:** the best pick's return in each period is swapped for the
  median 20-day label of all stocks that had a score on that decision date.
  Its weight stays the same, and the period return changes by weight ×
  (median − best). The equity curve is rebuilt from the adjusted period
  returns.

**Gates:**

- **T1 (names):** the median one-day-late alpha of N3 is above 0 **and** at
  least **50%** of S's median one-day-late alpha.
- **T2 (big winners):** the median alpha of P1 is above the **95th
  percentile** of the 100 MP runs. The same removal is applied to random
  picks, so this checks skill after the harsh cut instead of expecting a
  positive number that any strategy would struggle to reach.

**Verdicts:**

- T1 and T2 pass → **"edge is broad"**.
- T1 fails → **"edge rests on a few names"** (named in the output).
- T2 fails → **"edge rests on each period's one big winner"**.
- Both fail → both labels.

**Recorded, not judged:** N1 numbers, the chosen tickers and their share of
S's overlay profit, spread across start days, the delay cost, and 2023–2026.

**Limit (written now):** removing the top names after seeing S's results is
deliberately a hindsight test. It asks "what if those names had not
existed", not "could an investor have known". It is evidence about how
concentrated the edge is, not a tradable rule.

**What the verdict means:** evidence only. No gate, config or stock list
changes because of it.

## Hypothesis H-benchmark (pre-registered 2026-09-29, before any run)

**Owner request:** judge the incumbent against a fairer yardstick. The core
is only partly invested (gross 0.50–0.75, with SPY or cash in weaker
regimes), so "alpha vs QQQ" mixes stock-picking skill with how much money
is in the market. With no stock picks at all, the core loses about 146
points to QQQ over 2013–2022 (H-bakeoff control E). Script (to be written):
`research_evidence/benchmark_20260929/benchmark_check.py`.

**Base:** the same as H-top-names: test S, incumbent config unchanged, 20
start days × on time/one day late, decision window 2013–2022, 2023–2026 printed
only, and the same end-date rule. The only extra engine runs are 20 on-time
runs of control E (overlay gross 0, as in H-bakeoff), which are diagnostic
only.

**Two fair yardsticks:**

1. **Exposure-matched benchmark (B-exp):** for each 20-day period, the
   benchmark earns g × QQQ return + (1 − g) × cash return, where g is the
   strategy's actual gross exposure that period (`gross_exposure` in the
   trades output) and cash is BIL's return (0 before BIL data starts). If
   g > 1, the extra is borrowed at the cash return. The benchmark pays no
   trading costs. Alpha = strategy minus B-exp, in % points, added up over
   2013–2022 like every other test.
2. **Beta-adjusted alpha (B-beta):** regress the strategy's daily returns on
   QQQ's daily returns over 2013–2022 (both minus cash). The intercept,
   annualised, is the alpha. Its significance is the Newey–West t-stat from
   `backtest._newey_west_tstat` with the helper's default lag. The
   information ratio is the annualised intercept divided by the annualised
   residual volatility.

**Gates:**

- **F1:** the median one-day-late B-exp alpha is above **0**.
- **F2:** the median one-day-late B-beta Newey–West t-stat is at least
  **2.0**.

**Verdicts:**

- F1 and F2 pass → **"edge holds against a fair benchmark"**.
- F1 passes, F2 fails → **"beats a fair benchmark, but not reliably"**.
- F1 fails → **"headline alpha is mostly market exposure and timing of the
  core, not stock-picking skill"**.

**Recorded, not judged:** the median beta, information ratio, annualised
alpha, the on-time numbers, spread across start days, and 2023–2026. Control E
(no overlay) is also measured against B-exp, to show how much the core
timing alone earns on this yardstick.

**What the verdict means:** evidence only. This does not replace "alpha vs
QQQ" in any existing gate or report. Changing an official measure would be
its own decision for the owner.

### Implementation notes for H-top-names and H-benchmark (2026-09-29, before any full run)

Written when the scripts were built, before any full run was looked at.
Only 1-start-day smoke runs were made, to check the plumbing. They are not
results and were not judged.

- Both scripts share one panel builder (`build_s_panel` in
  `top_names_check.py`), which is H-edge's test S.
- H-top-names: the stand-in median uses stocks with a non-empty
  `factor_walkforward_score` on that date. P1/MP ties for "best pick" are
  broken by ticker name.
- H-benchmark: the B-beta t-stat is the Newey–West t-stat (default lag 5)
  of the daily series (strategy − β × QQQ), all in excess of cash, which
  equals the intercept's t-stat up to β's own estimation error. The daily
  returns come from each period's holdings, bought at the entry Open (see
  `Documentation/doc_benchmark_check.md`). The gap to the engine's period
  returns is reported on every row.

Code: `research_evidence/top_names_20260929/top_names_check.py`,
`research_evidence/benchmark_20260929/benchmark_check.py`; tests:
`tests/test_top_names_and_benchmark.py`.

## Note: paper block of 2026-09-29 — owner keeps the block

Daily run #300 (2026-09-29) was safety-blocked. In the
`delay_1d_extra_25bps` scenario, the strategy now also loses to the SPY/QQQ
blend over 2023–2026 (−2.2 points), which fails `subperiod_stability_pass`
and `holdout_2023_2026_vs_blend_pass`. The paper advisory above covers only
`holdout_2023_2026_vs_qqq_pass`, so the block is the gate working as
designed.

- It was not caused by the same-day cross-sectional rank fix (`2e8f89d`). A
  local run with and without that fix gave identical stress numbers, because
  the engine re-ranks within its own stock list.
- On local data the same scenario gives +3.6 vs the blend and would pass.
  The recent edge under the worst stress sits near zero, so the result can
  flip from day to day.
- **Owner decision:** keep the block; the advisory is **not** widened. Paper
  orders resume by themselves on days when every scenario is inside the
  existing rules.

### Order change for H-top-names and H-benchmark (2026-09-30, before any full run)

The owner chose to run H-top-names and H-benchmark **now**, before
H-full-universe finishes. The Tiingo download is paused at 510/709 until the
monthly limit resets. Their rules, base (test S) and scripts are unchanged,
and neither depends on the H-full-universe verdict. Only the order changes.
Data: local `data/` as refreshed on 2026-09-29 (prices to 2026-09-28).

### Result: H-top-names (2026-09-30) — EDGE RESTS ON A FEW NAMES

Full test (20 start days, 100 random-pick runs), local data to 2026-09-28.
Raw output: `research_evidence/top_names_20260929/top_names_check.json`
(membership file SHA-256 in its notes).

**Top contributors, chosen from the 20 on-time S runs before N1/N3 ran:**
NVDA, AMD, FCX. Together they made about 47% of S's overlay profit, and
NVDA alone about 28%.

Alpha vs QQQ in % points, added up over 2013–2022:

| Set | Worst | Median | Best |
|---|---|---|---|
| S one day late (reference) | +356 | **+436** | +645 |
| N1 (no NVDA), one day late | +157 | +233 | +357 |
| N3 (no NVDA, AMD, FCX), one day late | +63 | **+205** | +327 |
| P1 (best pick each period made typical) | −265 | **−227** | −180 |
| MP random picks with the same cut (100) | −314 | −280 (p95 −232) | −218 |

**Gates:**

- **T1 names: FAIL.** N3 keeps **46.9%** of S's median late alpha (+205 vs
  +436; at least 50% was needed). It stays positive in every run.
- **T2 big winners: PASS, barely.** P1's median (−227) is above the random
  picks' 95th percentile (−232) by 5 points.

**Verdict (by the pre-registered rule): "edge rests on a few names".**

**What the numbers say:**

- Without its 3 best names, the strategy still beats QQQ in every run over
  2013–2022 (+63 to +327). The signal is not *only* NVDA. But half of the
  backtest's size comes from 3 stocks, and NVDA alone is worth about 200
  points. Backtest alpha overstates what a new period should be expected to
  give.
- Taking away each period's best pick makes every strategy, real or random,
  lose badly to QQQ. The real one still does a little better than 95% of
  random runs, so the picks have some skill beyond the single big winner,
  but only just.
- 2023–2026 diagnostic: S +18, N3 +1.5. The recent edge without the top 3
  names is about zero.

## Result: H-benchmark (2026-09-30) — EDGE HOLDS AGAINST A FAIR BENCHMARK

Full test (20 start days × on time/late, plus 20 control-E runs), same data.
Raw output: `research_evidence/benchmark_20260929/benchmark_check.json`. The
daily rebuild was within 0.30% per period of the engine's own returns
(median; worst 0.39%).

| Measure (S, one day late, median of 20) | Value |
|---|---|
| Alpha vs exposure-matched QQQ/cash, 2013–2022 | **+488 points** |
| Newey–West t-stat of beta-adjusted daily alpha | **3.10** |
| Beta to QQQ | 0.85 |
| Beta-adjusted alpha | 9.6% a year |
| Information ratio | 0.93 |
| Control E (no stock picks) vs exposure-matched | +7 points, t = 1.66 |
| 2023–2026 (diagnostic), on time vs exposure-matched | +42 points |

**Gates:** F1 (beats exposure-matched): **PASS**. F2 (t ≥ 2.0): **PASS**.

**Verdict (by the pre-registered rule): "edge holds against a fair
benchmark".**

**What the numbers say:** the headline alpha is not an artefact of holding
cash. Against QQQ at the same investment level, the strategy is further
ahead than against plain QQQ (+488 vs +436), because the core's cash weeks
cost it return in a rising market. Almost all of that comes from the stock
picks: the core alone (control E) only roughly matches its fair benchmark.

**Read together:** the picks add real, statistically clear return over
2013–2022 on the partial point-in-time list, but about half of it comes from
three names (NVDA, AMD, FCX), and the recent period is weak. H-full-universe,
which adds the companies that left the index, is still to come.
Nothing here changes a gate, config or the paper advisory.

### More implementation notes for H-full-universe (2026-10-02, before C1 was computed)

Written after all 709 price files were downloaded, but before any coverage
number was computed or looked at.

- **Reused tickers.** Tiingo sometimes stores a newer security under an old
  ticker in the same file. For example, CAM holds Cameron International to
  2016-04, then a bond fund from 2025-10. Each price file is now cut at its
  first gap of more than 30 calendar days, and only the part before the gap
  is used. This affected 9 files: ANSS, APOL, CAM, CHK, DISCK, FL, HBI, PCL,
  SIVB. Tickers whose file holds only a newer security (for example CA, DF,
  EMC) don't overlap the old company's index years, so they count as not
  covered. Tiingo's own "Stock/ETF" labels were checked and rejected as a
  filter: they mislabel real stocks such as L3 (LLL).
- **Sector lookup method.** The SEC type-ahead search returned nothing for
  most multi-word names. The lookup now uses EDGAR's company browse for
  10-K filers, which also matches former names (Chesapeake Energy → Expand
  Energy). Among up to 5 matching companies, it picks the one whose current
  or former name contains every query word and that has the most filings.
  The SIC→sector table is unchanged. Companies still without a code stay
  `OTHER`, as pre-registered.
- **Order inside the coverage step.** C1 is computed and saved first. The
  slow sector lookup runs only if C1 passes, and the runs step refuses to
  start until the sector lookup has finished.

### Result: H-full-universe coverage gate C1 (2026-10-02) — FAIL: NOT TESTABLE WITH THIS SOURCE

Coverage output: `research_evidence/full_universe_20260929/full_universe_coverage.json`.
709 companies were downloaded from Tiingo; 703 of them were index members
during 2013–2022.

| Group | Companies | Covered (≥ 90% of member days priced) | Needed |
|---|---|---|---|
| Later removed from the index | 261 | **80.8%** | 85% |
| Still members | 442 | 98.2% | 95% |

**Verdict (by the pre-registered rule): C1 fails, so the test is "not
testable with this source".** No engine run was made or looked at, and
`--step runs` refuses to start.

**Why the 50 removed companies weren't covered:**

- 13 have no file at Tiingo at all (for example BBBY, FRC, JCP, MOLX).
- 8 have history only from 2016-01-04, when the free history starts for
  those names (for example BRCM, HAR, HOT, CVC).
- About 29 tickers now hold a different, later security, and the old
  company's prices are missing (for example CA, EMC, STI, APC). A few are
  partly covered (for example PARA, DXC).
- 8 current members are also short, mostly because their history in Tiingo
  starts after a spin-off or merger (DOW, LIN, IR, BKR, FOX/FOXA).

**What this means:** H-edge's partial survivorship test (78% of the alpha
kept) remains the best evidence available. It still leans in the
strategy's favour, because companies that left the index can't be picked.
A full test needs a source with complete delisted histories (paid ones such
as Norgate, EODHD or CRSP). Adding more rename pairs or narrowing the window
now, after seeing this number, would be a new hypothesis. It would have to
be pre-registered on its own and agreed by the owner.

## Hypothesis H-newedge-1 (pre-registered 2026-10-02, before any run)

**Owner request:** look for a new edge in parallel with paper trading
(`Documentation/FORWARD_TEST_RULE.md`), running three ideas as one round.
Script (to be written): `research_evidence/newedge_20261002/newedge_round1.py`.

**Prior evidence, written down now:** `core_satellite_alpha.py` notes that a
strategy-level volatility target of 0.15 was tried earlier and "reduces DD
but hurts Sharpe/returns". Idea V below is different: it scales only the
ETF core, and by QQQ's recent volatility. But it is close kin, so a failure
would not be a surprise.

**Common base:** the point-in-time list (H-edge test S), the incumbent
config, the same end-date rule (30 sessions before the data ends), 20 start
days. The decision window is 2013–2022. 2023–2026 is used only once, in the
final exam. Nothing in the locked engine file is edited: each idea swaps
one engine helper while the research script runs.

| Idea | What changes (all else = incumbent) | Fixed settings |
|---|---|---|
| **W** let winners run | A held stock is kept while its 12-1 momentum (`factor_mom_12_1`) ranks in the top 30% of that day's eligible stocks, instead of while its score ranks ≥ 0.80. New picks still come from the incumbent score. | keep threshold 0.70 |
| **V** volatility-scaled core | The core ETF sleeve's size is multiplied by min(1, 0.20 ÷ QQQ's annualised volatility over the last 20 sessions up to the decision day), never below 0.3. The stock overlay is unchanged. No leverage. | target 20%, 20 sessions, floor 0.3 |
| **T** multi-asset trend core | The core sleeve is split equally across SPY, QQQ, TLT, IEF and GLD. Each asset holds its fifth only while its 252-session return beats BIL's; otherwise that fifth goes to BIL. Sleeve size and stock overlay follow the incumbent regime rules unchanged. | 5 assets, 252 sessions |

**Runs:** S (incumbent), W, V and T, each over 20 start days × on time/one
day late. Then three more sets, one day late only: W with its own top 3
contributing tickers removed (chosen from W's on-time runs as in
H-top-names); T-core and E-core (overlay gross 0 in every regime, as control
E). That's 220 engine runs. Sharpe and max drawdown use the 20-day period
equity inside 2013–2022 (Sharpe annualised with 252/20 periods a year, no
cash deduction). Alpha is vs QQQ, as before.

**Decision gates (2013–2022, one-day-late runs):**

- **W:** (W1) median alpha ≥ 90% of S's median; (W2) mean delay cost
  (on time − late, same start day) ≤ 50% of S's mean delay cost; (W3)
  without its top 3 tickers, median alpha ≥ 50% of W's.
- **V:** in at least 15 of the 20 start days, V has **both** a higher Sharpe
  **and** a shallower max drawdown than S on the same start day.
- **T:** in at least 15 of 20 start days, T-core has a higher Sharpe than
  E-core, **and** T-core's median max drawdown is shallower than QQQ's
  (QQQ measured on the same period dates).

**Final exam (only for ideas that pass their decision gates):** the
existing `core_satellite_execution_stress.py` run in research-candidate
mode with the idea switched on (base, one day late, +10 bps, one day late
+10 bps, one day late +25 bps; full history and the 2023–2026 holdout).
**Pass = no failed gate in any scenario.** No paper advisory counts.

**Verdict per idea:** "passes" (decision gates and exam), "fails decision
gates", or "fails the exam". An idea that passes becomes a candidate for its
own paper epoch and forward test. That still needs the owner's agreement
and a locked-file change with a re-freeze; nothing changes automatically.

### Result: H-newedge-1 (2026-10-02) — NO IDEA PASSES

Full round (20 start days, 220 engine runs), local data to 2026-09-28.
Raw output: `research_evidence/newedge_20261002/newedge_round1.json`. No
idea passed its decision gates, so no final exam was run and 2023–2026 stays
unused.

| Idea | Gate | Result | Pass? |
|---|---|---|---|
| **W** let winners run | W1 median late alpha ≥ 90% of S (+436) | +360 (83%) | no |
| | W2 delay cost ≤ half of S's (8.7) | 14.7 (higher, not lower) | no |
| | W3 keeps ≥ 50% without its top 3 (NVDA, MU, FCX) | +117 (33%) | no |
| **V** vol-scaled core | better Sharpe **and** drawdown than S on ≥ 15 of 20 start days | 10 of 20 | no |
| **T** multi-asset trend core | T-core Sharpe > E-core on ≥ 15 of 20 start days | 1 of 20 (median 0.97 vs 1.06) | no |
| | T-core median max drawdown shallower than QQQ's | −6.0% vs −32.5% | yes |

**What the numbers say:**

- **W makes things worse.** Holding momentum winners longer leans *more* on
  a few names (only a third of its alpha is left without its top 3), and it
  is not less sensitive to late fills.
- **V helps a little, but not reliably.** Its median Sharpe (1.39 vs 1.37)
  and drawdown (−20.5% vs −22.4%) are slightly better, but only on half of
  the start days. This matches the earlier note that volatility targeting
  doesn't clearly pay.
- **T is a very safe core but a weaker one.** Its worst drop over
  2013–2022 is about −6%, against −32% for QQQ, but it earns less per unit
  of risk than the current QQQ/SPY switch. With stock picks on top, T beats
  QQQ by only +43 points (median, one day late), against +436 for S.

**Decision (by the pre-registered rule):** no idea passes, and the
incumbent stays on paper under `FORWARD_TEST_RULE.md`.

## Hypothesis H-newedge-2 (pre-registered 2026-10-02, before any run)

**Owner request:** a second round aimed at the stock-picking score, the one
part of the strategy that clearly works (H-edge, H-benchmark). Round 1
showed that changing the holding rule or the ETF core doesn't help. Script
(to be written): `research_evidence/newedge_20261002/newedge_round2.py`.

**Common base:** the same as H-newedge-1: test S, the incumbent config, 20
start days × on time/one day late, decision window 2013–2022, and
2023–2026 only in the final exam. Each idea changes only the three score
columns the incumbent picks with (`factor_risk_on_score`,
`factor_defensive_score`, `factor_walkforward_score`), after the normal
panel is built. The engine is not edited.

| Idea | What changes | Fixed settings |
|---|---|---|
| **Q** low-volatility filter | Each day, stocks in the most volatile third by 1-year stock-specific volatility (`factor_idio_vol_252_spy`) get no score, so they can't be picked. This is a price-only "quality" screen, based on the documented low-volatility effect. | cut-off: top third |
| **M** smoothed score | Each score is replaced by its average over the stock's last 5 panel rows (today and the 4 before). The incumbent's features are mostly 1–5-day signals, so a calmer score should depend less on the exact trade day. | 5 rows; fewer than 5 → no score |
| **N** sector-neutral score | Each score is replaced by its percentile rank within its sector that day, and at most 1 stock per sector may be held (`max_per_sector` 1). This aims at the concentration in a few sectors (NVDA, AMD and MU are all semiconductors). | 1 per sector |

**Runs:** S, Q, M and N over 20 start days × on time/late (160 runs).
Then Q and N one day late with their own top 3 contributing tickers removed
(chosen from their on-time runs as in H-top-names): 40 runs. 200 in total.

**Decision gates (2013–2022, one-day-late runs unless stated):**

- **All ideas, G1:** median alpha vs QQQ ≥ **90%** of S's median.
- **Q and N, G2:** without their own top 3 tickers, median alpha > 0 and ≥
  **50%** of the idea's own median. S fails this at 46.9% (H-top-names).
- **M, G2:** the on-time spread across start days (max − min) ≤ **75%** of
  S's spread **and** the mean delay cost (on time − late, same start day) ≤
  S's.

**Final exam (only for ideas that pass G1 and G2):** the existing
`core_satellite_execution_stress.py` in research-candidate mode, with the
idea's score change applied to its panel (and `max_per_sector` 1 for N).
**Pass = no failed gate in any scenario**, with no paper advisory.

**Verdict per idea:** "passes", "fails decision gates" or "fails the exam".
A passing idea needs the owner's agreement before it gets its own paper
epoch.

### Result: H-newedge-2 (2026-10-02) — NO IDEA PASSES

Full round (20 start days, 200 engine runs), same data. Raw output:
`research_evidence/newedge_20261002/newedge_round2.json`. No idea passed
its decision gates, so no exam was run and 2023–2026 is still unused.

| Idea | Median late alpha (S: +436) | Other gate | Pass? |
|---|---|---|---|
| **Q** low-volatility filter | **−28** (G1 fails) | without its top 3 (MA, MSFT, AAPL): −93 | no |
| **M** smoothed score | **+502** (G1 passes) | spread 446 vs S 387 (limit 290); delay cost 9.1 vs S 8.7 | no |
| **N** sector-neutral, 1 per sector | **+95** (G1 fails) | without its top 3 (FCX, DE, AMZN): −6 | no |

**What the numbers say:**

- **The edge lives in the jumpy stocks.** Taking out the most volatile third
  (Q) wipes it out completely. The score works by picking volatile names
  that are about to move, which is also why a few big winners dominate.
- **The edge is not a sector bet that can be neutralised.** Forcing one
  stock per sector (N) keeps only about a fifth of it, and nothing is left
  without its top 3.
- **Smoothing (M) earns more, but it is not steadier.** It beat S by about
  66 points, but it depends even more on the start day, and late fills hurt
  it slightly more, so it fails the robustness goal it was registered for.
  Under the rules, M's higher alpha is **not** a reason to adopt it. Testing
  it again as an "alpha" idea now that its result is known would be fitting
  to the data, so it is not done.

**Decision (by the pre-registered rule):** no idea passes, and the
incumbent stays on paper under `FORWARD_TEST_RULE.md`.

**Across both rounds (6 ideas):** every attempt to make the edge broader,
steadier or less dependent on timing removed most of it. The incumbent's
edge seems to be specifically "catch a few volatile stocks just before
big moves". That is real (H-edge, H-benchmark), but it is also fragile by
nature.

## Note: paper blocks to 2026-10-06 — owner restarts new-edge research

Daily runs #299–#305 (2026-09-28 to 2026-10-06) were all safety-blocked.
#299 failed the survivorship review (since fixed). #300–#305 failed the
execution-stress review: one day late plus 25 bps loses to the blend
benchmark over 2023–2026 (−2.2 on 9-29, **−10.6** on 10-06). On 10-06 the
base 2023–2026 alpha vs QQQ was +10.2 (it was +42.0 on 9-28). No scheduled
rebalance was missed: the last was 2026-09-16 and the next is 2026-10-14.

**Owner decision (2026-10-07):** keep the block, treat the incumbent as
**not proven**, and look again for an edge that survives late fills. This
ends the research pause that followed H-newedge-2.

## Hypothesis H-newedge-3 (pre-registered 2026-10-07, before any run)

**Why this round is different:** all nine earlier ideas re-used the same
price and volume features. This round adds one new kind of information:
**real earnings dates**. The panel's earnings columns are placeholders
(`USE_EARNINGS_DATA = False`, every row says "60 days"), so the incumbent's
own 5-day earnings blackout has never been active, and earnings drift (idea
D in `SIGNAL_IDEAS_2026-09-26.md`) could not be tested. Script (to be
written): `research_evidence/newedge_20261007/newedge_round3.py`.

**Prior evidence, written down now:** published research finds that drift
after earnings is weak in very large companies in recent decades, and the
point-in-time panel holds only about 62 large stocks. A failure of P would
not be a surprise. The only look at the new data so far was a feasibility
probe: NVDA's filing list was read to check that dates and times are
there. No price or return was joined to it.

**Earnings events (fixed rule):**

- **Source:** the SEC EDGAR "submissions" list for each company. An event is
  a form **8-K** whose items include **2.02** ("Results of Operations").
  Amendments (8-K/A) are ignored.
- **Reaction day E:** the filing's acceptance time in New York time. Before
  16:00 on a trading session → E is that session. Otherwise E is the next
  session.
- **Reaction R:** the stock's return from the close of E−1 to the close of
  E+1, minus the median of the same two-day return over all panel stocks.
  An event with a missing price on E−1 or E+1 is dropped.
- **Company history:** if a company's current SEC number doesn't reach back
  to 2012 (mergers, re-registrations), its predecessor's number is added.
  This list is fixed, using filings only, before any engine run and is saved
  in the output.

**Step 0 — data coverage gate (judged before any engine run):** count every
ticker-quarter from 2012 Q1 to 2022 Q4 in which the ticker has at least 40
rows in panel S. **C0 passes if at least 90% of them have one or more usable
events.** If C0 fails, the round stops: "not testable with this source".

**Common base:** the same as H-newedge-1 and -2: test S, the incumbent
config, 20 start days × on time/one day late, the same end-date rule,
decision window 2013–2022, and 2023–2026 only in the final exam. The engine
is not edited; each idea changes panel columns after the normal panel is
built.

| Idea | What changes (all else = incumbent) | Fixed settings |
|---|---|---|
| **P** earnings drift | The three score columns are replaced by an earnings score. On each day from E+1 to E+40, a stock's value is its latest reaction R, but only if R is above 0. Stocks with no such event get no score and can't be picked. The value is turned into a percentile rank among that day's scored stocks. | 40 sessions; R > 0 only |
| **X** real earnings blackout | `days_to_next_earnings` is filled with the real number of calendar days to the stock's next event (cap 120; 60 if none is known). The incumbent's own `earnings_blackout_days = 5` then works as designed: no **new** pick within 5 days before earnings. The score is unchanged. | 5 days (already in the config) |
| **PS** blended score | Each score column becomes 0.5 × its own percentile rank that day + 0.5 × the earnings rank. The earnings rank is the percentile rank of R among all stocks with an event in the last 40 sessions (good and bad reactions), and 0.5 for stocks with none. | equal weights; neutral 0.5 |

**Known limit of X:** it uses the real date of the next report. In live
trading that date is normally announced weeks ahead, but not always, so the
backtest is slightly better informed than real life.

**Runs:** S, P, X and PS over 20 start days × on time/late (160 runs). Then
P and PS one day late with their own top 3 contributing tickers removed
(chosen from their on-time runs as in H-top-names): 40 runs. 200 in total.

**Decision gates (2013–2022; one-day-late runs unless stated):**

- **P** (a new signal, so it is judged on its own, as in H-bakeoff):
  (P1) all 40 runs beat QQQ; (P2) mean delay cost (on time − late, same
  start day) ≤ S's; (P3) without its top 3 tickers, median alpha > 0 and ≥
  **50%** of P's own median.
- **X** (same strategy, steadier): (X1) median alpha ≥ **90%** of S's
  median; (X2) on-time spread across start days (max − min) ≤ **75%** of S's
  **and** mean delay cost ≤ S's.
- **PS** (same strategy, less dependent on a few names): (PS1) median alpha
  ≥ **75%** of S's median; (PS2) without its top 3 tickers, median alpha > 0
  and ≥ **50%** of PS's own median. PS1 is looser than round 2's 90% on
  purpose, and this is fixed now: the goal of this round is a sturdier edge,
  and rounds 1–2 showed that every broadening costs some headline alpha.
  The final exam still has to be passed in full.

**Final exam (only for ideas that pass their decision gates):** the existing
`core_satellite_execution_stress.py` in research-candidate mode with the
idea's panel change applied. **Pass = no failed gate in any scenario**, with
no paper advisory.

**Verdict per idea:** "passes", "fails decision gates" or "fails the exam".
A passing idea needs the owner's agreement before it gets its own paper
epoch, and live use would also need a daily earnings-date feed, which does
not exist yet. Nothing changes automatically. An idea that fails is not
re-tested with other settings (window, threshold, weights).

### Implementation notes for H-newedge-3 (2026-10-07, before any engine run)

- **Step 0 — C0 passes.** With only the current SEC numbers, coverage was
  94.1% (2,437 of 2,591 ticker-quarters). Five companies had no early
  filings under their current number, so their predecessors were added, as
  the rule allows: AVGO (Broadcom Ltd, Avago Technologies), DIS (the old
  Walt Disney Co), GOOGL (Google Inc), LIN (Praxair) and XOM (the old Exxon
  Mobil Corp). Each was checked by company name on EDGAR. Final coverage:
  **99.1%** (2,568 of 2,591). The remaining gaps are mostly reports that
  land just across a quarter boundary (COST 6, MU 6).
- The filing times are saved in
  `research_evidence/newedge_20261007/earnings_events.json` (4,377 events
  inside panel S, 4,167 of them with a usable price reaction). They are true UTC times: most fall just after 16:00 or between
  06:00 and 09:00 New York time, as expected for earnings.
- The script and its tests were committed before the round was run.

### Result: H-newedge-3 (2026-10-07) — NO IDEA PASSES

Full round (20 start days, 200 engine runs), local data to 2026-09-28.
Raw output: `research_evidence/newedge_20261007/newedge_round3.json`. No
idea passed its decision gates, so no exam was run and 2023–2026 is still
unused.

| Idea | Gate | Result | Pass? |
|---|---|---|---|
| **P** earnings drift | P1 all 40 runs beat QQQ | 37 of 40 (worst −17.6; median late +112) | no |
| | P2 delay cost ≤ S's (8.7) | −8.7 (late fills did slightly *better*) | yes |
| | P3 keeps ≥ 50% without its top 3 (NVDA, AMD, MU) | −34 (all 20 runs negative) | no |
| **X** real earnings blackout | X1 median late alpha ≥ 90% of S (+436) | +410 (94%) | yes |
| | X2 on-time spread ≤ 75% of S's (387) and delay cost ≤ S's | spread 530; delay cost 10.5 | no |
| **PS** blended score | PS1 median late alpha ≥ 75% of S | +309 (71%) | no |
| | PS2 keeps ≥ 50% without its top 3 (NVDA, NFLX, MU) | +107 (35%) | no |

**What the numbers say:**

- **Earnings drift is real here, but it is the same few names again.** P
  beats QQQ in 37 of 40 runs and does not mind late fills at all, which is
  what a slow signal should do. But take out NVDA, AMD and MU and it loses
  to QQQ on every start day. In a 62-stock panel it mostly finds the same
  winners by another road.
- **The blackout does not steady the strategy.** With real dates, skipping
  new picks just before earnings costs a little alpha and makes the start-day
  spread *wider* (530 vs 387). The timing luck does not come from buying
  just before earnings.
- **The blend is the closest miss of all twelve ideas.** PS keeps 71% of
  the alpha, cuts the delay cost from 8.7 to 1.1, stays positive on every
  start day even without its top 3 names, and its worst late run is +142.
  It still fails both of its gates, and the rule is the rule: it is **not**
  re-tested with other weights or windows.

**Decision (by the pre-registered rule):** no idea passes, and the
incumbent stays on paper under `FORWARD_TEST_RULE.md`, blocked by the
execution-stress review as before.

**Across three rounds (9 new-edge ideas, 12 with H-bakeoff):** the limit
now looks like the **panel**, not the signal. Three different kinds of
signal (short-term reversal, slow momentum, earnings drift) all end up
earning their alpha from the same handful of volatile large stocks, because
only about 62 stocks can be picked. A sturdier edge needs more stocks to
choose from, which is the question H-full-universe could not answer with
Tiingo's coverage (C1 failed at 80.8%).

## Hypothesis H-wide-universe (pre-registered 2026-10-16, before any data purchase, download or run)

**Owner request:** after three failed new-edge rounds, test whether the
limit really is the 62-stock panel. This retries H-full-universe with a paid
source that keeps delisted companies, and adds the question that matters
most: does the incumbent's signal work when it can pick from **all** S&P 500
members, not just 62? Script (to be written):
`research_evidence/wide_universe_20261016/wide_universe_check.py`, re-using
the H-full-universe code where it fits.

**Why this is a new hypothesis, not a re-judgement:** H-full-universe ended
at its coverage gate (C1 failed with Tiingo), so no engine run was ever
made or seen. Nothing in it is re-judged. Its rules for C1, the pool, the
universe rule U, sectors and delistings are reused unchanged below.

**Questions:**

1. **Survivorship (U):** does the edge survive a rule-based 62-name list
   that includes companies that later left the index? (H-full-universe's
   question.)
2. **Width (W):** does the edge hold, and stop resting on a few names,
   when every point-in-time S&P 500 member can be picked?

**What stays fixed:** the incumbent config (including the number of names
it holds, sector caps and costs), the engine, the ETF core and regime
switch, the feature shortlist (`logs/feature_ic_shortlist.csv` as committed
today), and the membership source used in H-edge (fja05680/sp500). The
measure is the same as H-edge: alpha vs QQQ in % points, added up over
2013–2022. Nothing is tuned.

**2023–2026 is not used at all in this step.** Every run ends on
2022-12-30. 2023–2026 stays unused so it can be the final exam (below) if W
passes. This is stricter than H-full-universe, which printed 2023–2026 as a
diagnostic.

### Data source (owner chooses, before the coverage step)

Requirements: split- and dividend-adjusted daily OHLCV **plus** raw Close
and Volume, history from 2012-07-01, companies that were delisted or
acquired included, a stable company ID across ticker changes, and a licence
that allows local research. Candidates: Norgate Data, Sharadar (Nasdaq Data
Link), EODHD, CRSP. The script records the source name, download date and a
SHA-256 of every price file. Downloads go to
`research_evidence/wide_universe_20261016/data/` (not in Git). The real
`data/` folder is never written. If the vendor gives its own index
membership history, it is saved as a cross-check only; the membership
source above is not changed.

### Step 0 — data gates (judged before any engine run is looked at)

- **C1 (coverage):** exactly as in H-full-universe: at least **85%** of
  the pool companies that are no longer members must have prices for at
  least **90%** of the NYSE sessions they were members during 2013–2022,
  and the same for at least **95%** of current members. Fail → stop, "not
  testable with this source". The thresholds are not loosened.
- **C2 (source agreement):** the incumbent on its own 62-name list is run
  twice: once on the project's data (R0) and once on the new source (R0n).
  The median one-day-late alpha of R0n must be within **±25%** of R0's.
  Fail → stop, "source disagrees with project data"; the difference is
  reported, not explained away. All later gates compare against **R0n**, so
  source differences don't count as edge.

### Universes

- **U:** H-full-universe's rule, unchanged: on the first NYSE session of
  each month, the 62 point-in-time members with the highest median daily
  dollar volume over the previous 63 sessions (data up to the day before),
  needing 63 sessions of history and a trade in the last 5 sessions.
- **W:** every point-in-time member that meets the same history and
  "traded recently" checks (about 500 names). No volume ranking.
- In both, cross-sectional features and the three score columns are ranked
  within that day's eligible list, the same way the live signal ranks
  within its own list.
- **Sectors** come from SEC SIC codes with H-full-universe's fixed
  SIC→sector table; current `SECTOR_MAP` is not used for any name.
- **Delisting inside a hold:** sold at its last Close. A diagnostic row
  applies −30% at that Close instead (decides nothing).

### Runs

| Set | What | Runs |
|---|---|---|
| R0 | incumbent, 62-name list, project data | 20 start days × on time/late = 40 |
| R0n | the same on the new source | 40 |
| U | incumbent on universe U | 40 |
| W | incumbent on universe W | 40 |
| MU | random picks in U (three score columns replaced by random numbers, seeds 0–99, start day = seed mod 20, on time) | 100 |
| MW | the same random picks in W | 100 |
| WN3 | W one day late, with W's 3 biggest-contributing tickers removed (chosen from W's on-time runs by the H-top-names method, written to the output before WN3 runs) | 20 |
| UD, WD | U and W on-time runs with the −30% delisting allowance (diagnostic) | 40 |

### Gates (2013–2022)

- **C1, C2:** as above.
- **U1 (survivorship):** median one-day-late alpha of U > 0 **and** ≥
  **50%** of R0n's.
- **U2 (luck):** median on-time alpha of U > the **95th percentile** of MU.
- **W1 (width):** median one-day-late alpha of W > 0 **and** ≥ **50%** of
  R0n's.
- **W2 (skill):** median on-time alpha of W > the **95th percentile** of
  MW.
- **W3 (breadth):** median one-day-late alpha of WN3 > 0 **and** ≥ **50%**
  of W's own median.

### Verdicts

- **U:** the same three labels as H-full-universe ("survives", "real but
  mostly list hindsight", "not shown"). Evidence about the current
  incumbent only.
- **W1, W2 and W3 pass → "edge holds on a wide universe".** W becomes a
  candidate and goes to the final exam (below).
- **W2 passes, W1 or W3 fails → "real but too small or too narrow".** No
  candidate. Stock-picking research stops here; the incumbent keeps its
  forward test.
- **W2 fails → "no stock-picking edge on an unbiased universe".** No
  candidate, and stock-picking research stops. The incumbent keeps its
  forward test under `FORWARD_TEST_RULE.md`, but its backtest alpha should
  no longer be used to set expectations.

### Final exam (only if W passes all three)

Run once, never re-run with other settings: the existing
`core_satellite_execution_stress.py` in research-candidate mode on universe
W, **including 2023–2026** for the first time. Pass = no failed gate in any
scenario, with no paper advisory. A pass allows the owner to *discuss* a
separate W paper epoch. That would need its own pre-registered plan, a
daily data feed for about 500 names, locked-file changes and the owner's
agreement. It never approves real money.

**Recorded but not judged:** start-day spreads, mean delay costs, the UD/WD
rows, the number of delisting exits, the share of picks that are
later-removed companies, average turnover and names per period in W, and
the top-contributor names in U and W.

**Limits (written down now):**

- The feature shortlist and engine settings were chosen on the 62-name
  history. A W failure may partly mean "tuned to that list". For
  expectations it means the same thing.
- W holds more small and volatile names, so real trading costs could be
  higher than the fixed 10 bps. The exam's +25 bps scenario covers part of
  this.
- SIC sectors are rougher than GICS, so sector caps differ a little from
  live.
- Removing the top names in W3 is a hindsight test, as in H-top-names.
- A paid source can still miss some failed companies. C1 limits this but
  cannot rule out that the missing ones are the worst.

**What the verdict means:** evidence, not approval. No gate, threshold,
live universe, feature list or live config changes because of it.

**How to run (project computer, after the owner picks the source):**

```bash
python research_evidence/wide_universe_20261016/wide_universe_check.py --step coverage   # C1
python research_evidence/wide_universe_20261016/wide_universe_check.py --step agreement  # C2, only if C1 passes
python research_evidence/wide_universe_20261016/wide_universe_check.py --step runs       # only if C1 and C2 pass
```

Output: `research_evidence/wide_universe_20261016/wide_universe_check.json`.
A smoke test (`--offsets 2 --monkeys 4`) is marked `valid_full_test: false`
and must not be judged. Details found while building the script go in an
"Implementation notes" section dated before the coverage step, and none of
them may change a gate.

### Implementation notes for H-wide-universe (2026-10-16, before the coverage step)

Written before any WIKI price was downloaded and before C1 was computed.
None of them changes a gate.

- **Source chosen by the owner: a free stitch**, not a paid source. The
  pre-registration allows the owner's choice; this note records it.
  - **Quandl WIKI prices** (Nasdaq Data Link table `WIKI/PRICES`, free
    account key, frozen in March 2018, includes delisted companies) for
    dates up to 2018-03-27.
  - **Tiingo** for everything else: the price files already downloaded for
    H-full-universe (`research_evidence/full_universe_20260929/data/raw/`)
    are reused read-only. No new Tiingo downloads for C1.
- **Which WIKI ticker:** for each company, every name it had in the
  membership list (its own ticker, `RENAMES`, predecessors) is tried, and
  `.` in a ticker is also tried as `_`. The name with the most rows inside
  the company's 2013–2022 member sessions is used. WIKI files go through the
  same `first_segment` cut as Tiingo files (a gap of more than 30 days ends
  the file).
- **Stitch rule (per company):** Tiingo prices are used wherever Tiingo has
  a bar. WIKI fills only the dates before Tiingo's first bar (or all dates,
  if Tiingo has no file). WIKI's adjusted prices are scaled by one number,
  the median ratio of Tiingo adjusted Close to WIKI adjusted Close over the
  days both have, so returns are unchanged and levels line up. Raw Close and
  Volume come from WIKI's unadjusted columns.
- **Stitch check:** if the two sources overlap on at least 20 days and the
  correlation of their daily Close returns there is below **0.95**, the WIKI
  part of that company is dropped (they are not the same security). Fewer
  than 20 overlap days with Tiingo present: the WIKI part is dropped too,
  since the join can't be checked. Dropped joins are listed in the output.
- **C1 is computed on the stitched files**, with the H-full-universe code
  and thresholds, unchanged. The C1 output lists, for each company, which
  source covered it.
- **Source change (2026-10-16, still before C1):** the official WIKI API
  looks closed to free accounts (the owner checked, and an anonymous request
  was refused). The same WIKI table is read instead from a public Kaggle
  copy: `marketneutral/quandl-wiki-prices-us-equites` (one file,
  `WIKI_PRICES.csv`, same columns as the official table; downloaded without
  a login; zip SHA-256
  `adfd226694c6f3ec2c56b585d973764180a39a3ec516601721e90096dc1de94f`).
  It is an unofficial copy, so its row count and last date are written to
  the output. Every other rule above is unchanged.

### Result: H-wide-universe coverage gate C1 (2026-10-16) — PASS (narrowly)

Source: Quandl WIKI (Kaggle copy, 15,389,314 rows, last date 2018-03-27)
stitched with the H-full-universe Tiingo files. Output:
`research_evidence/wide_universe_20261016/wide_universe_coverage.json`.
No engine run has been made yet.

| | Covered | Needed | Pass? |
|---|---|---|---|
| Companies that left the index (261) | **85.8%** | 85% | yes |
| Current members (442) | 98.2% | 95% | yes |

- **What WIKI added:** 9 companies priced from WIKI alone (among them
  BBBY, JCP, ENDP, MNK, ESV, which later failed or nearly failed) and 5
  stitched WIKI+Tiingo (CVC, LLTC, HAR, HOT, APOL; return correlation 1.0
  on the overlap). That lifted removed-company coverage from Tiingo's
  80.8% to 85.8%.
- **Still missing:** 45 companies, including FRC (First Republic), BMC,
  NYX and MOLX, which have no prices from either source.
- **Joins dropped by the rule:** 56. Most are companies Tiingo already
  covers in full, so nothing is lost. Several dropped as "returns disagree"
  (MSI, XRX, CAG, IR, AAL and others) had spin-offs or mergers, where the
  two sources adjust differently. The rule is kept as written.
- **Honest reading:** the pass is narrow. About 14% of the removed
  companies are still missing, and C1 can't rule out that they are the
  worst ones. Results from U and W should be read with that in mind.

**Next (by the rule):** build the runs step: C2 (source agreement), then
U, W, the random-pick sets, WN3 and the delisting diagnostics.

### More implementation notes for H-wide-universe (2026-10-16, after C1, before any engine run)

Written when the runs step was built, before any feature file or engine
result existed. None of them changes a gate.

- **Sectors:** H-full-universe's SIC lookup, unchanged. For companies that
  stopped trading, the company **name** used for the SEC search comes from
  Wikipedia's "Historical components of the S&P 500" changes table (saved
  in the data folder); Tiingo is asked only when Wikipedia has no name.
  This only changes where the name comes from, not the SIC→sector table.
  No SIC code → `OTHER`, as pre-registered.
- **Features:** the project's own feature code, run offline on the
  stitched prices up to **2023-03-01** (enough for the last 20-day labels
  after 2022-12-30; nothing later is built). Feature rows before
  2012-06-01 are left out of the panels, since no list exists before
  2012-10-01.
- **Cross-sectional ranks:** the `xs_rank_*` columns are recomputed with
  the live rule (`cross_sectional_features.py`: percentile per date and per
  date+sector, sector falls back to market under 6 names, lone value 0.5,
  missing 0.5), using **only that day's eligible rows** of each universe.
  A test checks that the result equals the live function exactly.
- **R0n:** the 62 `WATCHLIST` names on the stitched data, every day, xs
  ranks within those 62 (as the live data does). Like U and W, it uses no
  ML score; the incumbent's regime score doesn't use one.
- **W list:** the same monthly eligibility as U (member that day, 63
  sessions of history, traded in the last 5) with no size limit.
- **Run window:** every run starts on the same 20 start days as H-edge (the
  first sessions of the project panel) and ends on 2022-12-30. A position
  opened in late December 2022 is sold at its normal 20-day exit in January
  2023; that is the only 2023 price any run uses.
- **Order:** R0 and R0n first; if C2 fails, nothing else runs. Then U, W,
  WN3 (top 3 chosen from W's on-time runs before WN3 runs), MU, MW, UD,
  WD. The output file is saved after every run, and a restart skips runs
  already done.
- A smoke test (`--offsets 2 --monkeys 4`) writes to its own file, is
  marked `valid_full_test: false` and is not judged.
- **Corrections after the smoke test (2026-10-16, before any valid run).**
  The smoke test (2 start days, 4 random runs, marked not valid, not
  judged) showed two code problems. Both are fixed before the full run:
  1. **R0n was not the project's recipe.** The note above said the live
     data ranks within the 62 names; that was wrong. `research.py` ranks
     across `WATCHLIST` + `SURVIVORSHIP_TRAINING_TICKERS` (BBBY, FRC) using
     the project's own `SECTOR_MAP`, and the sector-relative features also
     use `SECTOR_MAP`. R0n had used the SIC sectors (7 of the 62 names get
     a different sector, NFLX even `OTHER`). A feature-by-feature check
     found every non-ranked feature matching the project data (correlation
     above 0.98) and only the ranks differing. R0n is now built exactly as
     the project builds `data/`: `SECTOR_MAP`, ranks across the 62 names
     plus BBBY (FRC has no price in the new source), the live rank
     function, in its own folder. Disclosed honestly: the problem was
     noticed because the smoke R0n was far below R0, but the fix only makes
     R0n copy the project's recipe; no setting was tried for its effect on
     the numbers. U and W keep the pre-registered SIC sectors.
  2. **Start days collapsed.** The engine can't start before a panel's first
     row, so with the project panel's 2010 start days every U and W run used
     the same calendar (offsets 0 and 1 gave identical results). U, W and
     their random/delisting/WN3 sets now use the first 20 sessions of their
     own panels (October 2012). R0 and R0n keep the project panel's start
     days.
  3. **Memory.** The second smoke test (which confirmed fixes 1 and 2) was
     stopped by the computer running low on memory while it held both
     ~700-stock panels. The run order is now U, MU, UD, then W, WN3 (top 3
     still chosen from W's on-time runs before WN3 runs), MW, WD, with one
     panel in memory at a time, and feature files are read for the needed
     columns only. No gate or setting changes.

### Result: H-wide-universe (2026-10-16) — EDGE IS MOSTLY THE HAND-PICKED LIST; NO WIDE-UNIVERSE CANDIDATE

Full run: 420 engine runs, `valid_full_test: true`, every run ending
2022-12-30. Raw output:
`research_evidence/wide_universe_20261016/wide_universe_check.json`
(log: `full_run.log`). 2023–2026 was not used; no final exam is run.

| Gate | Rule | Result | Pass? |
|---|---|---|---|
| **C2** source agreement | R0n late median within ±25% of R0 | 508.7 vs 545.2 (93%) | yes |
| **U1** survivorship | U late median > 0 and ≥ 50% of R0n | +79.4 (16% of R0n) | **no** |
| **U2** luck | U on-time median > MU p95 | +70.6 vs −35.1 | yes |
| **W1** width | W late median > 0 and ≥ 50% of R0n | **−31.9** | **no** |
| **W2** skill | W on-time median > MW p95 | −16.9 vs −53.7 | yes |
| **W3** breadth | WN3 late median > 0 and ≥ 50% of W | −120.0 (all 20 runs below QQQ) | **no** |

**Verdicts (by the pre-registered rule):**

- **U: "edge real but mostly list hindsight".** On a fair, rule-based
  62-name list (one that includes companies that later left the index),
  the signal still beats random picks clearly and beats QQQ in 16–18 of
  20 runs. But it keeps only about **16%** of the alpha the hand-picked
  list shows (+79 vs +509 points over 2013–2022). By the rule, the
  backtest alpha should **no longer be used to set expectations**.
- **W: "real but too small or too narrow".** Picking from all ~494
  members, the signal still beats random picks (random picks lose badly:
  median −141), but it **loses to QQQ** (median −32; 7–8 of 20 runs beat
  QQQ). Without its top 3 names (NVDA, BBWI, FCX — 60% of overlay profit)
  every run loses to QQQ. No candidate; by the rule, **stock-picking
  research stops here**, and the incumbent keeps its forward test under
  `FORWARD_TEST_RULE.md`.

**Recorded, not judged:** on-time start-day spread U 228 / W 241 (R0 628);
mean delay cost U −1.1 / W +5.9; delisting allowance changes U not at all
and W by −6 (−23.2 vs −16.9); later-removed companies are 29% of W's
positions and 4% of U's; NVDA is the top contributor in 34 of 40 U runs
and 32 of 40 W runs.

**What it means, in plain words:** the signal does carry some information
(it beats random stock picks in every universe), but the large backtest
alpha comes mostly from the 62-name list having been chosen in hindsight
from companies that became big winners. On an unbiased universe the edge
is small, and on the whole S&P 500 it doesn't beat simply holding QQQ.

**Limits (as written before the run):** about 14% of the companies that
left the index are still missing from the data and could be the worst
ones (which would make U and W look *better*, not worse); SIC sectors are
rougher than the project's; the features were chosen on the 62-name list.
None of these would turn W's result into a win.

**What does not change:** no gate, config, live universe or locked file
changes because of this. The paper incumbent keeps running on paper, real
money stays blocked, and the forward test is judged at its checkpoints.

## Hypothesis H-index-risk (pre-registered 2026-10-16, before any run)

**Owner request:** after H-wide-universe closed stock-picking research,
test the one direction left that doesn't pick stocks: **simple risk rules
on QQQ itself**. The question is not "can we beat QQQ" but "can a fixed,
simple rule give a clearly smoother ride than holding QQQ, at a small and
known cost?" Script (to be written):
`research_evidence/index_risk_20261016/index_risk_check.py`.

**Honest expectation, written down now:** published evidence says rules
like these mostly **cut deep drawdowns** (2008, 2022) and often **cost some
return** in strong bull years through late re-entry and whipsaws. A pass
means "smoother at an acceptable price", not "more money".

**Ideas (2, fixed settings from the literature, nothing tuned):**

| Idea | Rule | Fixed settings |
|---|---|---|
| **T** trend | On the last session of each month, hold 100% QQQ if QQQ's Close is above its 200-session average, otherwise 100% BIL. | 200 sessions; monthly |
| **V** volatility target | On the last session of each month, QQQ weight = min(1, 20% ÷ QQQ's annualised volatility of the last 63 sessions); the rest in BIL. | 20% target; 63 sessions; monthly; no leverage |

**Reference:** buy-and-hold QQQ (**B**). Cash is BIL in all three.

**Trading assumptions:** the signal uses that day's Close; trades happen at
the **next session's Open** (as the paper strategy does). Cost **5 bps** per
unit of weight traded. Stress version: one more session of delay **and**
25 bps per unit traded. Daily prices from the project's `data/QQQ.parquet`
and `data/BIL.parquet` (adjusted).

**Windows:** BIL starts on 2007-05-30, so the **decision window is
2007-07-02 to 2022-12-30** (includes 2008, 2020 and 2022). This differs
from the stock-picking rule (2013–2022) on purpose: risk rules can only be
judged across real crashes, and nothing here is tuned, so a longer window
adds evidence without adding choice. **2023-01-03 to the latest date** is
the exam, used once, only for an idea that passes.

**Measures:** CAGR; Sharpe ratio of daily returns over BIL (annualised);
maximum drawdown; and the share of months invested in QQQ (T) or the
average QQQ weight (V).

**Decision gates (decision window, each idea against B):**

- **R1 (smoother):** max drawdown at least **10 percentage points smaller**
  than B's.
- **R2 (not worse per unit of risk):** Sharpe ≥ B's Sharpe.
- **R3 (affordable):** CAGR ≥ B's CAGR **minus 3 points** a year.
- **R4 (robust):** R1 and R2 still hold in the stress version (one more
  session late, 25 bps).

**Final exam (only for ideas passing R1–R4), 2023 to the latest date:**
max drawdown not worse than B's **and** Sharpe ≥ B's Sharpe minus 0.20.
(2023–2026 had no deep crash, so the exam only checks that the rule
didn't break or bleed badly; it can't confirm the crash protection.)

**Verdict per idea:** "passes", "fails decision gates" or "fails the exam".
Ideas that fail are not re-tested with other settings (window, threshold,
target). **Recorded, not judged:** yearly returns side by side, number of
switches per year, and how each idea did in 2008, 2020 and 2022.

**What a pass means:** evidence only. It doesn't change the paper bot, any
gate or any locked file. It gives the owner a tested, simple option for
money held in an index fund. Using it with real money is the owner's own
decision.

### Implementation notes for H-index-risk (2026-10-16, before any run)

None of them changes a gate.

- **Data:** the local `data/QQQ.parquet` (from 1999) and `data/BIL.parquet`
  (from 2007-05-30), adjusted, last date 2026-09-28. The 200- and 63-session
  signals use QQQ's full history, so both rules have a signal at the first
  month end (2007-06-29).
- **Timing:** each month-end target is traded at the Open of the next
  session (stress: the one after). Between trades both holdings move with
  their own prices (the volatility-target weight drifts within the month).
- **Costs:** the first purchase pays on the whole amount for every rule
  (B, T and V alike); later trades pay on the weight changed.
- **Sharpe:** daily return minus BIL's daily return, mean ÷ standard
  deviation × √252. **CAGR:** from calendar time. **Max drawdown:** from
  daily closes.
- **Exam:** each rule starts fresh at the 2023-01-03 Open with the target
  decided on 2022-12-30.

### Result: H-index-risk (2026-10-16) — V (volatility target) PASSES; T (trend) fails the exam

Raw output: `research_evidence/index_risk_20261016/index_risk_check.json`.
Data to 2026-09-28.

**Decision window 2007-07-02 to 2022-12-30 (B = buy and hold QQQ):**

| | CAGR | Sharpe | Max drawdown | Avg QQQ weight |
|---|---|---|---|---|
| **B** hold QQQ | 12.7% | 0.61 | −53.4% | 100% |
| **T** trend | 11.4% | 0.68 | −28.6% | 79% |
| **V** vol target | 11.6% | 0.64 | −38.1% | 89% |

| Gate | T | V |
|---|---|---|
| R1 drawdown ≥ 10 pts smaller | yes (25 pts) | yes (15 pts) |
| R2 Sharpe ≥ B's | yes | yes |
| R3 CAGR ≥ B's − 3 pts | yes (−1.3) | yes (−1.1) |
| R4 holds one session late + 25 bps | yes (DD −28.6, Sharpe 0.66 vs 0.61) | yes (DD −38.2, Sharpe 0.62 vs 0.61) |

**Exam 2023-01-03 to 2026-09-28 (used once):**

| | CAGR | Sharpe | Max drawdown | Exam |
|---|---|---|---|---|
| B | 31.7% | 1.28 | −22.8% | — |
| T | 20.8% | 0.92 | −13.6% | **fails** (Sharpe more than 0.20 below B's) |
| V | 27.5% | 1.17 | −21.8% | **passes** |

**Verdicts (by the rule):** **V passes. T fails the exam.** T is not
re-tested with other settings.

**Crash years (recorded, not judged):** 2008: B −41.7%, T −20.1%, V −29.5%.
2020: B +48.4%, T +27.7%, V +15.5%. 2022: B −32.6%, T −7.1%, V −23.5%.

**What it means, in plain words:** the volatility-target rule (hold less
QQQ when the market gets jumpy, checked once a month) gave a somewhat
smoother ride at a small cost: the worst fall over 2007–2022 was −38%
instead of −53%, for about 1 point a year less return, and it held up in
the strong 2023–2026 market (about 4 points a year behind QQQ, with a
similar worst fall). It is **not** crash-proof: it still lost 30% in 2008
and 23% in 2022. The trend rule protected far more in crashes but lagged
too much in the recent bull market, and the rule is the rule.

**What does not change:** the paper bot, every gate and every locked file.
V is a tested option for the owner's own index money only. Using it is the
owner's decision.

## 2026-10-21 revalidation: core-alpha cannot be renewed; paper moves to V

**What happened:** the live core-alpha config was approved on 2026-09-02 and
hit its 45-day expiry on 2026-10-19 (`LIVE_CONFIG_MAX_AGE_DAYS`). Every
workflow failed from then on. A fresh `--fixed-frozen-baseline` walk-forward
was run on new data after two bug fixes (commit 7c4c627):
- the KeyError on `nested_params`;
- the current-year fold crashing on its unfinished last trade, which had
  silently dropped 2026.

**Result:** with all 14 years scored, the incumbent **fails**
`cost_stress_approval`. Only 8 of 14 years pass the inner cost-stress check,
and the rule needs ≥60%. The 9/2 approval had 11 of 14.

**Why (A/B against the 9/2 code `df996e9`):**
- **The data is the main cause.** The 9/2 code, run on today's data, also
  loses 2019 (+3.7% → −14.2% vs QQQ) and 2021 (+12.6% → +1.1%).
- **Score inputs make no difference.** Swapping in the 9/2 feature grades and
  adaptive weights changes nothing (Sharpe 1.66, still fails).
- **What it means:** a top-3 portfolio flips its picks on tiny price
  differences, so this gate passes or fails on data noise. That matches the
  start-day result (holdout alpha −72%..+72%).

**The gate is not lowered.** Core-alpha stays unapproved.

**Decision (owner, 2026-10-21):** the paper account switches to rule V
(H-index-risk) from the 2026-10-30 signal. It is judged by Forward Test Rule
FV (`V_RULE_FORWARD_TEST.md`), which was written before the first V trade.

## Hypothesis H-multi-asset (pre-registered 2026-10-25, before any run)

**Owner request:** "is there no way to improve returns?" Stock picking is
closed (H-wide-universe), and V is fixed while its forward test runs
(`V_RULE_FORWARD_TEST.md`). The one direction left is to **spread the risk
across assets that don't crash together** (stocks, long Treasuries, gold),
so the mix swings less. A smoother mix can then **borrow** to reach V's
risk level and might earn more than V for the same risk. Script (to be
written): `research_evidence/multi_asset_20261025/multi_asset_check.py`.

**Honest expectation, written down now:**
- Without borrowing, a stocks/bonds/gold mix usually **earns less** than
  QQQ-heavy V. It may still win on return per unit of risk.
- With borrowing, it can earn more. Two things can sink it: interest on the
  loan, and years when bonds and stocks fall together. 2022 is the known
  bad case: TLT fell about 30%.
- It may simply fail, like the earlier new-edge rounds.

**Ideas (2, fixed settings, nothing tuned):**

| Idea | Rule | Fixed settings |
|---|---|---|
| **M** mix, no borrowing | On the last NYSE session of each month: <br>• each asset's volatility = std of its last 63 daily returns (ddof=1) × √252; <br>• base weights ∝ 1 ÷ volatility (inverse-volatility), summing to 1; <br>• the mix's volatility = std of the last 63 daily returns of the base-weighted mix × √252 (this counts how the assets move together); <br>• scale k = min(1, 20% ÷ mix volatility). Weights = k × base; the rest (1 − k) in BIL. | Assets QQQ, TLT, GLD; 63 sessions; 20% target (same as V); monthly; gross ≤ 1 |
| **ML** mix, with borrowing | The same, but k = min(2, 20% ÷ mix volatility). When k > 1, the part above 1 is borrowed. | As M, but gross ≤ 2 (the US overnight margin limit). Borrowing cost: BIL's return + 2.0 points a year |

**Reference:** **V** as it runs in paper: QQQ weight = min(1, 20% ÷ QQQ's
63-session volatility), rest in BIL. **B** = buy-and-hold QQQ is recorded
too, but the gates compare with V, because V is what the money follows now.

**Trading assumptions (same as H-index-risk):**
- The signal uses that day's Close; trades happen at the **next session's Open**.
- Costs are **5 bps** per unit of weight traded, on every ETF leg including BIL.
- Between trades, the weights drift with prices.
- **Stress version:** one more session of delay, **25 bps**, and a borrowing
  cost of BIL + **4.0** points.

**Windows:**
- **Decision window: 2007-07-02 to 2022-12-30**, the same as H-index-risk.
  BIL starts 2007-05-30, and GLD and TLT have the 63-session history by then.
- **Sub-periods, for a luck check:** 2007-07..2012, 2013..2017, 2018..2022.
- **Exam: 2023-01-03 to the latest date**, used once, only for an idea that
  passes. It is not blind to market history: everyone knows bonds were weak
  and gold strong in 2023–2026. That is why a pass also needs the forward
  shadow (below).

**Measures:**
- CAGR;
- Sharpe of daily returns over BIL (mean ÷ std × √252);
- max drawdown from daily values;
- average gross exposure;
- average weight per asset;
- turnover per year.

**Decision gates (decision window):**

For **M** (is the mix really smoother?):
- **M1:** Sharpe ≥ V's Sharpe **+ 0.10**.
- **M2:** max drawdown not worse than V's.
- **M3:** M1 and M2 still hold in the stress version.

For **ML** (does it really earn more?):
- **L1 (more return):** CAGR ≥ V's CAGR **+ 1.0 point** a year.
- **L2 (not more pain):** max drawdown no more than **5 points worse** than V's.
- **L3 (risk paid for):** Sharpe ≥ V's Sharpe.
- **L4 (not luck):** CAGR above V's in **at least 2 of the 3** sub-periods.
- **L5 (robust):** L1 and L3 still hold in the stress version, compared with
  V's stress version.

**Final exam (only for an idea that passes all its gates), 2023 to the
latest date:**
- Sharpe ≥ V's Sharpe − 0.20;
- max drawdown no more than 5 points worse than V's.

**Verdict per idea:** "passes", "fails decision gates" or "fails the exam".
A failed idea is not re-tested with other assets (IEF instead of TLT, say),
a different target, lookback, borrowing limit or window.

**Recorded, not judged:**
- yearly returns side by side;
- 2008, 2020 and 2022 on their own;
- how often ML hits the 2× limit;
- what share of ML's return goes on interest.

**What a pass means:**
- **Evidence only.** It doesn't change the paper bot, V, any gate or any
  locked file.
- The paper bot never borrows today: it caps spending at min(cash, buying
  power). Trading ML for real would need the owner's decision, a code change
  and its own forward test.
- After a pass, the next step is a **shadow forward test**. ML (or M) is
  computed every month from 2026-11 with no orders, and judged next to V at
  V's checkpoints (12 and 24 months) by a rule written before it starts.

### Implementation notes for H-multi-asset (2026-10-25, before any run)

None of them changes a gate.

- **Data check D1 (before the engine runs):**
  - every Close must be total-return adjusted (dividends and interest included);
  - the local `data/TLT.parquet` has a separate `dividends` column and
    ends on 2026-10-01, so it may not be adjusted;
  - check each of QQQ, TLT, GLD and BIL against Alpaca CLI bars
    (`adjustment=all`, the method of `v_rule_alpaca_crosscheck_20261025`);
  - if any local file's daily returns differ from Alpaca's by more than
    0.5% on any day, outside known corporate-action dates, **all four**
    use Alpaca's adjusted bars instead;
  - the choice is recorded before the engine runs.
- **Same dates:** all four assets must have a bar. A day missing any asset
  is dropped from the price table, never filled forward. More than 1% of
  sessions missing in the decision window = D1 fails = "not testable".
- **First purchase:** pays cost on the whole amount for every rule (V, M,
  ML alike). Later trades pay on the weight changed.
- **Borrowing:** each day ML holds gross g > 1, it pays (g − 1) ×
  (BIL's daily return + 2.0% ÷ 252), or + 4.0% ÷ 252 in the stress version.
  It holds no BIL while g > 1.
- **V inside this test** is recomputed by the same engine with the same
  dates and costs, so the comparison is fair. It must match the H-index-risk
  V numbers within 0.3 points of CAGR in the decision window, as a plumbing
  check. If it doesn't, the engine is fixed before any M/ML number is read.
- **Exam:** each rule starts fresh at the 2023-01-03 Open, with the target
  decided on 2022-12-30.

### More implementation notes for H-multi-asset (2026-10-25, after D1, before any engine run)

**D1 result.** Alpaca adjusted bars (SIP, `adjustment=all`) were compared
with the local files. They exist only from 2016-01-04
(`research_evidence/multi_asset_20261025/raw/`).

| ETF | Days compared | Days with a return gap > 0.5% | Growth, local vs Alpaca |
|---|---|---|---|
| QQQ | 2,715 | 0 (max 0.18%) | 7.083 vs 7.093 |
| TLT | 2,702 | 0 (max 0.40%) | 0.864 vs 0.866 |
| GLD | 2,715 | 4 (2020-03-12, 13, 16, 17) | 3.682 vs 3.670 |
| BIL | 2,715 | 0 (max 0.03%) | 1.259 vs 1.258 |

- **TLT is adjusted.** It grows the same as Alpaca's total-return bars; the
  `dividends` column is extra information. The worry in the first notes is
  cleared.
- **The 4 GLD days are the March 2020 market-wide circuit-breaker days,
  and the error is on Alpaca's side:**
  - Alpaca's 2020-03-16 close equals that day's open exactly, for GLD and
    for IAU (another gold ETF) alike;
  - on 2020-03-12, IAU (Alpaca) fell 4.0%, matching local GLD's −4.0%,
    while Alpaca GLD shows −2.3%;
  - both sources are back together by 2020-03-18 (140.70 vs 140.69).
  - So these are not real price differences, and the switch to Alpaca bars
    is not triggered.
- Switching was also impossible: Alpaca has no bars before 2016, and the
  decision window starts in 2007.
- **Decision: all four ETFs use the local `data/*.parquet` files.**
- **Exam end date:** local TLT ends 2026-10-01. Under the same-dates rule
  the exam runs from 2023-01-03 to **2026-10-01**. TLT is not patched with
  bars from another source.

### Result: H-multi-asset (2026-10-25) — M (mix, no borrowing) PASSES but earns less; ML (mix with borrowing) FAILS

- **Raw output:** `research_evidence/multi_asset_20261025/multi_asset_check.json`.
- **Code:** commit 35fe597, written before this one run.
- **Data:** to 2026-10-01; all four ETFs present on every session (D1).
- **Engine check:** V recomputed here gives CAGR 11.54% vs 11.57% in
  H-index-risk (gap 0.03, limit 0.3). The tiny gap comes from charging
  costs on the BIL leg too, as pre-registered.

**Decision window, 2007-07-02 to 2022-12-30:**

| | CAGR | Sharpe | Max drawdown | Avg gross | Avg weights QQQ / TLT / GLD |
|---|---|---|---|---|---|
| B hold QQQ | 12.7% | 0.61 | −53.4% | 1.00 | 1.00 / – / – |
| **V** (paper rule) | 11.5% | 0.64 | −38.2% | 0.89 | 0.89 / – / – |
| **M** mix, no borrowing | 9.0% | **0.88** | **−25.1%** | 1.00 | 0.29 / 0.38 / 0.34 |
| **ML** mix, up to 2× | **13.8%** | 0.78 | −39.7% | 1.90 | 0.55 / 0.72 / 0.64 |

**Stress version (one session late, 25 bps, borrowing at BIL + 4):**

| | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| V | 11.0% | 0.61 | −38.4% |
| M | 8.8% | 0.86 | −25.2% |
| ML | 11.5% | 0.66 | −42.5% |

**CAGR by sub-period:**

| | 2007–2012 | 2013–2017 | 2018–2022 |
|---|---|---|---|
| V | 7.7% | 19.8% | 8.0% |
| M | 14.8% | 6.9% | 5.0% |
| ML | **24.9%** | 11.2% | 5.3% |

**Gates:**

| Gate | Result |
|---|---|
| M1 Sharpe ≥ V + 0.10 | **yes** (0.88 vs 0.64) |
| M2 drawdown not worse than V | **yes** (−25.1 vs −38.2) |
| M3 both hold in stress | **yes** (0.86 vs 0.61; −25.2 vs −38.4) |
| L1 CAGR ≥ V + 1 point | yes (13.8 vs 11.5) |
| L2 drawdown ≤ 5 points worse | yes (−39.7 vs −38.2) |
| L3 Sharpe ≥ V | yes (0.78 vs 0.64) |
| L4 beats V in ≥ 2 of 3 sub-periods | **no** (only 2007–2012) |
| L5 L1 and L3 hold in stress | **no** (stress CAGR 11.5 vs 11.0 + 1) |

**Exam, 2023-01-03 to 2026-10-01 (M only, used once):**

| | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| B | 31.9% | 1.28 | −22.8% |
| V | 27.6% | 1.18 | −21.8% |
| M | 15.5% | 0.99 | −10.5% |

M passes the exam: its Sharpe is within 0.20 of V's, and its drawdown is
not worse.

**Verdicts:**
- **M passes.**
- **ML fails decision gates.** It is not re-tested with other assets,
  targets, leverage or windows.

**Recorded, not judged:**
- **Crash years (V / M / ML):**
  - 2008: −29.6 / **+8.0** / −1.6
  - 2020: +15.4 / +26.4 / +37.5
  - 2022: −23.5 / −19.3 / **−32.8** (bonds and stocks fell together)
- ML sat at the 2× limit in 76% of months.
- Interest ate 20% of ML's gain before interest.

**What this means in plain words:**
- **The return idea (ML) failed.** All of its extra return came from
  2007–2012, the end of a 30-year bond rally plus a gold boom. In 2013–2022
  it earned less than V. Under stress the gap shrinks to about half a point
  a year, and 2022 hit it hard. Borrowing to buy a mix does not reliably
  beat V.
- **The risk idea (M) passed, as expected and as written down before the
  run.** It is much smoother:
  - worst fall about −25%, against V's −38%;
  - it made money in 2008;
  - but it earns clearly less: 9.0% vs 11.5% a year over 2007–2022, and
    15.5% vs 27.6% in 2023–2026.
- So M is a "sleep better, earn less" option, not a way to earn more.
  Most of its smoothness also came in the 2007–2012 bond rally, which
  rising rates may not repeat.

**What does not change:** the paper bot, V, every gate and every locked file.
Under the pre-registration, the next step for a passing idea is a
**shadow forward test**: M computed monthly from 2026-11 with no orders,
judged next to V by a rule written before it starts. Whether to set one up
is the owner's call. M answers a different question (less risk) from the
owner's question (more return).

## Hypothesis H-crypto-trend (pre-registered 2026-12-26, before any data download or run)

**Owner request:** test a genuinely untested, non-equity market using free
data and Alpaca-compatible execution (`Alpaca Crypto` spot, no leverage, no
shorting). Script (to be written):
`research_evidence/crypto_trend_20261226/crypto_trend_check.py`.

**Question:** Can a simple, fixed, long-only spot crypto trend +
volatility-target rule on `BTC-USD` and `ETH-USD` deliver a higher Sharpe
ratio and much shallower drawdowns than buy-and-hold BTC **and** beat Rule
V (`QQQ`/`BIL`) on return and/or risk-adjusted return after realistic
Alpaca Crypto Tier-1 fees?

**Honest expectations & limits (written down before any run):**
- Crypto moves in long retail-driven cycles with 70–85% crashes, where
  simple trend filters historically protect capital. Sideways chop plus
  30–60 bps Alpaca Crypto fees can bleed returns during directionless
  periods.
- **Hindsight disclosure:** picking `BTC-USD` and `ETH-USD` today has
  hindsight, though BTC was already #1 by market cap in 2014 and ETH was
  #2 by 2017 (far less hindsight than picking NVDA out of 500 stocks).
  Even so, their survivor status should be kept in mind when reading
  returns.
- No live code, locked file, or Rule V paper trading setting changes here.

**Assets & eligibility:**
- `BTC-USD`: eligible throughout the decision window (`2015-05-01` onward,
  after >200 calendar days from yfinance's `2014-09-17` start).
- `ETH-USD`: joins automatically at the first month-end once it has at
  least **200 calendar days** of price history (`2018-05-31`, traded at
  the `2018-06-01` Open).
- Equal slot weight per eligible coin: `100%` BTC before ETH is eligible;
  `50%` BTC / `50%` ETH after.
- Idle cash earns **0%** (uninvested USD on Alpaca Crypto; conservative).
  Excess returns for Sharpe subtract daily `BIL` total return
  (forward-filled across weekends/holidays with 0% daily return on closed
  days).

**Fixed rules (signal at last calendar day Close of each month; trade at next calendar day Open):**

| Rule | Description | Fixed settings |
|---|---|---|
| **CT** | Crypto Trend (binary 0/1) | For each eligible coin, hold its equal slot if `Close > 200-day SMA` (200 calendar days inclusive), else `0.0`. |
| **CV** | Crypto Trend + 40% Vol Target | Same trend filter; when above 200-day SMA, coin weight = `slot × min(1.0, 0.40 / vol_60d)` where `vol_60d = std(last 60 daily returns, ddof=1) × sqrt(365)`. Rest in 0% USD cash. Gross ≤ 1.0. |
| **CV20** | Crypto Trend + 20% Vol Target | Same as `CV` with `0.20` target (matching Rule V's 20% vol budget). |

**References (recomputed on the exact same windows):**
- **BH:** Buy-and-hold `BTC-USD` (bought once at window start Open,
  30 bps initial cost, held passively).
- **V:** Rule V (`QQQ` weight = `min(1, 20% / 63-session QQQ vol)`, rest
  in `BIL`, month-end NYSE close → next NYSE open, 5 bps base / 25 bps +
  1 extra session delay stress).
- **B_QQQ:** Buy-and-hold `QQQ` (recorded for context only).

**Crypto trading costs (Alpaca Crypto Tier-1 fee schedule: 15 bps maker / 25 bps taker):**
- **Base:** **30 bps** per unit of crypto weight changed (first purchase
  pays on initial crypto weight bought; USD cash leg pays 0 bps).
- **Stress:** **60 bps** per unit of crypto weight changed + **1 extra
  calendar day of delay** (trade 2 calendar days after month-end Close).

**Step 0 — Data gate D1 (checked before any strategy run):**
- Download `BTC-USD`, `ETH-USD`, `QQQ`, `BIL` from yfinance
  (`auto_adjust=True` for QQQ/BIL, `auto_adjust=False` for BTC/ETH) into
  `research_evidence/crypto_trend_20261226/data/`. Never write to `data/`.
- Cross-check `BTC-USD` and `ETH-USD` against Alpaca's free crypto bars
  endpoint (`https://data.alpaca.markets/v1beta3/crypto/us/bars`,
  `timeframe=1Day`, `2021-01-01` onward, paginated via `next_page_token`).
  Record overlap days, weekly return correlation (must be **≥ 0.98**) and
  cumulative growth ratio over the overlap (must be within **±5%**,
  allowing for minor UTC/CT bar cutoff differences).
- Cross-check `QQQ` and `BIL` against local `data/QQQ.parquet` and
  `data/BIL.parquet` over their overlap (daily return correlation
  **≥ 0.999**, cumulative growth ratio within **±1%**).
- Missing calendar days in `BTC-USD` (`2015-05-01..2022-12-31`) and
  `ETH-USD` (`2018-06-01..2022-12-31`) must each be **< 1%**.
- If D1 fails, stop ("not testable with this source") and do not run the
  engine.

**Windows:**
- **Decision window:** `2015-05-01` to `2022-12-31`.
- **Sub-periods (G3):** `2015-05-01..2018-12-31` and
  `2019-01-01..2022-12-31`.
- **Exam window (used ONCE, only for rules passing G1–G4):** `2023-01-01`
  to the latest common date across all four series.

**Decision gates (decision window):**
- **G1 (Beats BH on risk):** max drawdown ≥ `BH max drawdown + 20.0`
  percentage points (at least 20 pts shallower) **AND** Sharpe ≥ BH's
  Sharpe.
- **G2 (Beats Rule V on same window):**
  - For `CT` and `CV`: CAGR ≥ `V CAGR + 3.0` pts/yr **AND** Sharpe ≥
    `V Sharpe + 0.15`.
  - For `CV20`: Sharpe ≥ `V Sharpe + 0.20` **AND** max drawdown ≥
    `V max drawdown` (not worse than V).
- **G3 (Not one lucky cycle):** In **both** sub-periods (`2015–2018` and
  `2019–2022`), Sharpe ≥ BH's sub-period Sharpe **AND** total return > 0%.
- **G4 (Survives stress):** G1 and G2 still hold under stress (60 bps +
  1 extra calendar day delay for crypto; 25 bps + 1 extra NYSE session
  delay for V).

**Final exam gates (2023–latest, ONLY for rules passing G1–G4):**
- **E1:** Max drawdown ≥ BH's exam max drawdown (and for `CV20`, ≥
  `V exam max drawdown - 5.0` pts).
- **E2:** Exam Sharpe ≥ `V exam Sharpe - 0.20`.
- **E3:** Exam CAGR ≥ `BIL exam CAGR + 5.0` pts/yr.

**What pass/fail means:**
- Evidence only. No locked files, live config, or Rule V settings change.
- Failed ideas are **not** re-tested with other windows, lookbacks, or
  vol targets.
- Passing ideas would still need owner approval, a separate Alpaca Crypto
  execution design, and a pre-registered forward test before any paper
  or live trading.

### Implementation notes for H-crypto-trend (2026-12-26, after D1, before any engine run)

**D1 result: PASS.** Output:
`research_evidence/crypto_trend_20261226/crypto_trend_d1.json`. All four
series downloaded from `yfinance` into
`research_evidence/crypto_trend_20261226/data/` (main `data/` untouched).

| Series | Overlap | Correlation | Growth gap | Missing (decision) | Pass? |
|---|---|---|---|---|---|
| `BTC-USD` vs Alpaca `BTC/USD` | 2,185 days (`2021-01-01..2026-12-25`) | `0.9996` (weekly) | `+0.141%` | `0.0%` | yes |
| `ETH-USD` vs Alpaca `ETH/USD` | 2,185 days (`2021-01-01..2026-12-25`) | `0.99976` (weekly) | `+0.049%` | `0.0%` | yes |
| `QQQ` vs local `data/QQQ.parquet` | 4,981 days (`2007-01-03..2026-10-20`) | `1.0` (daily) | `−0.183%` | — | yes |
| `BIL` vs local `data/BIL.parquet` | 4,880 days (`2007-05-30..2026-10-20`) | `1.0` (daily) | `−0.002%` | — | yes |

- Latest common date across all four series: `2026-12-24`.
- Note: a tiny floating-point tolerance (`_EPS = 1e-9`) was added to gate
  comparisons in `crypto_trend_check.py` before any real run so exact
  rounded boundaries (e.g. `1.1 - 0.20 == 0.9000000000000001`) do not fail
  on binary rounding noise. No threshold changed.

### Result: H-crypto-trend (2026-12-26) — ALL THREE RULES FAIL (CV & CV20 fail the 2023–2026 exam)

- **Raw output:** `research_evidence/crypto_trend_20261226/crypto_trend_check.json`.
- **Data:** `yfinance` bars cross-checked with Alpaca Crypto (D1 passed);
  latest common date `2026-12-24`; `ETH-USD` first eligible signal
  `2018-05-31` (traded `2018-06-01`).

**Decision window, `2015-05-01` to `2022-12-31` (base fees: 30 bps crypto / 5 bps ETF):**

| Rule | CAGR | Sharpe (vs BIL) | Max DD | Turnover/yr | Avg BTC / ETH / Cash |
|---|---|---|---|---|---|
| **BH** (hold BTC) | 74.0% | 1.120 | −83.4% | 0.13 | 100% / 0% / 0% |
| **CT** (200d trend) | 90.0% | 1.334 | −66.2% | 1.87 | 46% / 15% / 39% |
| **CV** (trend + 40% vol) | 57.9% | **1.403** | −33.3% | 1.87 | 31% / 7% / 62% |
| **CV20** (trend + 20% vol) | 30.6% | 1.380 | **−19.0%** | 1.25 | 17% / 4% / 79% |
| **V** (paper rule QQQ/BIL) | 10.3% | 0.550 | −28.6% | 0.78 | QQQ 89% / BIL 11% |
| **B_QQQ** (hold QQQ) | 13.4% | 0.623 | −35.1% | 0.13 | QQQ 100% |

**Stress version (60 bps + 1 extra calendar day for crypto; 25 bps + 1 session for V):**

| Rule | CAGR | Sharpe | Max DD |
|---|---|---|---|
| **CT** | 88.4% | 1.320 | −68.9% |
| **CV** | 56.2% | 1.380 | −35.0% |
| **CV20** | 29.8% | 1.361 | −19.3% |
| **V** | 9.7% | 0.522 | −28.6% |

**Decision gates (2015–2022):**

| Rule | G1 (vs BH risk) | G2 (vs V) | G3 (both sub-periods) | G4 (stress) | Passes decision? |
|---|---|---|---|---|---|
| **CT** | **no** (−66.2% vs −63.4% req.) | yes | yes | **no** (G1 fails) | **no** |
| **CV** | yes | yes | yes | yes | **yes** |
| **CV20** | yes | yes | yes | yes | **yes** |

**Sub-periods (Sharpe / Total return):**
- `2015–2018`: BH 1.381 (+1482%), CT 1.522 (+1821%), CV 1.643 (+832%),
  CV20 1.631 (+286%), V 0.644 (+46%).
- `2019–2022`: BH 0.862 (+340%), CT 1.139 (+615%), CV 1.142 (+256%),
  CV20 1.102 (+101%), V 0.494 (+48%).

**One-time final exam, `2023-01-01` to `2026-12-24` (`BIL` CAGR = `4.51%`):**

| Rule | CAGR | Sharpe (vs BIL) | Max DD | E1 (DD) | E2 (Sharpe vs V) | E3 (CAGR ≥ BIL+5%) | Exam verdict |
|---|---|---|---|---|---|---|---|
| **BH** (hold BTC) | 31.4% | 0.717 | −65.5% | — | — | — | — |
| **V** (paper rule) | 22.9% | 0.933 | −21.8% | — | — | — | — |
| **B_QQQ** (hold QQQ) | 27.1% | 1.050 | −22.8% | — | — | — | — |
| **CT** *(not eligible, info)* | −3.0% | 0.004 | −62.3% | — | — | — | — |
| **CV** | **−1.4%** | **−0.031** | −52.8% | yes | **no** | **no** | **FAIL** |
| **CV20** | **+0.4%** | **−0.169** | −30.3% | **no** | **no** | **no** | **FAIL** |

**Exam yearly returns (`2023 / 2024 / 2025 / 2026`):**
- **BH:** `+154.6% / +121.1% / −6.3% / −43.8%`
- **CT:** `+32.6% / +37.4% / −31.6% / −28.8%`
- **CV:** `+27.3% / +34.0% / −23.8% / −27.3%`
- **CV20:** `+14.7% / +18.2% / −12.6% / −14.3%`
- **V:** `+45.8% / +25.5% / +12.9% / +9.7%`
- **B_QQQ:** `+53.4% / +25.6% / +20.8% / +11.4%`

**Verdicts (by the pre-registered rule):**
- **CT:** fails decision gates (G1, G4).
- **CV:** fails the exam (E2, E3).
- **CV20:** fails the exam (E1, E2, E3).

**What this means in plain words:**
- The 2023–2026 holdout exam caught a classic crypto regime shift. On
  `2015–2022` alone, `CV` and `CV20` looked extraordinary (Sharpe `1.40`
  and `1.38`, beating both BTC on risk and Rule V by a huge margin).
- In `2023–2026`, monthly 200-day trend following on BTC/ETH fell apart:
  it lagged hard during the `2023–2024` rallies (late entry + 50% ETH
  drag + vol scaling), got whipsawed badly in `2025` (`CV −23.8%` while
  BTC only slipped `−6.3%`), and still lost `−27.3%` in `2026` while
  holding half the portfolio in `0%` USD cash as T-bills paid `4.5%/yr`.
- By the pre-registered rule, **none** of `CT`, `CV`, or `CV20` is
  re-tested with different lookbacks, rebalance cadences, coin lists, or
  vol targets.

**What does not change:** Rule V, the live paper bot, every gate, and
every locked file remain untouched.

## Hypothesis H-macro-trend (pre-registered 2026-12-26, before any data download or run)

**Owner request:** close out the free-data, Alpaca-compatible, unlevered
ETF research space with a genuine multi-asset macro trend test across
stocks, bonds, gold, broad commodities, and the US dollar (with risk-off
cash earning T-bill yield in `BIL`). Script (to be written):
`research_evidence/macro_trend_20261226/macro_trend_check.py`.

**Question:** In `H-multi-asset`, static inverse-vol `QQQ`/`TLT`/`GLD`
(**M**) was smoother than Rule **V** (Sharpe `0.88` vs `0.64`, max DD
`−25.1%` vs `−38.2%`), but lost `−19.3%` in `2022` when stocks and bonds
fell together, and 2× leveraged **ML** failed (`−32.8%` in 2022). Can
adding a **200-session trend filter** plus two inflation/crisis
diversifiers (**`DBC`** broad commodities and **`UUP`** US Dollar) across
5 macro ETFs (`QQQ`, `TLT`, `GLD`, `DBC`, `UUP`, parking risk-off cash in
**`BIL`**) beat both Rule **V** and Rule **M** on Sharpe and drawdown —
without leverage — and hold up in `2023–2026`?

**Honest expectations & limits (written down before any run):**
- Commodities (`DBC`) and USD (`UUP`) plus a trend filter target
  inflation shocks like `2022` as well as deflation crashes like `2008`,
  while idle risk-off slots earn `BIL` T-bill yield (unlike
  `H-crypto-trend`'s `0%` USD cash).
- Unlevered multi-asset macro trend will almost certainly earn **lower
  raw CAGR** than `QQQ` / Rule V in strong equity bull runs (`2013–2021`,
  `2023–2026`). This is a **Sharpe & drawdown** hypothesis, not a `QQQ`
  CAGR-beater. Whipsaws in choppy commodities/bonds/FX can also drag
  returns below `BIL`.
- No live code, locked file, or Rule V setting changes here.

**Universe:**
- Risky macro ETFs (5): `QQQ` (US equities), `TLT` (long US Treasuries),
  `GLD` (gold), `DBC` (broad commodities), `UUP` (US Dollar Index).
- Cash ETF: `BIL` (1–3 Month US T-Bills).

**Two fixed unlevered rules (gross ≤ 1.0; signal at month-end NYSE Close, trade at next NYSE Open):**

| Rule | Description | Fixed settings |
|---|---|---|
| **MT** | Macro Trend (fixed inverse-vol slots) | Compute each of the 5 ETFs' 63-session annualised volatility (`std(ddof=1) × sqrt(252)`). Base slot `base_i = (1 / vol_i) / sum(1 / vol_j)`. Hold `base_i` if `Close_i > 200-session SMA_i` (inclusive), else `0.0`. Remainder goes to `BIL`. |
| **MTV** | Macro Trend + 20% Vol Target (reallocated across trending assets) | Filter to the 5 ETFs with `Close_i > 200-session SMA_i`. If none qualify, hold `100% BIL`. Otherwise compute inverse-vol base weights across the **trending** subset (`base_i ∝ 1 / vol_i`, summing to `1.0`), compute the 63-session annualised volatility of that trending mix (`mix_vol`, counting cross-asset correlations), and scale by `k = min(1.0, 0.20 / mix_vol)`. Hold `k × base_i`, rest (`1.0 - k`) in `BIL`. Gross ≤ 1.0. |

**References (recomputed on the exact same dates and cost model):**
- **V:** Rule V (`QQQ` = `min(1, 20% / 63-session QQQ vol)`, rest in `BIL`).
- **M:** Rule M from `H-multi-asset` (`QQQ`/`TLT`/`GLD` inverse-vol, 20%
  mix vol target, gross ≤ 1.0, rest in `BIL`).
- **B_QQQ:** Buy-and-hold `QQQ` (recorded for context only).

**Costs & stress (exact same as `H-multi-asset`):**
- **Base:** **5 bps** per unit of weight changed, summed across all 6 ETF
  legs including `BIL` (first purchase pays on 100%).
- **Stress:** **25 bps** per unit traded + **1 extra NYSE session of
  delay** (trade 2 sessions after month-end Close).

**Step 0 — Data gate D1 (checked before any strategy run):**
- Download `QQQ`, `TLT`, `GLD`, `DBC`, `UUP`, `BIL` from `yfinance`
  (`start="2006-01-01"`, `auto_adjust=True`) into
  `research_evidence/macro_trend_20261226/data/`. Never write to `data/`.
- Cross-check `QQQ`, `TLT`, `GLD`, `BIL` against local `data/*.parquet`
  over their overlap: daily return correlation **≥ 0.999** and cumulative
  growth gap **≤ ±1%**.
- Verify `UUP` (and every other risky ETF) has **≥ 200 NYSE sessions on
  or before `2007-12-31`** (`BIL` starts `2007-05-30` and needs no
  200-session SMA).
- Missing sessions relative to `QQQ` inside `2008-01-02..2022-12-30` and
  `2023-01-03..latest` must be **< 1%** for every asset, with zero NaNs
  or non-positive prices.
- If D1 fails, stop ("not testable with this source") and do not run the
  engine.

**Windows:**
- **Decision window:** `2008-01-02` to `2022-12-30` (15 full years; all 5
  macro assets have ≥ 200 sessions on `2007-12-31`).
- **Sub-periods (for G3):** `2008-01-02..2012-12-31`,
  `2013-01-01..2017-12-31`, `2018-01-01..2022-12-30`.
- **Exam window (used ONCE, only for rules passing G1–G4):** `2023-01-03`
  to the latest common date (`2026-12-24`).

**Decision gates (`2008-01-02` to `2022-12-30`):**
- **G1 (Beats V clearly and at least matches M on Sharpe):** Sharpe ≥
  `V Sharpe + 0.25` **AND** Sharpe ≥ `M Sharpe`.
- **G2 (Clearly shallower drawdown than V, no worse than M):** max
  drawdown ≥ `V max drawdown + 15.0` pts **AND** max drawdown ≥
  `M max drawdown`.
- **G3 (Consistent across cycles):** Beats `V` on Sharpe in **at least 2
  of 3** sub-periods (`2008–2012`, `2013–2017`, `2018–2022`) **AND**
  total return > 0% in all 3 sub-periods.
- **G4 (Survives stress):** G1 and G2 still hold under **stress**
  (`25 bps` + 1 extra NYSE session delay, vs stressed V and M).

**Final exam gates (`2023-01-03` to `2026-12-24`, used ONCE, ONLY for rules passing G1–G4):**
- **E1 (Drawdown):** max drawdown ≥ `V exam max drawdown` **AND** ≥
  `M exam max drawdown - 5.0` pts.
- **E2 (Sharpe):** exam Sharpe ≥ `V exam Sharpe - 0.20` **AND** ≥
  `M exam Sharpe - 0.15`.
- **E3 (Beats T-bills):** exam CAGR ≥ `BIL exam CAGR + 3.0` pts/yr.

**What pass/fail means:**
- Evidence only. No locked files, live config, or Rule V settings change.
- Failed ideas are **not** re-tested with other ETF lists, lookbacks, or
  targets.
- Passing ideas would still need owner approval and a pre-registered
  forward test before any paper or live trading.

### Implementation notes for H-macro-trend (2026-12-26, after D1, before any engine run)

**D1 result: PASS.** Output:
`research_evidence/macro_trend_20261226/macro_trend_d1.json`. All 6 ETFs
downloaded from `yfinance` (`auto_adjust=True`, `start="2006-01-01"`) into
`research_evidence/macro_trend_20261226/data/` (main `data/` untouched).

| ETF | Sessions ≤ `2007-12-31` | Local overlap | Daily corr | Growth gap | Missing / bad | Pass? |
|---|---|---|---|---|---|---|
| `QQQ` | 502 | 5,232 days | `1.0` | `−0.183%` | `0%` / `0` | yes |
| `TLT` | 502 | 5,219 days | `0.99998` | `+0.403%` | `0%` / `0` | yes |
| `GLD` | 502 | 5,232 days | `0.99999` | `−0.309%` | `0%` / `0` | yes |
| `DBC` | 479 | — | — | — | `0%` / `0` | yes |
| `UUP` | 212 | — | — | — | `0%` / `0` | yes |
| `BIL` | 150 | 4,880 days | `1.0` | `−0.002%` | `0%` / `0` | yes |

- Latest common date across all 6 ETFs: `2026-12-24`.

### Result: H-macro-trend (2026-12-26) — BOTH RULES FAIL DECISION GATES (2023–2026 exam unused)

- **Raw output:** `research_evidence/macro_trend_20261226/macro_trend_check.json`.
- **Data:** `yfinance` auto-adjusted ETFs (D1 passed); latest common date
  `2026-12-24`.

**Decision window, `2008-01-02` to `2022-12-30` (base: 5 bps across all 6 legs):**

| Rule | CAGR | Sharpe (vs BIL) | Max DD | Turnover/yr | Avg weights `QQQ / TLT / GLD / DBC / UUP / BIL` |
|---|---|---|---|---|---|
| **V** (Rule V: QQQ/BIL) | 11.4% | 0.648 | −32.9% | 1.13 | `0.89 / — / — / — / — / 0.11` |
| **M** (QQQ/TLT/GLD) | 8.2% | **0.809** | −25.1% | 0.99 | `0.29 / 0.38 / 0.34 / — / — / 0.00` |
| **B_QQQ** (hold QQQ) | 12.6% | 0.614 | −49.4% | 0.07 | `1.00 / — / — / — / — / 0.00` |
| **MT** (5-ETF trend slots) | 4.4% | 0.751 | **−11.0%** | 3.53 | `0.12 / 0.11 / 0.10 / 0.08 / 0.20 / 0.39` |
| **MTV** (5-ETF trend, 20% vol) | 7.3% | 0.747 | −19.8% | 4.76 | `0.22 / 0.17 / 0.16 / 0.13 / 0.30 / 0.01` |

**Stress version (25 bps + 1 extra NYSE session delay):**

| Rule | CAGR | Sharpe | Max DD |
|---|---|---|---|
| **V** | 10.8% | 0.621 | −33.2% |
| **M** | 8.0% | 0.791 | −25.2% |
| **MT** | 3.8% | 0.632 | −13.2% |
| **MTV** | 6.5% | 0.657 | −22.1% |

**Decision gates (`2008–2022`):**

| Rule | G1 (Sharpe ≥ V+0.25 & ≥ M) | G2 (DD ≥ V+15 & ≥ M) | G3 (beats V 2/3 & all +) | G4 (stress) | Passes decision? |
|---|---|---|---|---|---|
| **MT** | **no** (`0.751` vs `0.898` / `0.809`) | yes | yes (2/3, all +) | **no** (G1 fails) | **no** |
| **MTV** | **no** (`0.747` vs `0.898` / `0.809`) | **no** (`−19.8%` vs `−17.9%` req.) | yes (2/3, all +) | **no** (G1, G2 fail) | **no** |

**Sub-periods (CAGR / Sharpe / Max DD):**
- `2008–2012`: V `6.9% / 0.438 / −32.9%`, M `12.9% / 1.207 / −13.1%`,
  MT `3.3% / 0.459 / −9.8%`, MTV `4.9% / 0.442 / −16.4%`.
- `2013–2017`: V `19.2% / 1.305 / −16.5%`, M `6.8% / 0.860 / −10.3%`,
  MT `3.7% / 0.942 / −5.3%`, MTV `7.4% / 0.957 / −9.2%`.
- `2018–2022`: V `7.9% / 0.396 / −28.6%`, M `5.0% / 0.396 / −25.1%`,
  MT `6.1% / 1.031 / −4.0%`, MTV `9.5% / 0.950 / −8.1%`.

**Crash years (`2008 / 2020 / 2022`):**
- **B_QQQ:** `−41.8% / +48.4% / −32.6%`
- **V:** `−29.7% / +15.4% / −23.5%`
- **M:** `+7.4% / +26.4% / −19.3%`
- **MT:** `+7.8% / +7.7% / +5.1%` (only 1 negative year in 15: `2012 −5.1%`)
- **MTV:** `+10.6% / +17.4% / +3.8%` (only 1 negative year in 15: `2012 −8.4%`)

**Verdicts (by the pre-registered rule):**
- **MT:** fails decision gates (G1, G4).
- **MTV:** fails decision gates (G1, G2, G4).
- **`2023–2026` exam:** **not used** (`exam_used: false`).

**What this means in plain words:**
- **The crash protection worked remarkably well:** `MT` and `MTV` made
  money in **both** `2008` (`+7.8%` / `+10.6%`) and `2022` (`+5.1%` /
  `+3.8%`), with `−11.0%` / `−19.8%` worst drawdowns over 15 years and
  only a single losing year (`2012`).
- **But they failed the Sharpe & return bar over the full 15 years:**
  low-volatility `UUP` (US dollar) soaked up 20–30% of the portfolio via
  inverse-vol weighting, `3.5–4.8×/yr` turnover ate into returns under
  the 25 bps stress test, and `M` (`QQQ`/`TLT`/`GLD` without trend or
  commodities/USD) still beat both on full-period Sharpe (`0.809` vs
  `0.751` / `0.747`) largely thanks to `2008–2012`'s bond+gold rally.
- By the pre-registered rule, **neither rule is re-tested** with other
  ETF lists, lookbacks, weighting schemes, or vol targets.
- Across all free-data, unlevered, Alpaca-compatible tests, **Rule V**
  (higher return) and **Rule M** (smoother ride) remain the only two
  rules that passed every pre-registered gate and holdout exam.

**What does not change:** Rule V, the live paper bot, every gate, and
every locked file remain untouched.
