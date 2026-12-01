# alpaca_paper_trading.py — Alpaca Paper Broker

Every submission inherits the daily run ID and updates
`signals/rebalance_state.json`. A connection is accepted only when the URL is
Alpaca's paper endpoint and the returned account is active and unblocked. These
checks never grant real-capital permission.

## What it does (plain English)

This script is the bridge between the strategy's daily signal and the
Alpaca paper-trading account.  Every day it:

1. Reads the latest signal (`core_satellite_alpha_signal.csv`) — which
   tickers to hold, at what weights.
2. Reads current Alpaca positions and equity.
3. Computes the *delta* — what needs to be bought or sold to match
   target weights.
4. Submits those orders to Alpaca (paper mode = no real money).
5. Writes back fresh state files so tomorrow's signal sees the truth:
   - `alpaca_paper_log.csv` — append-only order log with fill status
   - `alpaca_paper_equity.csv` — daily equity snapshots
   - `alpaca_daily_status.json` — current positions + equity (used by
     the signal generator for "sticky" overlay carry-forward)
   - `alpaca_slippage_reversal_report.json` — recent fill slippage and
     post-fill reversal stats for the dashboard

It also wires in safety nets — a portfolio drawdown halt, spread guards
(refuse to trade when bid-ask is too wide), per-ticker fail tracking,
protective day limit orders, market-closed queue blocking, and
broker-side trailing stops on core ETFs and overlay stocks.
Before sending sell orders, it also checks Alpaca's broker-reported
sellable share count so the plan does not ask to sell shares that are
reserved by another open order or stop.

Paper submission also requires the reviewed `paper_version_lock.json` to match
the current trading files. The script refuses a non-paper Alpaca API endpoint,
skips all buys when account cash cannot be verified, and immediately attempts
to restore protective stops if a pre-submit cancellation sequence aborts.

The execution scorecard can reduce future BUY sizes only when its evidence is
complete, fresh, and `decision_eligible=true`. Missing, unreadable, stale, or
still-collecting scorecards leave size unchanged. Every planned-order row keeps
an explicit `execution_scorecard_reason` so the dashboard and audit log show
why no throttle was applied.

## Why it exists

Without this script the strategy's signals would just sit in a CSV.
This is the piece that *acts* on them.

## How to run

```bash
# Submit today's orders (the normal mode, runs after signal generation)
python3 alpaca_paper_trading.py --submit

# Reconcile yesterday's pending orders (check what filled vs cancelled)
python3 alpaca_paper_trading.py --reconcile

# Just show current account state, and refresh dashboard snapshot files
python3 alpaca_paper_trading.py --status

# Explicitly allow queueing when market is closed (not for routine runs)
python3 alpaca_paper_trading.py --submit --allow-closed-market-queue

# Dry-run — show planned orders without sending to Alpaca
python3 alpaca_paper_trading.py

# Refresh recent fill slippage/reversal stats for the Performance dashboard
python3 alpaca_paper_trading.py --slippage-report

# Emergency/manual run outside the normal morning window (still capped limits)
python3 alpaca_paper_trading.py --submit --allow-outside-execution-window

# Manual rollback: anchor limit prices to last trade instead of live bid/ask
python3 alpaca_paper_trading.py --submit --last-trade-limit
```

Reconcile checks broker-active statuses such as `pending`, `new`, `open`,
`partially_filled`, and prior `query_failed` rows. This means a partial fill
can later be corrected to `filled` once Alpaca reports the final state.

## Inputs

| File | Source | Purpose |
|------|--------|---------|
| `signals/core_satellite_alpha_signal.csv` | `core_satellite_alpha.py` | Target weights for today |
| `signals/core_satellite_live_configs.json` | nested walkforward / publisher | Approved config ID that the signal must match |
| `.env` | local | `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` |

## Outputs

| File | What's in it |
|------|--------------|
| `signals/alpaca_paper_log.csv` | Every order submitted, with fill status |
| `signals/alpaca_paper_equity.csv` | Daily equity snapshots |
| `signals/alpaca_daily_status.json` | Current positions, cash, equity |
| `signals/alpaca_slippage_reversal_report.json` | Recent fills, slippage vs fill-minute VWAP, 5/15/30/60 minute reversals, and all/limit/market segment summaries |
| `signals/alpaca_halt_active.txt` | Created when drawdown halt fires |

The paper log also records both execution attempts: parent and child IDs,
quote time, bid/ask/midpoint, spread, limits, wait duration, cancel result,
remaining quantity, fill latency, and realized slippage. It also records
execution-planning diagnostics such as the
original requested quantity, Alpaca sellable quantity, and whether a sell
order was clamped to broker-available shares. When a bot-managed trailing stop
reserves shares, planning records `broker_reserved_stop_qty` and counts those
shares because that stop is cancelled immediately before the rebalance sell.
Normal open sell orders remain reserved and are never added back. For buys, it now also records
whether the share quantity was reduced to fit available cash, the original
quantity before that clamp, the reserved cash buffer, broker buying power used
for the cash check, and the cash-clamp reason.

`--status` is read-only for trading, but it still rewrites
`alpaca_paper_equity.csv` and `alpaca_daily_status.json` so the Streamlit
dashboard can show current Alpaca equity without waiting for reconcile.
It also refreshes the execution-quality report.

## Key concepts

- **Paper trading** — fake money but real prices and real fills.  Lets
  you test a strategy with real-time market behavior, no risk.
- **Spread guard** — refuses routine execution above 0.10% for ETFs or
  0.50% for overlay stocks. Wide spreads mean poor or unreliable prices.
- **IEX last-trade band** — the free `iex` data feed only shows the buyers
  and sellers on one small exchange, so its bid/ask gap is often several
  percent wide even for a big liquid stock whose real gap is a few cents.
  When an `iex` quote fails the spread guard, the bot looks at the most
  recent real trade. If that trade is recent (5 minutes by default) and its
  price sits between the IEX bid and ask, the order is priced inside a narrow
  band around the trade: the trade price plus or minus half the normal spread
  limit, never outside the real IEX bid/ask. The most the bot can pay is
  therefore the same as on an ordinary quote that just passes the guard. If
  any of those checks fail, or the feed is `sip` (full market, where a wide
  gap is real), the order is still skipped. Rows priced this way show
  `quote_reference=iex_last_trade_band` in `alpaca_paper_log.csv`, with the
  untouched IEX numbers kept in `raw_bid_price`, `raw_ask_price` and
  `raw_spread_pct`.
- **Two-stage limit** — Stage 1 rests at the bid/ask midpoint for 15 seconds.
  If needed, the bot confirms cancellation and sends only the unfilled shares
  as Stage 2 at the current quote with a 1 bps ETF or 3 bps stock cap. A price-
  quality failure makes Stage 1 more patient and tightens the second cap; a
  fill-rate failure reprices sooner. Timestamped quotes older than five seconds
  are rejected. Neither case changes target quantity.
- **Bid/ask quote** — the best current buyer price (bid) and seller price
  (ask).  The script logs these into `alpaca_paper_log.csv` at submission
  time for audit.  Quote-based limit anchoring is now the default because the
  latest bid/ask is usually fresher than the last trade print.  Use
  `--last-trade-limit` or `ALPACA_LIMIT_REFERENCE=last` only when you need to
  roll back to older behavior.
- **Slippage** — the difference between the fill price and a fair reference
  price, here the fill-minute VWAP.  Positive slippage means the fill was
  worse than the reference.
- **Post-fill reversal** — price moving against the trade after the fill.
  For a buy, price dropping after the fill is adverse.  For a sell, price
  rising after the fill is adverse.
- **Execution segment** — a dashboard-only slice of the same fill report.
  It separates all orders, limit orders, market orders, and trailing stops so
  old market-order behavior does not hide newer limit-order behavior.
- **Eligible versus measured order** — an eligible order is old enough for a
  requested horizon; a measured order also has the required market bar. Each
  horizon reports its own coverage so missing or immature fills cannot dilute
  a bad-result rate.
- **Drawdown halt** — when account drops 12% from peak, stop submitting
  new buys (sells/stops still allowed).  Auto-clears when account
  recovers past 50% of halt threshold, or when the market is risk-on
  again after a minimum wait of 5 trading sessions (see the September
  2026 sections below).
- **Sticky holdings** — the strategy carries forward yesterday's picks
  when they still rank well, to reduce churn.  The script reads
  `alpaca_daily_status.json` so it knows what was held.
- **Trailing stop** — broker-side sell order that follows the price up.
  If QQQ goes from $400 to $500, a 5% trailing stop sits at $475.  If
  $500 then drops to $475, it fires.

## Safety rules

The script has multiple layers of protection:

1. **Duplicate submission check** — refuses to run `--submit` twice in
   one day unless `--force` is passed.  It checks Alpaca's live order
   history first, then falls back to the local CSV log.
2. **Live-config match check** — refuses to trade a signal if it was made
   from an older approved config than the one currently published.  This is
   not bypassed by `--allow-stale-signal`.
3. **Signal sanity check** — parses core ETF columns plus overlay JSON and
   blocks impossible gross exposure, missing weights, shorts, or over-sized
   overlay stock weights.
4. **Numeric order-planning guard** - refuses invalid/non-finite broker
   equity, drops invalid signal weights during gross-exposure scaling, and
   skips tickers with invalid/non-finite prices before converting weights
   into share orders.
5. **Account drawdown halt** — auto-liquidates if portfolio falls 12%
   from peak (configurable via `PORTFOLIO_DRAWDOWN_HALT_PCT`).
   The halt sentinel is written atomically, so a crash cannot leave a partial
   marker that confuses the next run.
6. **Two-stage capped limits** — normal rebalances never become market orders.
   Stage 1 seeks midpoint price improvement. Stage 2 crosses once with a small
   cap after cancellation is confirmed. Partial fills reprice only the remainder.
7. **Quote audit trail** — every submitted order records current bid, ask,
   midpoint, spread, stage, cancellation result, and which limit was used.
8. **Execution risk scoring** — the slippage report ranks tickers after at
   least five measured rebalance fills. The score changes execution reporting
   and price policy context, never the strategy-approved target quantity.
   The same report also includes all/limit/market summaries so you can compare
   execution quality before and after order-style changes. The portfolio-wide
   scorecard also separates protective-stop behavior from normal rebalances.
   It records whether evidence is `decision_eligible`, but poor execution now
   changes price-policy context rather than silently shrinking approved target
   quantities.
   A separate ATR/volatility sizing cap exists behind
   `ALPACA_LIVE_RISK_CAP_ENABLED=1`. It is paper-only, applies only to overlay
   stock buys, and can reduce but never increase the approved signal target.
   It stays explicitly off in the nightly workflow until its own out-of-sample
   and shadow-paper results prove an improvement. When testing it, configure
   `ALPACA_LIVE_RISK_PER_TRADE` (default 1%), `ALPACA_LIVE_RISK_ATR_MULT`
   (default 2), and `ALPACA_LIVE_RISK_VOL_TARGET` (default 8%). An enabled cap
   fails closed when its local OHLC history is missing or invalid.
   Experimental fixed ATR stops use a separate double gate:
   `ALPACA_OVERLAY_STOP_MODE=atr` and
   `ALPACA_ENABLE_EXPERIMENTAL_ATR_STOPS=1`. They calculate a fixed stop at
   entry minus `ALPACA_LIVE_RISK_ATR_MULT` times the latest 14-day ATR. They
   are refused outside Alpaca paper trading, and missing data fails closed.
   The nightly workflow pins the validated `trailing` mode and disables the
   ATR gate until out-of-sample and shadow-paper evidence justify a switch.
9. **Spread/quote guard** — skips and logs individual orders when spread is
   too wide or Alpaca cannot provide a quote (configurable via
   `MAX_SPREAD_PCT_*` and `ALPACA_REQUIRE_QUOTE_FOR_SUBMIT`).  Skipped rows
   stay in `alpaca_paper_log.csv`, but they do not count as submitted orders.
   Repeated identical spread-guard Telegram alerts are deduped for 20 hours by
   default (`SPREAD_GUARD_ALERT_TTL_HOURS`). On the `iex` feed a too-wide
   quote is re-checked against a fresh last trade before the order is skipped
   (`ALPACA_IEX_LAST_TRADE_GUARD`, `ALPACA_IEX_LAST_TRADE_MAX_AGE_SECONDS`);
   see "IEX last-trade band" under Key concepts.
10. **Market-closed fail-closed behavior** — when run non-interactively at
   market close, it aborts instead of queueing orders.  Use
   `--allow-closed-market-queue` or `ALPACA_ALLOW_CLOSED_MARKET_QUEUE=1`
   only when queueing is intentional.
11. **Morning execution window** — routine submissions run only from 09:35 to
   10:30 New York time. Dry runs work anytime. Emergency overrides require
   `--allow-outside-execution-window`.
12. **Core ETF trailing stops** — broker-side stops on SPY/QQQ/TQQQ that
   stay active even if the local machine is offline.
13. **Overlay stop cleanup before sells** — before selling an overlay
   stock, the script cancels that stock's old trailing stop so Alpaca does
   not reject the sell because shares are already reserved.  After the
   rebalance or reconcile step, it recreates a fresh trailing stop for any
   remaining shares unless another sell order is still open.
   Order planning counts shares reserved by these cancellable bot stops, so
   required sells remain in the plan and happen before replacement buys.
14. **Alpaca-authoritative overlay stop repair** — during submit/reconcile,
   the script reads current Alpaca positions and repairs trailing stops for
   every non-ETF holding.  This catches missing or partial stops even when
   the local order log is incomplete.
15. **Sells-before-buys submit guard** — rebalance sells are submitted first.
   Buys are skipped if a sell fails, if a sell does not fill quickly, or if
   cash is still below the no-margin threshold.  If a buy is only too large
   because available cash is tight, the script shrinks the share quantity down
   to what cash can cover after reserving a small cash buffer (default 0.5% of
   equity).  The cash check uses the smaller of raw cash and Alpaca buying
   power, so pending order reservations cannot be double-spent.  If even one
   share would be too small or too expensive, the buy is skipped and logged.
   This avoids accidentally adding leverage when the sell side did not free cash.
15. **Buy-fill wait before overlay stops** — after accepted overlay buys, the
   script waits briefly for fills before trying to attach trailing stops.  This
   avoids the Alpaca rejection where a stop is sent before the shares exist.
   If a buy is still open, the stop is deferred and reconcile/repair handles it
   after fill.
16. **TQQQ pre-trade fail-closed check** — TQQQ buys are blocked if the fast
   drawdown check says unsafe or cannot fetch enough data.  This can be
   loosened with `TQQQ_FAST_DD_FAIL_CLOSED=0`, but the default is safer.
17. **Margin exposure warning** — after submit/reconcile, the script warns if
   stock market value is materially above account equity.

## Telegram order counts

The workflow summary now separates planned trades from Alpaca outcomes:

- **Planned orders** — rows generated in `core_satellite_alpha_orders.csv`.
- **Alpaca accepted** — planned orders that Alpaca accepted for routing.
- **Skipped** — planned orders intentionally not sent, such as cash-limited
  buys that cannot afford one share or orders blocked by a safety guard.
- **Filled** — accepted orders that filled.
- **Failed** — orders rejected or never accepted, such as insufficient
  available quantity.

## When to run

Typically:
- Once per trading day, ~5 minutes after market open (so spreads are tight)
- Via `daily_run.py --alpaca` which orchestrates the full pipeline
- Or when cron-job.org dispatches the GitHub Actions workflow at 9:35 AM ET
  on weekdays. GitHub's built-in cron trigger is disabled.

You should not run it more than once a day — the duplicate-submission
guard catches that anyway, but it's wasted effort.

## Reliability Outcome

Every `--submit` run first writes a fail-closed
`signals/alpaca_submit_outcome.json`. The final status is `executed`,
`partial_execution`, `no_action`, `blocked`, or `failed`. `Executed` means all
planned orders filled; one fill can no longer hide skipped work. The report
includes a completion ratio, unresolved orders, quote feed, and whether one
bounded recovery is safe. A CSV journal keeps one row per run, and
deterministic Alpaca client order IDs stop a retry from creating a duplicate.

**Final fill wait (2026-12-02).** Before judging a run, the bot now waits up to
60 seconds (`ALPACA_SUBMIT_FINAL_WAIT_SECONDS`) for orders that are still open.
It stops waiting as soon as all of them are finished. It only reads order
status; it sends and changes no orders. It does not wait when the run already
has a skipped, failed or protection problem. Why: on 2026-12-01 the repriced
BIL buy filled seconds after the verdict, so a successful rebalance showed as a
red run (exit code 3). An order still open after the wait is still reported as
`partial_execution`. The same daily run's reconcile step then writes `filled`
into the trade log.

**Sending an order after a timeout (2026-10-25).** Every order now carries a
client order ID. Stops and guard exits used to have none; they now get a
random `auto_…` one. If sending an order fails with a temporary error (a
timeout, a server error, a rate limit), the bot first asks Alpaca for the
order with that ID:
- If it is there (same ticker, side and quantity, created in the last 15
  minutes), the first try arrived. Its ID is used, and nothing is sent
  again.
- If it is not there, the bot waits and sends it again with the **same**
  ID, so Alpaca itself refuses a second copy.
- If the very first try gets "client_order_id must be unique", that is an
  old ID collision. It is still logged as a failed submission, as before.

When Alpaca says how long to wait (`Retry-After` or `X-RateLimit-Reset`), the
bot waits at least that long, up to 60 seconds. The paper check now reads the
host name itself: only `https://paper-api.alpaca.markets` is accepted, so a
look-alike address can't receive the keys. An account status of `ACTIVE` or
`PAPER_ONLY` counts as active. See
`Documentation/ALPACA_PAPER_SAFETY_AUDIT_2026-10-25.md`.

- **Client order ID:** a name the bot gives an order, so it can find the
  order again and so Alpaca can refuse a duplicate.
- **Idempotent:** doing it twice has the same effect as doing it once.
# Paper-account identity

The status snapshot records a short one-way hash of the Alpaca paper account ID. This proves that validation evidence belongs to one consistent account without saving the private account ID itself.

## September 2026 submission and historical-data repair

Every rebalance submission now checks the exact bid and ask it will use, including the passive first stage, the replacement stage, and single-stage orders. Both prices must be finite and positive; the ask must not be below the bid. The broker timestamp must be present, no later than now, and within `EXECUTION_QUOTE_MAX_AGE_SECONDS`. Spread is calculated as `(ask - bid) / midpoint`, rather than trusted from a supplied field. Existing ETF and stock spread limits apply to buys and sells, including market-order overrides.

An unsafe pre-submit quote is retried a small, bounded number of times before the order is logged as skipped. `ALPACA_SPREAD_GUARD_QUOTE_RETRIES` controls the extra attempts (default 2), and `ALPACA_SPREAD_GUARD_RETRY_SECONDS` controls the pause (default 1 second). Every retry must pass the same freshness and spread limits; retries never weaken the safety gate. An unsafe replacement preserves the first order's fills and cancellation result, and records `stage2_block_reason`, the broker timestamp, and the rejected quote. `ALPACA_REQUIRE_QUOTE_FOR_SUBMIT=0` no longer bypasses quote validation. A spread is the gap between the buyer's bid and seller's ask; a midpoint is their average.

Risk-reducing sells use a longer final quote budget: twelve attempts fifteen
seconds apart by default. If a sell still cannot pass, buys are not cancelled
automatically. The bot refreshes cash and buying power, keeps the 0.5% buffer,
and proportionally reduces eligible buys to whole shares. It cannot spend sale
proceeds that the broker has not credited. `ALPACA_DATA_FEED` defaults to
`iex`; the feed and available exchange codes are recorded with the quote.

Verify offline with `python -m pytest tests/test_brokers.py tests/test_submission_history_guards.py -q`. These tests use fake brokers. Expected output is passing tests; no broker orders are sent.


## Remaining audit repair, September 2026

Submission evidence now preserves the original requested quantity before cash clamping, the decision-time midpoint/spread, timestamp and feed, and both child attempts. The exact submitted quote still passes the earlier finite/fresh/non-crossed spread guard. The read-only execution report pages through broker history, reports missing or stalled retrieval, measures every fill in its requested time interval, and separates parent totals, replacements, cancellations, protective stops and unfilled quantity. Arrival shortfall is separate from fill-minute VWAP slippage; missing historical arrivals and opportunity prices remain unavailable. The legacy lookback_orders argument no longer truncates measurements. Whole-share sizing and drift checks call shared paper_policy functions without changing approved values. Existing recent_fills is a legacy order-summary interface, not a fee-verified individual-fill accounting source. Use corrected_audit.py for cash reconciliation. Offline verification: python -m pytest tests/test_brokers.py tests/test_corrected_audit.py -q. No test broker orders are needed.

Historical results affected by these changes must be regenerated. Original audit evidence is preserved; no corrected historical claim is made when source checks are blocked.

## Evidence closure update

Read-only status preserves fractional quantities instead of truncating to whole shares. The execution report records complete stage-attempt counts including canceled zero-fill attempts, with submission-time population bounds. Quote age and fill latency use recorded timestamps; missing timestamps remain unavailable. These reporting changes do not submit orders or change trading thresholds. Use the existing --status or --slippage-report read-only modes.

## Recovery-halt and duplicate-order hardening

Emergency liquidation now reports whether every close order was accepted. A
rejected close remains eligible for retry on the next guard cycle; the recovery
lock never suppresses another close attempt. Long positions close with sells,
while an unexpected short position closes with a buy.

After a drawdown halt, `signals/alpaca_halt_active.txt` blocks new entries until
the configured recovery threshold is verified. The lock also stores structured
liquidation evidence. It clears only after Alpaca reports no remaining
positions, no open orders, successful cancellation of old orders, and no
liquidation errors. A price recovery by itself cannot unlock trading. A corrupt
or unreadable lock fails closed and must be repaired or reviewed manually.

Emergency close orders use deterministic client IDs, which lets Alpaca reject
an accidental duplicate dispatch. Failed order cancellation is recorded as an
incomplete liquidation and remains eligible for a later safety retry.

After ordinary orders, core and overlay protective-stop repair results are part
of the final submission outcome. A filled trade with missing required
protection is reported as partial or failed, never as a successful green run.

Before submitting a rebalance, Alpaca order history remains the primary
duplicate check. If that request fails and the local order journal is also
missing or unreadable, submission is blocked as uncertain instead of assuming
that no prior order exists.

## September 2026 fix: equity snapshot date uses New York time

`snapshot_equity` used the computer's clock to date each row of
`logs/alpaca_paper_equity.csv`. GitHub runners run on UTC, so a run after
8 PM New York time labelled today's equity as tomorrow's. The row date and
timestamp now use New York market time (`EXECUTION_TIMEZONE`).

Key term: **timezone**. The same moment has different clock times in
different places. 01:30 UTC on 26 September is 21:30 on 25 September in New
York, and the market day is the New York one.

Test: `python -m pytest tests/test_locked_audit_fixes.py -q`.

## September 2026 fix: emergency halt can restart

An emergency sell-off (account 12% below peak, or the guard's −8% day) sells
everything and writes `signals/alpaca_halt_active.txt`. Before this fix the
lock only cleared when the account was back within 6% of its old peak. An
all-cash account can never get there, so trading stayed blocked forever.

From the next day on, the lock now clears when the account is flat, no
orders are open, and **either** the drawdown recovered **or** today's fresh
signal says the market regime is `risk_on` again (the same rule the
research circuit breaker uses). When it clears, today's equity is saved in
`signals/alpaca_drawdown_peak_reset.json`, and drawdown is measured from that
restart point instead of the old all-time high. The daily workflow now keeps
both files between runs. Before this, the halt file was lost every day on a
fresh GitHub runner.

## September 2026 tightening: minimum wait before a market restart

The market regime signal is slow on purpose: it uses a 100-day average and
needs 3 days in a row to flip. So the day after a sudden crash it can still
say `risk_on`, and the rule above would restart trading after only one day.

- **New rule:** a `risk_on` reading clears the halt only after at least
  `HALT_MARKET_RESTART_MIN_SESSIONS = 5` NYSE trading sessions since the
  halt day. Weekends and exchange holidays don't count. It is a plain
  constant with no environment override, because it is a safety setting.
- **Unchanged:** the "account recovered past half the halt level" path still
  clears from the next day, with no extra wait.
- **Bug fixed along the way:** while halted, every daily run repeats the
  emergency sell-off. Each repeat used to re-write the halt file with a new
  time, so any "time since halt" clock restarted daily. Repeats now keep the
  original halt time (`_write_halt_sentinel(triggered_at=...)`).

Tests: `python -m pytest tests/test_halt_and_stop_cooldown.py -q`.

**Key term — trading session:** a day the stock exchange is open.

## September 2026 fix: recent stop-loss exits in the status file

`--status` (and every status snapshot) now adds
`recent_protective_exits`: stop-loss sells that filled in the last 45 days.
`core_satellite_alpha.py` uses it so a stock sold by its trailing stop is not
bought straight back the next morning (see that script's doc).

Tests: `python -m pytest tests/test_halt_and_stop_cooldown.py -q`.

**Key term — restart point:** the account value when trading resumed after a
halt. Drawdown is measured from here, not from an old peak.

## September 2026 fix H1: trade only on the tested 20-day calendar

**What changed:** the account now trades the strategy only once per 20-day
period, on the same calendar as the backtest.

- The signal publishes `last_scheduled_rebalance_date` (see
  `doc_core_satellite_alpha.md`).
- `signals/paper_rebalance_period.json` remembers which period has already
  been rebalanced. The daily workflow keeps it between runs.
- **Rebalance day:** the period in the file is older than the signal's
  period. Orders are made as before. When they are accepted (`executed` or
  `partial_execution`), or nothing needed trading, the period is recorded.
- **Catch-up:** if the scheduled day's run failed or a halt blocked it, the
  next run still sees an older period and rebalances once.
- **Hold day:** the period is already recorded. No strategy orders are made;
  the outcome reason is `holding_until_next_scheduled_rebalance`.
  `--force` still trades.
- A missing or damaged period file, or a signal without the calendar, means
  "rebalance". Trading once more is safer than never trading again.
- **Calendar dates are signal days, not trade days.** A date like
  `2026-10-14` means the picks use that day's closing prices. The orders
  go in on the next trading session's run (here 2026-10-15), the same as
  the backtest, which buys at the next day's Open. So the run on the
  calendar date itself still says HOLD. That is expected, not a late
  rebalance. The HOLD log line says "next rebalance signal day … (orders go
  in on the next trading session)".

**Safety that still runs every day:**

- The −12% drawdown halt used to be checked only when there were orders.
  `_no_order_day_drawdown_check` now also runs it on days without orders,
  otherwise it would be checked only every 20 days.
- The execution guard's −8% one-day halt and stale-sell handling are
  unchanged.

**Core ETF stops retired:** the pre-registered test H-edge-core-stop found
that the 5% SPY/QQQ trailing stops cut 2013–2022 alpha vs QQQ from +468 to
+198 points. They are now off (`GUARD_CORE_STOP=0`), and each `--submit`
run cancels any core ETF stop still open on the account, so an old stop can't
sell mid-period or block a rebalance sell.

**Stock trailing stops retired:** the pre-registered test H-edge found that
the 8% stock trailing stop fires on about half of all stock positions and cuts
2013–2022 alpha vs QQQ from +468 to +9 points. `TRAILING_STOP_ENABLED` now
defaults to off (`ALPACA_TRAILING_STOP=0` in the daily workflow too). Each
`--submit` run cancels any stock stop still open on the account
(`_cancel_retired_overlay_stops`). The stop-loss cooldown (H3) stays in the
code but has nothing to act on while stops are off.

**New evidence period (owner step after merging):** the trading rules
changed, so paper results from before and after must not be judged as one
experiment. On the project computer, after `git pull` and with a clean
working tree:

```bash
python paper_validation_epoch.py --invalidate-current --reason h1_tested_calendar_no_stops
python paper_validation_epoch.py --check-lock
```

Then commit and push what it changed. The first daily run afterwards has no
`paper_rebalance_period.json`, so it rebalances once onto the current
period's targets, then holds until the next scheduled date.

Tests: `python -m pytest tests/test_paper_rebalance_calendar.py -q`.

**Key term — hold day:** a day inside a 20-day period after the rebalance.
The account keeps what it bought, exactly like the backtest.

## October 2026: rule V signals

When `PAPER_MODE_STRATEGY=v_rule`, the signal file comes from
`v_rule_signal.py` (QQQ + BIL, month-end; see `V_RULE_FORWARD_TEST.md`). The
broker then works like this:

- It refuses any signal whose `paper_signal_type` doesn't match the mode.
  A leftover core-alpha signal is never traded in V mode, and a V signal is
  never traded in core-alpha mode.
- It skips the core-alpha live-config match. Rule V has no walk-forward
  config; it passed its own pre-registered test.
- Everything else is unchanged: the gate flags, freshness, the sanity check,
  the tested rebalance calendar (signal day → trade next session, hold
  otherwise, catch up after a failed run), the limit orders and the halts.

The V workflow sets the two sell-everything halts outside the tested range:
`ALPACA_DD_HALT_PCT=0.40` and `GUARD_PNL_HALT_PCT=-12`. If either fires, treat
it as an incident. After an emergency sale, the "market is risk-on again"
restart does not apply to V signals (their regime reads `v_rule`), so the
halt clears only on account recovery or by the owner's review.
