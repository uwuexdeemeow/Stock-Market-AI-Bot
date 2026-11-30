# forward_test_monitor.py — monthly forward-test numbers

## What it does, in plain language

The paper strategy is judged only on how it does **from now on**, by
Forward Test Rule F1 (`Documentation/FORWARD_TEST_RULE.md`). The rule fixes
three measures in advance. This script computes them from the files the
daily paper run publishes (the `signals/latest` branch):

- **M1, return vs a fair yardstick:** the paper account's return minus
  what holding QQQ would have made, at the same invested share each day
  (the rest in BIL, a T-bill fund). Chained day by day and annualised. With
  fewer than 20 days it shows "n/a" plus the raw returns, because
  annualising a few days is meaningless.
- **M2, real trading cost:** for each fill since the epoch start, how far
  the fill price was from that day's Open, in basis points (1 bp = 0.01%).
  Sells are sign-flipped so positive always means "worse than the Open".
  Shows the mean and a 95% range.
- **M3, can it trade?:** how many scheduled rebalance dates were blocked
  by the safety gate. The first daily run on the trade day (the session
  after the signal day) decides. It also flags the **T-block** trigger (4 or
  more of any 6 scheduled dates in a row blocked).

It only reads data. It never trades and never changes a gate. It doesn't
judge anything either: the rule's checkpoints at 12 and 24 periods do.

## How to run

From the project root (needs git access to the repo and internet for
prices):

```bash
python forward_test_monitor.py                 # print the numbers and the log line
python forward_test_monitor.py --append-log    # also add the line to FORWARD_TEST_RULE.md
```

Options: `--as-of YYYY-MM-DD` (measure up to a date), `--signals-dir
<folder>` (read a local copy instead of the branch), `--note "..."` (text
for the log line's Note column).

- **Output:** prints a JSON summary and a ready-made log line, and saves
  `signals/forward_test_check.json` (not in Git).
- **When:** once a month, around the 3rd. Commit the updated
  `FORWARD_TEST_RULE.md` afterwards.

Tests: `python -m pytest tests/test_forward_test_monitor.py -q`.

## Data it reads

From `signals/latest`: `paper_validation_epoch.json` (epoch start),
`paper_rebalance_period.json` (the rebalance calendar),
`alpaca_paper_equity.csv` (daily equity and invested amount),
`alpaca_paper_log.csv` (fills) and `alpaca_submit_outcomes.csv` (each run's
status). Rule V also reads `alpaca_daily_status.json` (current holdings). Prices for QQQ, BIL and the traded stocks come from the project's
`data_provider.py`.

**Known limit:** the equity snapshots are taken during the 10:00 ET run,
while the yardstick uses daily closes. Over a year or two this timing noise
averages out, but single months can look better or worse than they were.

## Key terms

- **Forward test:** judging a strategy only on data that didn't exist when
  it was designed.
- **Epoch:** the stretch of paper trading with one frozen version of the
  strategy. Changing the trading logic starts a new epoch and restarts the
  clock.
- **Period:** one 20-trading-day stretch between scheduled rebalances.
- **Yardstick (benchmark):** what a simple alternative would have earned
  with the same amount of money invested.
- **Basis point (bp):** 0.01%. 20 bps = 0.20%.
- **Annualised:** turned into a "per year" rate so periods of different
  length can be compared.

## Rule V (Forward Test Rule FV)

`python forward_test_monitor.py --rule v [--append-log]` computes the
monthly numbers for `V_RULE_FORWARD_TEST.md`, starting from the first V
trade (the session after the 2026-10-30 signal):

- **V1 / V2:** max drawdown and Sharpe of the account vs buy-and-hold QQQ
  over the same days. Both use `metrics` from the tested H-index-risk script.
- **V3:** fill cost vs that day's Open, weighted by trade value. Only QQQ
  and BIL fills count (amendment A1, 2026-11-10). The figure with every fill
  is still shown as `all_fills_information_only`.
- **V4:** each completed month's account return minus the tested `simulate`
  of rule V over the same month. This is information only.

**How the account is valued (amendment A2, 2026-11-10):** the equity file is
written at 17:15 New York with after-hours prices, but the QQQ yardstick uses
the 16:00 close. So the monitor re-values each day as *cash + shares × that
day's official close*:
- Cash comes from `alpaca_paper_equity.csv`.
- Shares come from `alpaca_daily_status.json` (what the account holds now),
  walked back through the fill log (`positions_by_day`).
- Closes are raw prices, not dividend-adjusted (`close_marked_equity`).
- `equity_basis` in the output says which basis was used. `official_close`
  is normal. `snapshot_1715` means a price or the status file was missing, so
  the old 17:15 values were used; look at `reason`.
- Equity rows dated on days the stock market was closed (weekends,
  holidays such as Thanksgiving) are skipped: there is no official close
  that day.
- `gap_check: check` means the two valuations differed by more than 3% on
  some day. Nothing is blocked, but find out why.
- The old-basis numbers stay in `account_snapshot_1715_information_only`.

**Key term — mark (value) at the close:** pricing what you hold at the
official end-of-day price, so two things are compared at the same moment.

Output: `signals/forward_test_check_v.json`. `--append-log` adds a row under
"## Monthly log" in `V_RULE_FORWARD_TEST.md`. The checkpoint comes after 12
rebalances.

## Automatic monthly run (GitHub Actions)

`.github/workflows/forward_test_monitor.yml` runs
`forward_test_monitor.py --rule v --append-log` on GitHub, so you don't have
to run it by hand:
- It reads the account files from `signals/latest` and downloads QQQ/BIL
  prices.
- It commits the new row to `V_RULE_FORWARD_TEST.md` on main.
- It sends a Telegram summary, with a reminder once the 12-rebalance
  checkpoint arrives.

It has no broker keys and sends no orders. It starts only through
`workflow_dispatch`: cron-job.org calls it on the 3rd of each month at
18:00 New York time. For a check without a new row, run it from the Actions
tab with `append_log = false`.
