# crypto_trend_check.py — H-crypto-trend, BTC/ETH trend + vol target vs Rule V

- **Script:** `research_evidence/crypto_trend_20261226/crypto_trend_check.py`
- **Rules:** "Hypothesis H-crypto-trend" in
  `Documentation/DELAY_STRESS_PAPER_ADVISORY.md`, written before any data
  download or backtest run.

## What it does, in plain language

Your live paper account runs **Rule V** on `QQQ` and `BIL` (T-bills). Every
US stock-picking idea tested on a fair stock list failed to beat `QQQ`. This
script tests a completely different, previously untested market: **spot
Bitcoin (`BTC-USD`) and Ethereum (`ETH-USD`)**, using no borrowing and no
short selling (so it can run on Alpaca Crypto).

It compares three simple, fixed rules against buy-and-hold Bitcoin (**BH**)
and Rule V (**V**):

- **CT (Crypto Trend):** at the end of each month, split your account
  equally across eligible coins (`100%` BTC before ETH has 200 days of
  history; `50%` BTC / `50%` ETH after). Hold a coin's slot only if its
  price is above its 200-day average; otherwise park that slot in USD cash
  (`0%` return).
- **CV (Crypto Trend + 40% Vol Target):** same 200-day trend rule, plus
  shrink a coin's slice when it has been swinging wildly (target `40%`
  yearly swing based on its last 60 days). Leftover cash stays in `0%` USD.
- **CV20 (Crypto Trend + 20% Vol Target):** same as `CV`, targeting a `20%`
  yearly swing to match Rule V's risk budget.

Trading costs match Alpaca Crypto's Tier-1 fees (`15 bps` maker / `25 bps`
taker): **30 bps** per unit of crypto traded in the base test, and **60 bps
plus 1 extra day of delay** in the stress test.

## How to run

From the project root:

```bash
# Step 1: Download fresh data into research_evidence/crypto_trend_20261226/data/
# and verify Gate D1 (never touches your main data/ folder).
python research_evidence/crypto_trend_20261226/crypto_trend_check.py --step data

# Step 2: Run the pre-registered test (refuses to run unless D1 passed).
python research_evidence/crypto_trend_20261226/crypto_trend_check.py --step run
```

- **Inputs (downloaded by Step 1):** `BTC-USD`, `ETH-USD`, `QQQ`, and `BIL`
  from Yahoo Finance (`yfinance`), cross-checked against Alpaca's free public
  crypto bars API (`BTC/USD`, `ETH/USD`) and your local `data/` ETF files.
- **Outputs:**
  - `research_evidence/crypto_trend_20261226/crypto_trend_d1.json` — data
    coverage, SHA-256 fingerprints, and D1 cross-check results.
  - `research_evidence/crypto_trend_20261226/crypto_trend_check.json` —
    decision window (`2015-05-01` to `2022-12-31`), stress test, two
    sub-periods, gates `G1–G4`, and (only for passing rules) the one-time
    `2023–latest` exam.

Tests (fake prices only):

```bash
python -m pytest tests/test_crypto_trend_check.py -q
```

## Key concepts explained simply

- **200-day moving average (trend filter):** the average closing price over
  the last 200 calendar days. Being above it roughly means the coin is in
  an uptrend; being below it means stay in cash to avoid long bear markets.
- **Volatility targeting:** lowering your position size when prices swing
  wildly and raising it (up to your slot limit, never borrowing) when prices
  are calmer, so the portfolio takes steadier risk.
- **Basis points (bps):** one hundredth of one percent (`1 bp = 0.01%`).
  `30 bps` means paying `$0.30` in fees/slippage per `$100` of crypto traded.
- **Drawdown:** the biggest percentage drop from a previous peak to a
  later trough. A `-80%` drawdown means losing 80% from the high point.
- **Sharpe ratio:** return earned above risk-free T-bills (`BIL`) divided by
  how wildly returns bounce around. Higher means more reward per unit of
  stress.
- **Pre-registration & one-time exam:** writing down the rules and
  pass/fail gates *before* running the test, and keeping `2023–latest` locked
  away as a final exam used only once so we don't fool ourselves with luck.

## Result (2026-12-26)

- **D1 data check:** **PASS** (`BTC-USD` vs Alpaca `BTC/USD` weekly corr
  `0.9996`, growth gap `+0.141%`; `ETH-USD` vs Alpaca `ETH/USD` weekly
  corr `0.99976`, growth gap `+0.049%`; `QQQ` and `BIL` match local `data/`
  with daily corr `1.0`).
- **Decision window (`2015-05-01` to `2022-12-31`):**
  - **CT** failed G1/G4 (max drawdown `−66.2%` vs `−83.4%` for BTC, missing
    the 20-pt improvement target).
  - **CV** (`57.9%` CAGR, `1.403` Sharpe, `−33.3%` DD) and **CV20**
    (`30.6%` CAGR, `1.380` Sharpe, `−19.0%` DD) passed all four decision
    gates (`G1–G4`), including the 60 bps + 1-day stress test.
- **One-time exam (`2023-01-01` to `2026-12-24`):**
  - **CV** **FAILED** (`−1.4%` CAGR, `−0.031` Sharpe, `−52.8%` DD).
  - **CV20** **FAILED** (`+0.4%` CAGR, `−0.169` Sharpe, `−30.3%` DD).
  - For comparison, Rule **V** returned `22.9%` CAGR (`0.933` Sharpe,
    `−21.8%` DD), hold **BTC** returned `31.4%` CAGR (`0.717` Sharpe,
    `−65.5%` DD), and **BIL** returned `4.5%` CAGR.
- **Bottom line:** monthly 200-day trend + vol targeting on BTC/ETH looked
  great in `2015–2022` but got whipsawed in `2023–2026` (missing much of
  2023–2024's rally, losing `−23.8%` in 2025 when BTC only dipped `−6.3%`,
  and falling `−27.3%` in 2026 while idle USD earned `0%`). Nothing in the
  live Rule V paper bot changes. See
  `Documentation/DELAY_STRESS_PAPER_ADVISORY.md` for the full breakdown.
