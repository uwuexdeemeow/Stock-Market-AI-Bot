# macro_trend_check.py — H-macro-trend, 5-ETF macro trend vs Rule V and Rule M

- **Script:** `research_evidence/macro_trend_20261226/macro_trend_check.py`
- **Rules:** "Hypothesis H-macro-trend" in
  `Documentation/DELAY_STRESS_PAPER_ADVISORY.md`, written before any data
  download or backtest run.

## What it does, in plain language

In `H-multi-asset`, mixing stocks (`QQQ`), long bonds (`TLT`), and gold
(`GLD`) with inverse-volatility weights (**Rule M**) gave a smoother ride
than **Rule V** (`QQQ`/`BIL`), but still lost `−19.3%` in `2022` when
stocks and bonds fell together.

This script adds a **200-session trend filter** and two inflation/crisis
assets — broad commodities (**`DBC`**) and the US Dollar (**`UUP`**) —
and parks any risk-off weight in **`BIL`** (short-term US T-bills, which
earn interest instead of sitting at `0%` cash). No borrowing is used:

- **MT (Macro Trend):** give each of the 5 ETFs (`QQQ`, `TLT`, `GLD`,
  `DBC`, `UUP`) a fixed slot proportional to `1 / volatility`. Hold a slot
  only if that ETF is above its 200-session average; otherwise park that
  slot in `BIL`.
- **MTV (Macro Trend + 20% Vol Target):** pick only the ETFs above their
  200-session average, split the portfolio across *those* trending ETFs by
  `1 / volatility`, scale the mix to a `20%` yearly swing (never above
  `100%`), and park any leftover weight in `BIL`.

Both are compared head-to-head against **Rule V**, **Rule M**, and
buy-and-hold `QQQ` on the exact same dates and cost model (`5 bps` base,
`25 bps` + 1 extra session delay stress).

## How to run

From the project root:

```bash
# Step 1: Download fresh ETF data into research_evidence/macro_trend_20261226/data/
# and verify Gate D1 (never touches your main data/ folder).
python research_evidence/macro_trend_20261226/macro_trend_check.py --step data

# Step 2: Run the pre-registered test (refuses to run unless D1 passed).
python research_evidence/macro_trend_20261226/macro_trend_check.py --step run
```

- **Inputs (downloaded by Step 1):** `QQQ`, `TLT`, `GLD`, `DBC`, `UUP`,
  and `BIL` (auto-adjusted daily prices from Yahoo Finance).
- **Outputs:**
  - `research_evidence/macro_trend_20261226/macro_trend_d1.json` — data
    agreement checks, missingness, and SHA-256 fingerprints.
  - `research_evidence/macro_trend_20261226/macro_trend_check.json` —
    decision window (`2008-01-02` to `2022-12-30`), stress test, 3
    sub-periods, gates `G1–G4`, and (only for passing rules) the one-time
    `2023-01-03` to `2026-12-24` exam.

Tests (fake prices only):

```bash
python -m pytest tests/test_macro_trend_check.py -q
```

## Key concepts explained simply

- **Macro diversification:** owning asset classes driven by different
  forces (growth stocks, government bonds, gold, commodities, US dollar)
  so a crash in one does not sink the whole account.
- **200-session trend filter:** compare an ETF's closing price to its
  average closing price over the last 200 market days (~10 months). Above
  it = stay invested; below it = move that slice to safe T-bills (`BIL`).
- **Inverse-volatility weighting:** calmer funds get bigger slices than
  jumpy funds so one volatile asset does not dominate the portfolio.
- **BIL (T-bills):** a short-term US government bill ETF used as "cash
  that earns interest."
- **Drawdown / Sharpe / pre-registration:** biggest fall from a peak;
  return above T-bills per unit of swing; writing rules down *before*
  running the backtest so we cannot cheat by picking lucky settings.

## Result (2026-12-26)

- **D1 data check:** **PASS** (all 6 ETFs have zero missing days/bad
  values; `UUP` has 212 sessions by `2007-12-31`; `QQQ`, `TLT`, `GLD`,
  and `BIL` match local `data/` with daily corr `≥ 0.99998`).
- **Decision window (`2008-01-02` to `2022-12-30`):**
  - **MT:** `4.4%` CAGR, `0.751` Sharpe, **`−11.0%` max DD** (`+7.8%` in
    `2008`, `+5.1%` in `2022`, only 1 losing year: `2012 −5.1%`).
    **FAIL** (`G1`, `G4` — Sharpe didn't beat `V + 0.25` or `M`).
  - **MTV:** `7.3%` CAGR, `0.747` Sharpe, **`−19.8%` max DD** (`+10.6%`
    in `2008`, `+3.8%` in `2022`, only 1 losing year: `2012 −8.4%`).
    **FAIL** (`G1`, `G2`, `G4` — missed Sharpe bar and missed `15 pts`
    shallower DD vs `V` at `−32.9%`).
  - For comparison: **V** `11.4% / 0.648 / −32.9%`, **M**
    `8.2% / 0.809 / −25.1%`, **B_QQQ** `12.6% / 0.614 / −49.4%`.
- **One-time `2023–2026` exam:** **not used** (`exam_used: false`).
- **Bottom line:** macro trend gave terrific crisis protection (even in
  `2022`), but inverse-vol weighting parked 20–30% in low-volatility
  `UUP` and turned over `3.5–4.8×/yr`, so neither beat Rule **M**'s
  full-period Sharpe (`0.809`) or Rule **V**'s return. Rule **V** and
  Rule **M** remain the only passing free-data strategies. See
  `Documentation/DELAY_STRESS_PAPER_ADVISORY.md` for full numbers.
