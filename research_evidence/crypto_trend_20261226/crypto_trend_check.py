"""
crypto_trend_check.py — pre-registered "H-crypto-trend" test.

PLAIN ENGLISH:
Rule V trades QQQ and T-bills (BIL) and keeps drawdowns smaller than buying
and holding QQQ.  So far, every US stock-picking idea tested on a fair stock
list failed to reliably beat QQQ.  This script tests a genuinely different,
untested market: **spot Bitcoin and Ethereum** (BTC-USD and ETH-USD), which
can be traded with no leverage and no shorting on Alpaca Crypto.

Three simple rules are tested with settings fixed BEFORE any data download:

  CT    Crypto Trend (on/off):
        At the last calendar day of each month, split the account into equal
        slots across every eligible coin (100% BTC before ETH has 200 days
        of history; 50% BTC / 50% ETH after).  If a coin's Close is above its
        200-day average, hold its slot; otherwise keep that slot in USD cash
        (0% return).

  CV    Crypto Trend + 40% Volatility Target:
        Same trend filter.  When a coin is above its 200-day average, scale
        its slot down when the coin has been swinging wildly:
            coin weight = slot * min(1.0, 40% / 60-day annualised volatility)
        Any leftover weight sits in USD cash (0% return).  No borrowing.

  CV20  Crypto Trend + 20% Volatility Target:
        Exact same rule as CV, but targeting 20% yearly swing (matching Rule
        V's 20% risk budget).

References recomputed on the exact same windows:
  BH    Buy-and-hold BTC-USD (bought once at the window start Open, 30 bps).
  V     Rule V (QQQ/BIL month-end 20% vol target, 5 bps base / 25 bps stress).
  B_QQQ Buy-and-hold QQQ (recorded for context only).

Costs match Alpaca Crypto's Tier-1 fee schedule (15 bps maker / 25 bps taker):
  - Base:   30 bps per unit of crypto weight changed (USD cash leg costs 0).
  - Stress: 60 bps per unit of crypto weight changed + 1 extra calendar day
            of delay before trading.

Two-step workflow (keeps data checks separate from strategy results):
  1. python research_evidence/crypto_trend_20261226/crypto_trend_check.py --step data
     Downloads fresh data into research_evidence/crypto_trend_20261226/data/
     (never touches data/), cross-checks crypto bars against Alpaca's free
     API and ETF bars against local data/, and writes crypto_trend_d1.json.

  2. python research_evidence/crypto_trend_20261226/crypto_trend_check.py --step run
     Refuses to start unless crypto_trend_d1.json says D1 passed.  Runs the
     decision window, sub-periods, stress test, gates, and (only for rules
     passing every decision gate) the one-time 2023-latest exam.  Writes
     crypto_trend_check.json.

Research only: nothing here touches data/, any locked file, or live paper
trading.  The full pre-registration lives in
Documentation/DELAY_STRESS_PAPER_ADVISORY.md ("Hypothesis H-crypto-trend").
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── Paths & constants (fixed in the pre-registration) ───────────────────────

OUT_DIR = Path(__file__).resolve().parent
DATA_SUBDIR = OUT_DIR / "data"
D1_JSON = OUT_DIR / "crypto_trend_d1.json"
RESULT_JSON = OUT_DIR / "crypto_trend_check.json"
HYPOTHESIS = "H-crypto-trend"

COINS = ("BTC-USD", "ETH-USD")
ETFS = ("QQQ", "BIL")
CASH = "CASH"
RULES = ("CT", "CV", "CV20")
ALPACA_CRYPTO_MAP = {"BTC-USD": "BTC/USD", "ETH-USD": "ETH/USD"}
ALPACA_CRYPTO_URL = "https://data.alpaca.markets/v1beta3/crypto/us/bars"

# Date windows (inclusive).
DECISION = ("2015-05-01", "2022-12-31")
SUBPERIODS = (
    ("2015-05-01", "2018-12-31"),
    ("2019-01-01", "2022-12-31"),
)
EXAM_START = "2023-01-01"
ALPACA_CHECK_START = "2021-01-01T00:00:00Z"

# Strategy parameters (fixed before any data download or run).
TREND_DAYS = 200          # calendar days for crypto moving-average filter
VOL_DAYS = 60             # calendar days for crypto volatility estimate
VOL_TARGETS = {"CV": 0.40, "CV20": 0.20}
CRYPTO_DAYS_PER_YEAR = 365
NYSE_DAYS_PER_YEAR = 252

# Rule V parameters (must match H-index-risk / V_RULE_FORWARD_TEST.md).
V_VOL_SESSIONS = 63
V_VOL_TARGET = 0.20

# Trading costs & delays (1 bp = 0.01%).
CRYPTO_COST_BPS = 30.0
CRYPTO_STRESS_COST_BPS = 60.0
ETF_COST_BPS = 5.0
ETF_STRESS_COST_BPS = 25.0
STRESS_EXTRA_DELAY = 1

# D1 data gate thresholds.
CRYPTO_MIN_WEEKLY_CORR = 0.98
CRYPTO_MAX_GROWTH_DIFF = 0.05       # ±5% cumulative growth gap vs Alpaca
ETF_MIN_DAILY_CORR = 0.999
ETF_MAX_GROWTH_DIFF = 0.01          # ±1% cumulative growth gap vs local data/
MAX_MISSING_SHARE = 0.01            # < 1% missing calendar days

# Decision gates (G1–G4) and exam gates (E1–E3).
G1_DRAWDOWN_IMPROVEMENT = 20.0      # percentage points shallower than BH
G2_CAGR_EDGE_CT_CV = 3.0            # pct pts/yr above V for CT and CV
G2_SHARPE_EDGE_CT_CV = 0.15         # Sharpe points above V for CT and CV
G2_SHARPE_EDGE_CV20 = 0.20          # Sharpe points above V for CV20
EXAM_SHARPE_SLACK = 0.20            # exam Sharpe may lag V by at most 0.20
EXAM_CV20_DD_SLACK = 5.0            # CV20 exam DD may be at most 5 pts worse than V
EXAM_CAGR_ABOVE_BIL = 5.0           # exam CAGR must beat BIL by >= 5 pts/yr


# ── Small helpers ───────────────────────────────────────────────────────────

def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Standardize a downloaded price table so dates are clean and sorted.

    What this does for beginners:
    Different data providers sometimes wrap column names in two levels
    (e.g. ('Close', 'BTC-USD')) or attach time zones to dates.  This helper
    flattens columns, strips time zones, sets each date to midnight, removes
    duplicate dates, and keeps only Open and Close as plain floats.
    """
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    idx = pd.DatetimeIndex(pd.to_datetime(out.index))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    keep = [c for c in ("Open", "Close") if c in out.columns]
    out = out[keep].astype(float)
    return out


def _sha256(path: Path) -> str:
    """Compute a file's SHA-256 fingerprint so results are reproducible."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def month_end_days(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the last date present in `index` for each calendar month.

    For crypto (trades 7 days a week), that is the last calendar day of each
    month.  For ETFs (stocks trade Mon-Fri excluding holidays), that is the
    last NYSE trading session of each month.
    """
    if len(index) == 0:
        return pd.DatetimeIndex([])
    series = index.to_series()
    return pd.DatetimeIndex(series.groupby([index.year, index.month]).max().to_numpy())


def annual_vol(returns: pd.Series | np.ndarray, periods_per_year: int) -> float:
    """Measure yearly price swing (volatility) from daily percentage moves.

    We take the sample standard deviation (ddof=1) of daily returns and
    multiply by sqrt(periods_per_year) — 365 for 24/7 crypto, 252 for stocks.
    """
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 0.0
    return float(np.std(arr, ddof=1) * np.sqrt(periods_per_year))


# ── Signal functions (pure, easy to unit-test) ─────────────────────────────

def crypto_target_weights(
    rule: str,
    closes: pd.DataFrame,
    day: pd.Timestamp,
    *,
    trend_days: int = TREND_DAYS,
    vol_days: int = VOL_DAYS,
) -> dict[str, float]:
    """Choose BTC, ETH, and USD cash target weights at one month-end Close.

    Plain-language step-by-step:
      - BH (buy-and-hold reference): 100% BTC, 0% ETH, 0% cash.
      - Eligible coins: any coin in `COINS` that already has at least
        `trend_days` (200) real prices on or before `day`.  So ETH stays out
        until it has 200 days of history; before then BTC gets a 100% slot,
        and after then BTC and ETH each get a 50% slot.
      - Trend filter: only hold a coin if today's Close is strictly above its
        average Close over the last `trend_days` days.  Otherwise put its slot
        into USD cash.
      - Volatility target (CV = 40%, CV20 = 20%): when a coin passes the trend
        filter, scale its slot down if its recent 60-day yearly volatility is
        higher than the target.  We never scale UP above its slot (no leverage).
    """
    day = pd.Timestamp(day)
    if rule == "BH":
        return {"BTC-USD": 1.0, "ETH-USD": 0.0, CASH: 0.0}

    # Pick only coins that have enough history up to and including `day`.
    eligible = [
        coin for coin in COINS
        if coin in closes.columns and int(closes[coin].loc[:day].dropna().shape[0]) >= trend_days
    ]
    weights = {coin: 0.0 for coin in COINS}
    if not eligible:
        weights[CASH] = 1.0
        return weights

    slot = 1.0 / len(eligible)
    for coin in eligible:
        hist = closes[coin].loc[:day].dropna()
        sma = float(hist.tail(trend_days).mean())
        last_close = float(hist.iloc[-1])
        # Binary trend gate: only invest when price is in an uptrend.
        if last_close <= sma:
            continue
        if rule == "CT":
            weights[coin] = slot
        elif rule in VOL_TARGETS:
            target_vol = VOL_TARGETS[rule]
            rets = hist.pct_change().dropna().tail(vol_days)
            if len(rets) < vol_days:
                weights[coin] = slot
            else:
                vol = annual_vol(rets, CRYPTO_DAYS_PER_YEAR)
                scale = float(min(1.0, target_vol / vol)) if vol > 0 else 1.0
                weights[coin] = slot * scale
        else:
            raise ValueError(f"Unknown crypto rule: {rule}")

    total_crypto = sum(weights[coin] for coin in COINS)
    weights[CASH] = max(0.0, 1.0 - total_crypto)
    return weights


def crypto_target_table(
    rule: str,
    closes: pd.DataFrame,
    signal_days: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build a table of target weights with one row per month-end signal day."""
    rows = [crypto_target_weights(rule, closes, day) for day in signal_days]
    return pd.DataFrame(rows, index=signal_days, columns=[*COINS, CASH])


def v_target_weight(
    qqq_close: pd.Series,
    day: pd.Timestamp,
    *,
    sessions: int = V_VOL_SESSIONS,
    target: float = V_VOL_TARGET,
) -> float:
    """Rule V QQQ weight: min(1.0, 20% / 63-session annualised QQQ volatility)."""
    rets = qqq_close.loc[:day].pct_change().dropna().tail(sessions)
    if len(rets) < sessions:
        return 1.0
    vol = annual_vol(rets, NYSE_DAYS_PER_YEAR)
    return float(min(1.0, target / vol)) if vol > 0 else 1.0


# ── Portfolio simulation engines (pure, easy to unit-test) ──────────────────

def simulate_crypto(
    trade: dict[str, pd.DataFrame],
    targets: pd.DataFrame,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    delay: int = 0,
    cost_bps: float = CRYPTO_COST_BPS,
    hold_only: bool = False,
) -> dict[str, Any]:
    """Simulate a spot crypto + 0% USD cash strategy from `start` to `end`.

    How each day works:
      1. Overnight move: every coin we actually own (value > 0) moves from
         yesterday's Close to today's Open.  We deliberately skip coins with
         $0 held so missing ETH prices before ETH launched never turn into NaN.
      2. Rebalance (only on scheduled trade days): each month-end signal is
         traded at the Open `1 + delay` calendar days later (1 = next day,
         2 = stress test).  We pay `cost_bps` only on the crypto weight we
         buy or sell (USD cash leg has no fee).
      3. Intraday move: every owned coin moves from today's Open to Close.
         Idle USD cash stays flat at 0% return.
    """
    # Use BTC's calendar as the master 24/7 daily schedule.
    cal = trade["BTC-USD"].index
    days = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    if len(days) == 0:
        raise ValueError(f"No crypto dates inside {start}..{end}")

    # Map each month-end signal to its actual execution day (`1 + delay` later).
    trade_on: dict[pd.Timestamp, pd.Series] = {}
    for signal_day, row in targets.iterrows():
        pos = int(cal.searchsorted(signal_day, side="right")) + delay
        if pos < len(cal):
            trade_on[cal[pos]] = row

    # Always enter at `days[0]` using the most recent signal decided before it.
    first = targets[targets.index < days[0]]
    if first.empty:
        raise ValueError(f"No crypto target decided before {days[0].date()}")
    trade_on[days[0]] = first.iloc[-1]

    cost = cost_bps / 1e4
    hold = {coin: 0.0 for coin in COINS}
    cash_val = 1.0
    value = 1.0
    prev_close: dict[str, float | None] = {coin: None for coin in COINS}

    equity: list[float] = []
    weight_rows: list[dict[str, float]] = []
    turnover = 0.0

    for i, day in enumerate(days):
        # Step 1: overnight price move for coins currently held.
        if i > 0:
            for coin in COINS:
                if hold[coin] > 0.0:
                    o = float(trade[coin].at[day, "Open"])
                    pc = prev_close[coin]
                    if pc is None or not np.isfinite(o) or not np.isfinite(pc) or pc <= 0:
                        raise ValueError(f"Missing price for held coin {coin} on {day.date()}")
                    hold[coin] *= o / pc
            value = sum(hold.values()) + cash_val

        # Step 2: execute trade at today's Open if scheduled.
        if day in trade_on and (i == 0 or not hold_only):
            target = trade_on[day]
            current_w = {
                coin: (hold[coin] / value if (i > 0 and value > 0) else 0.0)
                for coin in COINS
            }
            # Only crypto legs pay trading fees; USD cash has 0 bps fee.
            change = sum(abs(float(target[coin]) - current_w[coin]) for coin in COINS)
            value *= 1.0 - cost * change
            turnover += change
            for coin in COINS:
                hold[coin] = value * float(target[coin])
            cash_val = value * max(0.0, 1.0 - sum(float(target[coin]) for coin in COINS))

        # Step 3: intraday move from Open to Close for coins currently held.
        for coin in COINS:
            if hold[coin] > 0.0:
                o = float(trade[coin].at[day, "Open"])
                c = float(trade[coin].at[day, "Close"])
                if not np.isfinite(o) or not np.isfinite(c) or o <= 0:
                    raise ValueError(f"Missing intraday price for {coin} on {day.date()}")
                hold[coin] *= c / o

        value = sum(hold.values()) + cash_val
        equity.append(value)
        weight_rows.append(
            {
                **{coin: (hold[coin] / value if value > 0 else 0.0) for coin in COINS},
                CASH: (cash_val / value if value > 0 else 1.0),
            }
        )

        # Record today's Close for tomorrow's overnight move (if available).
        for coin in COINS:
            if day in trade[coin].index:
                c_val = float(trade[coin].at[day, "Close"])
                prev_close[coin] = c_val if np.isfinite(c_val) and c_val > 0 else None
            else:
                prev_close[coin] = None

    curve = pd.Series(equity, index=days)
    weights_df = pd.DataFrame(weight_rows, index=days, columns=[*COINS, CASH])
    return {"equity": curve, "weights": weights_df, "turnover": float(turnover)}


def simulate_etf_rule(
    qqq: pd.DataFrame,
    bil: pd.DataFrame,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    hold_only: bool = False,
    delay: int = 0,
    cost_bps: float = ETF_COST_BPS,
) -> dict[str, Any]:
    """Simulate Rule V (or buy-and-hold QQQ when `hold_only=True`) on NYSE days.

    Matches the tested H-index-risk engine: signal at month-end NYSE Close,
    traded at the Open `1 + delay` NYSE sessions later, paying `cost_bps` per
    unit of weight traded.
    """
    shared = qqq.index.intersection(bil.index)
    days = shared[(shared >= pd.Timestamp(start)) & (shared <= pd.Timestamp(end))]
    if len(days) == 0:
        raise ValueError(f"No ETF dates inside {start}..{end}")

    sig_days = month_end_days(shared)
    sig_days = sig_days[sig_days < shared[-1]]
    if hold_only:
        targets = pd.Series(1.0, index=sig_days)
    else:
        targets = pd.Series(
            [v_target_weight(qqq["Close"], d) for d in sig_days],
            index=sig_days,
        )

    trade_on: dict[pd.Timestamp, float] = {}
    for signal_day, weight in targets.items():
        pos = int(shared.searchsorted(signal_day, side="right")) + delay
        if pos < len(shared):
            trade_on[shared[pos]] = float(weight)

    first = targets[targets.index < days[0]]
    if first.empty:
        raise ValueError(f"No ETF target decided before {days[0].date()}")
    trade_on[days[0]] = float(first.iloc[-1])

    cost = cost_bps / 1e4
    q_val = b_val = 0.0
    value = 1.0
    prev_q_close = prev_b_close = None
    equity: list[float] = []
    weights: list[float] = []
    turnover = 0.0

    for i, day in enumerate(days):
        qo, qc = float(qqq.at[day, "Open"]), float(qqq.at[day, "Close"])
        bo, bc = float(bil.at[day, "Open"]), float(bil.at[day, "Close"])
        if i > 0:
            q_val *= qo / prev_q_close
            b_val *= bo / prev_b_close
            value = q_val + b_val
        if day in trade_on and (i == 0 or not hold_only):
            target = trade_on[day]
            # First purchase buys 100% (QQQ and/or BIL); later trades pay on change only.
            change = abs(target - q_val / value) if i > 0 else 1.0
            value *= 1.0 - cost * change
            turnover += change
            q_val, b_val = value * target, value * (1.0 - target)
        q_val *= qc / qo
        b_val *= bc / bo
        value = q_val + b_val
        equity.append(value)
        weights.append(q_val / value if value > 0 else 0.0)
        prev_q_close, prev_b_close = qc, bc

    return {
        "equity": pd.Series(equity, index=days),
        "weights": pd.Series(weights, index=days),
        "turnover": float(turnover),
    }


# ── Metrics & gates ─────────────────────────────────────────────────────────

def metrics(
    curve: pd.Series,
    bil_close: pd.Series,
    *,
    periods_per_year: int,
    avg_weights: dict[str, float] | None = None,
    turnover: float | None = None,
) -> dict[str, Any]:
    """Compute CAGR, excess Sharpe over BIL, max drawdown, and total return.

    Because crypto trades on weekends/holidays when BIL is closed, we carry
    forward BIL's last closing price (ffill) onto `curve.index` so closed days
    simply show a 0% T-bill return.
    """
    rets = curve.pct_change().dropna()
    bil_aligned = bil_close.reindex(curve.index, method="ffill").bfill()
    cash_rets = bil_aligned.pct_change().reindex(rets.index).fillna(0.0)
    excess = rets - cash_rets

    years = (curve.index[-1] - curve.index[0]).days / 365.25
    total = float(curve.iloc[-1])
    peak = curve.cummax()
    std = float(excess.std(ddof=1)) if len(excess) > 1 else 0.0
    sharpe = float(excess.mean() / std * np.sqrt(periods_per_year)) if std > 0 else None

    out: dict[str, Any] = {
        "cagr_pct": round(100.0 * (total ** (1.0 / years) - 1.0), 3) if years > 0 else None,
        "sharpe": round(sharpe, 3) if sharpe is not None else None,
        "max_drawdown_pct": round(100.0 * float((curve / peak - 1.0).min()), 2),
        "total_return_pct": round(100.0 * (total - 1.0), 2),
    }
    if turnover is not None and years > 0:
        out["turnover_per_year"] = round(float(turnover / years), 2)
    if avg_weights is not None:
        out["avg_weights"] = {k: round(float(v), 3) for k, v in avg_weights.items()}
    return out


# Small floating-point tolerance so rounded metrics at an exact boundary
# (e.g. 1.1 - 0.20 == 0.9000000000000001) don't fail on binary rounding noise.
_EPS = 1e-9


def _g1_g2(rule: str, m: dict[str, Any], bh: dict[str, Any], v: dict[str, Any]) -> dict[str, bool]:
    """Check G1 (vs BH) and G2 (vs Rule V) on one window (base or stress)."""
    g1 = (
        m["max_drawdown_pct"] + _EPS >= bh["max_drawdown_pct"] + G1_DRAWDOWN_IMPROVEMENT
        and m["sharpe"] + _EPS >= bh["sharpe"]
    )
    if rule in ("CT", "CV"):
        g2 = (
            m["cagr_pct"] + _EPS >= v["cagr_pct"] + G2_CAGR_EDGE_CT_CV
            and m["sharpe"] + _EPS >= v["sharpe"] + G2_SHARPE_EDGE_CT_CV
        )
    else:  # CV20
        g2 = (
            m["sharpe"] + _EPS >= v["sharpe"] + G2_SHARPE_EDGE_CV20
            and m["max_drawdown_pct"] + _EPS >= v["max_drawdown_pct"]
        )
    return {"G1_beats_bh_risk": bool(g1), "G2_beats_v": bool(g2)}


def judge_decision(
    decision: dict[str, dict[str, Any]],
    stress: dict[str, dict[str, Any]],
    subperiods: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Apply pre-registered decision gates G1–G4 to CT, CV, and CV20."""
    out: dict[str, dict[str, Any]] = {}
    for rule in RULES:
        base_checks = _g1_g2(rule, decision[rule], decision["BH"], decision["V"])
        stress_checks = _g1_g2(rule, stress[rule], stress["BH"], stress["V"])
        g3_detail = {}
        for label, sp in subperiods.items():
            g3_detail[label] = bool(
                sp[rule]["sharpe"] + _EPS >= sp["BH"]["sharpe"]
                and sp[rule]["total_return_pct"] > 0.0
            )
        g3 = all(g3_detail.values())
        g4 = bool(stress_checks["G1_beats_bh_risk"] and stress_checks["G2_beats_v"])
        passed = bool(
            base_checks["G1_beats_bh_risk"]
            and base_checks["G2_beats_v"]
            and g3
            and g4
        )
        out[rule] = {
            **base_checks,
            "G3_both_subperiods": g3,
            "G3_detail": g3_detail,
            "G4_survives_stress": g4,
            "G4_detail": stress_checks,
            "passes_decision": passed,
        }
    return out


def judge_exam(
    exam: dict[str, dict[str, Any]],
    bil_exam_cagr: float,
    rule: str,
) -> dict[str, Any]:
    """Apply one-time final exam gates E1–E3 (2023–latest) to one passing rule."""
    m = exam[rule]
    bh = exam["BH"]
    v = exam["V"]
    e1 = m["max_drawdown_pct"] + _EPS >= bh["max_drawdown_pct"]
    if rule == "CV20":
        e1 = e1 and (m["max_drawdown_pct"] + _EPS >= v["max_drawdown_pct"] - EXAM_CV20_DD_SLACK)
    e2 = m["sharpe"] + _EPS >= v["sharpe"] - EXAM_SHARPE_SLACK
    e3 = m["cagr_pct"] + _EPS >= bil_exam_cagr + EXAM_CAGR_ABOVE_BIL
    return {
        "E1_drawdown": bool(e1),
        "E2_sharpe_vs_v": bool(e2),
        "E3_cagr_vs_bil": bool(e3),
        "passes_exam": bool(e1 and e2 and e3),
    }


# ── Diagnostics (recorded, not judged) ──────────────────────────────────────

def yearly_returns(curve: pd.Series) -> dict[int, float]:
    """Calendar-year percentage returns for one equity curve."""
    year_end = curve.groupby(curve.index.year).last()
    start = pd.concat([pd.Series([1.0], index=[year_end.index[0] - 1]), year_end]).shift(1).dropna()
    return {int(y): round(100.0 * float(year_end[y] / start[y] - 1.0), 2) for y in year_end.index}


def switches_per_year(weights: pd.DataFrame | pd.Series, threshold: float = 0.01) -> float:
    """Average number of meaningful allocation changes per calendar year."""
    if isinstance(weights, pd.DataFrame):
        coin_cols = [c for c in COINS if c in weights.columns]
        diff = weights[coin_cols].diff().abs().sum(axis=1)
    else:
        diff = weights.diff().abs()
    changes = int((diff > threshold).sum())
    years = (weights.index[-1] - weights.index[0]).days / 365.25
    return round(float(changes / years), 2) if years > 0 else 0.0


# ── Step 1: download data & verify Gate D1 ──────────────────────────────────

def _fetch_alpaca_crypto_bars(symbol: str, start_iso: str = ALPACA_CHECK_START) -> pd.DataFrame:
    """Download free daily crypto bars from Alpaca's public market data API."""
    import requests

    rows: list[dict[str, Any]] = []
    page_token: str | None = None
    while True:
        params: dict[str, Any] = {
            "symbols": symbol,
            "timeframe": "1Day",
            "start": start_iso,
            "limit": 10000,
        }
        if page_token:
            params["page_token"] = page_token
        resp = requests.get(ALPACA_CRYPTO_URL, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        rows.extend(payload.get("bars", {}).get(symbol, []))
        page_token = payload.get("next_page_token")
        if not page_token:
            break

    if not rows:
        raise RuntimeError(f"Alpaca returned 0 crypto bars for {symbol}")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(None).dt.normalize()
    df = df.rename(columns={"o": "Open", "c": "Close"})
    df = df.set_index("date")[["Open", "Close"]].astype(float)
    return df[~df.index.duplicated(keep="last")].sort_index()


def _compare_series(
    primary: pd.Series,
    ref: pd.Series,
    *,
    resample_weekly: bool = False,
) -> dict[str, Any]:
    """Compare two Close series over their shared dates (correlation & growth)."""
    shared = primary.index.intersection(ref.index)
    if len(shared) < 30:
        return {"overlap_days": int(len(shared)), "corr": None, "growth_diff_pct": None}
    p = primary.reindex(shared).astype(float)
    r = ref.reindex(shared).astype(float)
    if resample_weekly:
        p_cmp = p.resample("W-SUN").last().dropna()
        r_cmp = r.resample("W-SUN").last().dropna()
    else:
        p_cmp, r_cmp = p, r
    p_ret = p_cmp.pct_change().dropna()
    r_ret = r_cmp.pct_change().dropna()
    corr = float(p_ret.corr(r_ret)) if len(p_ret) >= 5 else None
    p_growth = float(p.iloc[-1] / p.iloc[0])
    r_growth = float(r.iloc[-1] / r.iloc[0])
    growth_diff = (p_growth / r_growth) - 1.0
    return {
        "overlap_days": int(len(shared)),
        "overlap_start": str(shared[0].date()),
        "overlap_end": str(shared[-1].date()),
        "corr": round(corr, 5) if corr is not None else None,
        "primary_growth": round(p_growth, 4),
        "ref_growth": round(r_growth, 4),
        "growth_diff_pct": round(100.0 * growth_diff, 3),
    }


def _missing_calendar_share(index: pd.DatetimeIndex, start: str, end: str) -> float:
    """Share of expected calendar days missing from a 24/7 crypto series."""
    expected = pd.date_range(start, end, freq="D")
    return round(float(1.0 - expected.isin(index).mean()), 5)


def run_data_step() -> dict[str, Any]:
    """Download fresh yfinance data into research_evidence/.../data/ and check D1."""
    import yfinance as yf

    DATA_SUBDIR.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    date_ranges: dict[str, dict[str, Any]] = {}
    frames: dict[str, pd.DataFrame] = {}

    for symbol in (*COINS, *ETFS):
        auto_adj = symbol in ETFS
        raw = yf.download(symbol, start="2007-01-01", progress=False, auto_adjust=auto_adj)
        if raw is None or raw.empty:
            raise RuntimeError(f"yfinance returned no data for {symbol}")
        df = _normalize_frame(raw)
        path = DATA_SUBDIR / f"{symbol}.parquet"
        df.to_parquet(path)
        hashes[symbol] = _sha256(path)
        date_ranges[symbol] = {
            "rows": int(len(df)),
            "start": str(df.index[0].date()),
            "end": str(df.index[-1].date()),
        }
        frames[symbol] = df

    # Cross-check crypto against Alpaca's free public crypto bars API.
    crypto_checks: dict[str, Any] = {}
    crypto_ok = True
    for yf_sym, alp_sym in ALPACA_CRYPTO_MAP.items():
        alp_df = _fetch_alpaca_crypto_bars(alp_sym)
        cmp = _compare_series(frames[yf_sym]["Close"], alp_df["Close"], resample_weekly=True)
        miss_start = "2015-05-01" if yf_sym == "BTC-USD" else "2018-06-01"
        miss_share = _missing_calendar_share(frames[yf_sym].index, miss_start, DECISION[1])
        passed = (
            cmp["corr"] is not None
            and cmp["corr"] >= CRYPTO_MIN_WEEKLY_CORR
            and cmp["growth_diff_pct"] is not None
            and abs(cmp["growth_diff_pct"]) <= 100.0 * CRYPTO_MAX_GROWTH_DIFF
            and miss_share < MAX_MISSING_SHARE
        )
        crypto_checks[yf_sym] = {
            **cmp,
            "missing_share_decision": miss_share,
            "passes": bool(passed),
        }
        crypto_ok = crypto_ok and bool(passed)

    # Cross-check ETFs against local data/ (read-only).
    etf_checks: dict[str, Any] = {}
    etf_ok = True
    for sym in ETFS:
        local_path = Path("data") / f"{sym}.parquet"
        local_df = _normalize_frame(pd.read_parquet(local_path, columns=["Open", "Close"]))
        cmp = _compare_series(frames[sym]["Close"], local_df["Close"], resample_weekly=False)
        passed = (
            cmp["corr"] is not None
            and cmp["corr"] >= ETF_MIN_DAILY_CORR
            and cmp["growth_diff_pct"] is not None
            and abs(cmp["growth_diff_pct"]) <= 100.0 * ETF_MAX_GROWTH_DIFF
        )
        etf_checks[sym] = {**cmp, "passes": bool(passed)}
        etf_ok = etf_ok and bool(passed)

    d1_pass = bool(crypto_ok and etf_ok)
    report = {
        "hypothesis": HYPOTHESIS,
        "step": "D1",
        "d1_pass": d1_pass,
        "date_ranges": date_ranges,
        "sha256": hashes,
        "crypto_vs_alpaca": crypto_checks,
        "etf_vs_local": etf_checks,
        "thresholds": {
            "crypto_min_weekly_corr": CRYPTO_MIN_WEEKLY_CORR,
            "crypto_max_growth_diff_pct": 100.0 * CRYPTO_MAX_GROWTH_DIFF,
            "etf_min_daily_corr": ETF_MIN_DAILY_CORR,
            "etf_max_growth_diff_pct": 100.0 * ETF_MAX_GROWTH_DIFF,
            "max_missing_share": MAX_MISSING_SHARE,
        },
    }
    D1_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ── Step 2: run the pre-registered test (only after D1 passes) ──────────────

def load_research_data(data_dir: Path = DATA_SUBDIR) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load the saved research parquets for crypto and ETFs."""
    crypto = {s: _normalize_frame(pd.read_parquet(data_dir / f"{s}.parquet")) for s in COINS}
    etfs = {s: _normalize_frame(pd.read_parquet(data_dir / f"{s}.parquet")) for s in ETFS}
    return crypto, etfs


def _latest_common_date(crypto: dict[str, pd.DataFrame], etfs: dict[str, pd.DataFrame]) -> pd.Timestamp:
    """Return the latest date available across all four price series."""
    ends = [df.index[-1] for df in (*crypto.values(), *etfs.values())]
    return min(ends)


def _evaluate_window(
    crypto: dict[str, pd.DataFrame],
    etfs: dict[str, pd.DataFrame],
    crypto_targets: dict[str, pd.DataFrame],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    stress: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Run BH, CT, CV, CV20, V, and B_QQQ over one date window."""
    c_delay = STRESS_EXTRA_DELAY if stress else 0
    c_cost = CRYPTO_STRESS_COST_BPS if stress else CRYPTO_COST_BPS
    e_delay = STRESS_EXTRA_DELAY if stress else 0
    e_cost = ETF_STRESS_COST_BPS if stress else ETF_COST_BPS
    bil_close = etfs["BIL"]["Close"]

    results: dict[str, dict[str, Any]] = {}
    sims: dict[str, dict[str, Any]] = {}

    for rule in ("BH", *RULES):
        sim = simulate_crypto(
            crypto,
            crypto_targets[rule],
            start,
            end,
            delay=c_delay,
            cost_bps=c_cost,
            hold_only=(rule == "BH"),
        )
        avg_w = {col: float(sim["weights"][col].mean()) for col in sim["weights"].columns}
        results[rule] = metrics(
            sim["equity"],
            bil_close,
            periods_per_year=CRYPTO_DAYS_PER_YEAR,
            avg_weights=avg_w,
            turnover=sim["turnover"],
        )
        sims[rule] = sim

    for name, hold_only in (("V", False), ("B_QQQ", True)):
        sim = simulate_etf_rule(
            etfs["QQQ"],
            etfs["BIL"],
            start,
            end,
            hold_only=hold_only,
            delay=e_delay,
            cost_bps=e_cost,
        )
        results[name] = metrics(
            sim["equity"],
            bil_close,
            periods_per_year=NYSE_DAYS_PER_YEAR,
            avg_weights={"QQQ": float(sim["weights"].mean()), "BIL": float(1.0 - sim["weights"].mean())},
            turnover=sim["turnover"],
        )
        sims[name] = sim

    return results, sims


def _bil_cagr(bil_close: pd.Series, start: str | pd.Timestamp, end: str | pd.Timestamp) -> float:
    """BIL buy-and-hold CAGR over a window (for Exam Gate E3)."""
    s = bil_close.loc[pd.Timestamp(start):pd.Timestamp(end)]
    years = (s.index[-1] - s.index[0]).days / 365.25
    total = float(s.iloc[-1] / s.iloc[0])
    return round(100.0 * (total ** (1.0 / years) - 1.0), 3)


def run_engine_step() -> dict[str, Any]:
    """Run the pre-registered H-crypto-trend backtest (only if D1 passed)."""
    if not D1_JSON.exists():
        raise RuntimeError(f"Missing {D1_JSON}. Run with --step data first.")
    d1 = json.loads(D1_JSON.read_text(encoding="utf-8"))
    if not d1.get("d1_pass"):
        raise RuntimeError("D1 data gate FAILED. Refusing to run H-crypto-trend.")

    crypto, etfs = load_research_data(DATA_SUBDIR)
    last_common = _latest_common_date(crypto, etfs)

    # Align coin Closes onto BTC's calendar (ETH stays NaN until it launches).
    btc_cal = crypto["BTC-USD"].index
    closes_df = pd.DataFrame({coin: crypto[coin]["Close"].reindex(btc_cal) for coin in COINS})
    sig_days = month_end_days(btc_cal)
    sig_days = sig_days[sig_days < btc_cal[-1]]
    crypto_targets = {rule: crypto_target_table(rule, closes_df, sig_days) for rule in ("BH", *RULES)}

    # Decision window (base and stress).
    decision, dec_sims = _evaluate_window(crypto, etfs, crypto_targets, *DECISION, stress=False)
    stress, _ = _evaluate_window(crypto, etfs, crypto_targets, *DECISION, stress=True)

    # Sub-periods (base settings, for G3).
    subperiods: dict[str, dict[str, dict[str, Any]]] = {}
    for s_start, s_end in SUBPERIODS:
        label = f"{s_start[:4]}_{s_end[:4]}"
        sub_res, _ = _evaluate_window(crypto, etfs, crypto_targets, s_start, s_end, stress=False)
        subperiods[label] = sub_res

    gates = judge_decision(decision, stress, subperiods)

    # Diagnostics (recorded, not judged).
    diagnostics: dict[str, Any] = {}
    for name, sim in dec_sims.items():
        yr = yearly_returns(sim["equity"])
        diagnostics[name] = {
            "yearly_returns_pct": yr,
            "crash_years": {y: yr.get(y) for y in (2018, 2020, 2022)},
            "switches_per_year": switches_per_year(sim["weights"]),
        }

    # ETH eligibility date (first month-end with >= 200 ETH bars).
    eth_eligible_days = [
        d for d in sig_days
        if int(closes_df["ETH-USD"].loc[:d].dropna().shape[0]) >= TREND_DAYS
    ]
    eth_first_signal = str(eth_eligible_days[0].date()) if eth_eligible_days else None

    result: dict[str, Any] = {
        "hypothesis": HYPOTHESIS,
        "research_only": True,
        "approves_trading": False,
        "decision_window": DECISION,
        "latest_common_date": str(last_common.date()),
        "eth_first_signal_day": eth_first_signal,
        "sha256": d1["sha256"],
        "decision": decision,
        "stress": stress,
        "subperiods": subperiods,
        "gates": gates,
        "diagnostics": diagnostics,
    }

    # One-time final exam (2023–latest) ONLY for rules that pass G1–G4.
    passing = [rule for rule in RULES if gates[rule]["passes_decision"]]
    result["passing_decision_rules"] = passing
    if passing:
        exam, exam_sims = _evaluate_window(crypto, etfs, crypto_targets, EXAM_START, last_common, stress=False)
        bil_exam_cagr = _bil_cagr(etfs["BIL"]["Close"], EXAM_START, last_common)
        result["exam_window"] = (EXAM_START, str(last_common.date()))
        result["bil_exam_cagr_pct"] = bil_exam_cagr
        result["exam"] = exam
        result["exam_gates"] = {rule: judge_exam(exam, bil_exam_cagr, rule) for rule in passing}
        result["exam_yearly_returns_pct"] = {
            name: yearly_returns(sim["equity"]) for name, sim in exam_sims.items()
        }
        result["verdicts"] = {
            rule: ("passes" if result["exam_gates"][rule]["passes_exam"] else "fails_exam")
            if rule in passing
            else "fails_decision_gates"
            for rule in RULES
        }
    else:
        result["exam_used"] = False
        result["verdicts"] = {rule: "fails_decision_gates" for rule in RULES}

    RESULT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered H-crypto-trend research check.")
    parser.add_argument("--step", choices=("data", "run"), required=True)
    args = parser.parse_args()
    if args.step == "data":
        report = run_data_step()
        print(json.dumps({"d1_pass": report["d1_pass"], "output": str(D1_JSON)}, indent=2))
    else:
        result = run_engine_step()
        print(json.dumps({"verdicts": result["verdicts"], "output": str(RESULT_JSON)}, indent=2))


if __name__ == "__main__":
    main()
