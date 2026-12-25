"""
macro_trend_check.py — pre-registered "H-macro-trend" test.

PLAIN ENGLISH:
Rule V trades QQQ and T-bills (BIL).  Rule M (from H-multi-asset) mixes QQQ,
long US Treasuries (TLT), and gold (GLD) using inverse-volatility weights
scaled to a 20% yearly swing; it was much smoother than V, but still lost
-19.3% in 2022 when stocks and bonds fell together.

This script tests whether adding a **200-session trend filter** plus two
inflation/crisis diversifiers — **DBC** (broad commodities) and **UUP** (US
Dollar Index) — beats BOTH Rule V and Rule M on risk-adjusted return (Sharpe)
and drawdown, with NO borrowing and all idle cash parked in **BIL** (earning
T-bill interest):

  MT    Macro Trend (fixed inverse-vol slots):
        At each month-end NYSE Close, give each of the 5 ETFs (QQQ, TLT, GLD,
        DBC, UUP) a slot proportional to 1 / its 63-session volatility.  Hold
        an ETF's slot only if its Close is strictly above its 200-session
        average; otherwise put that slot into BIL.

  MTV   Macro Trend + 20% Vol Target (reallocated across trending ETFs):
        Pick only the ETFs strictly above their 200-session average.  If none
        qualify, hold 100% BIL.  Otherwise assign inverse-vol weights across
        the trending ETFs, measure the 63-session volatility of that mix, and
        scale by min(1.0, 20% / mix_vol).  Leftover weight goes to BIL.

References recomputed on the exact same dates and cost model:
  V     Rule V (QQQ/BIL 20% vol target — what the paper account trades).
  M     Rule M (QQQ/TLT/GLD inverse-vol 20% vol target, from H-multi-asset).
  B_QQQ Buy-and-hold QQQ (context only).

Costs: 5 bps per unit of weight traded across all 6 ETF legs (including BIL)
in the base test; 25 bps + 1 extra NYSE session of delay in the stress test.

Two-step workflow:
  1. python research_evidence/macro_trend_20261226/macro_trend_check.py --step data
     Downloads fresh auto-adjusted ETF data into research_evidence/.../data/
     (never touches data/), checks Gate D1, and writes macro_trend_d1.json.

  2. python research_evidence/macro_trend_20261226/macro_trend_check.py --step run
     Refuses to start unless D1 passed.  Runs decision window, stress test,
     3 sub-periods, gates G1-G4, and (only for passing rules) the one-time
     2023-latest exam.  Writes macro_trend_check.json.

Research only: nothing here touches data/, any locked file, or live paper
trading.  The full pre-registration lives in
Documentation/DELAY_STRESS_PAPER_ADVISORY.md ("Hypothesis H-macro-trend").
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
D1_JSON = OUT_DIR / "macro_trend_d1.json"
RESULT_JSON = OUT_DIR / "macro_trend_check.json"
HYPOTHESIS = "H-macro-trend"

MACRO = ("QQQ", "TLT", "GLD", "DBC", "UUP")
M_RISKY = ("QQQ", "TLT", "GLD")
CASH = "BIL"
ALL_SYMBOLS = (*MACRO, CASH)
LOCAL_CHECK_SYMBOLS = ("QQQ", "TLT", "GLD", "BIL")
RULES = ("MT", "MTV")

# Date windows (inclusive).
DECISION = ("2008-01-02", "2022-12-30")
SUBPERIODS = (
    ("2008-01-02", "2012-12-31"),
    ("2013-01-01", "2017-12-31"),
    ("2018-01-01", "2022-12-30"),
)
EXAM_START = "2023-01-03"
PRE_DECISION_CUTOFF = "2007-12-31"

# Strategy parameters (fixed before any data download or run).
TREND_SESSIONS = 200
VOL_SESSIONS = 63
VOL_TARGET = 0.20
COST_BPS = 5.0
STRESS_COST_BPS = 25.0
STRESS_EXTRA_DELAY = 1
TRADING_DAYS = 252

# D1 data gate thresholds.
ETF_MIN_DAILY_CORR = 0.999
ETF_MAX_GROWTH_DIFF = 0.01          # ±1% cumulative growth gap vs local data/
MAX_MISSING_SHARE = 0.01            # < 1% missing sessions vs QQQ

# Decision gates (G1–G4) and exam gates (E1–E3).
G1_SHARPE_EDGE_OVER_V = 0.25
G2_DD_IMPROVEMENT_OVER_V = 15.0     # percentage points shallower than V
EXAM_DD_SLACK_VS_M = 5.0            # at most 5 pts worse than M's exam DD
EXAM_SHARPE_SLACK_VS_V = 0.20
EXAM_SHARPE_SLACK_VS_M = 0.15
EXAM_CAGR_ABOVE_BIL = 3.0           # pts/yr above BIL

# Tiny tolerance so binary floating-point rounding never breaks an exact boundary.
_EPS = 1e-9


# ── Small helpers ───────────────────────────────────────────────────────────

def _normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns, drop time zones, sort, keep Open/Close."""
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    idx = pd.DatetimeIndex(pd.to_datetime(out.index))
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    keep = [c for c in ("Open", "Close") if c in out.columns]
    return out[keep].astype(float)


def _sha256(path: Path) -> str:
    """SHA-256 fingerprint for reproducibility."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def month_end_sessions(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the last NYSE trading session in each calendar month."""
    if len(index) == 0:
        return pd.DatetimeIndex([])
    series = index.to_series()
    return pd.DatetimeIndex(series.groupby([index.year, index.month]).max().to_numpy())


def annual_vol(returns: pd.Series | np.ndarray) -> float:
    """Annualised volatility: sample std(ddof=1) of daily returns * sqrt(252)."""
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return 0.0
    return float(np.std(arr, ddof=1) * np.sqrt(TRADING_DAYS))


def _empty_weights() -> dict[str, float]:
    return {s: 0.0 for s in ALL_SYMBOLS}


# ── Signal functions (pure, easy to unit-test) ─────────────────────────────

def _above_sma(series: pd.Series, day: pd.Timestamp, sessions: int = TREND_SESSIONS) -> bool:
    """True if `day`'s Close is strictly above its trailing `sessions`-day mean."""
    hist = series.loc[:day].dropna().tail(sessions)
    if len(hist) < sessions:
        return False
    return float(hist.iloc[-1]) > float(hist.mean())


def mt_target(
    closes: pd.DataFrame,
    day: pd.Timestamp,
    *,
    trend_sessions: int = TREND_SESSIONS,
    vol_sessions: int = VOL_SESSIONS,
) -> dict[str, float]:
    """Rule MT: fixed inverse-vol slots across 5 macro ETFs, filtered by SMA200.

    Plain-language steps:
      1. Measure how wildly each of the 5 ETFs swung over the last 63 days.
      2. Give calmer ETFs bigger fixed slots (proportional to 1 / volatility).
      3. Only hold an ETF's slot if its Close is above its 200-session average.
      4. Any ETF below its 200-session average puts its slot into BIL (T-bills).
    """
    day = pd.Timestamp(day)
    hist = closes[list(MACRO)].loc[:day].dropna()
    rets = hist.pct_change().dropna().tail(vol_sessions)
    if len(rets) < vol_sessions:
        raise ValueError(f"Not enough volatility history for MT on {day}")

    vols = rets.apply(annual_vol)
    if (vols <= 0).any():
        raise ValueError(f"Zero volatility encountered for MT on {day}")
    inv = 1.0 / vols
    base = inv / inv.sum()

    weights = _empty_weights()
    for sym in MACRO:
        if _above_sma(closes[sym], day, trend_sessions):
            weights[sym] = float(base[sym])
    weights[CASH] = max(0.0, 1.0 - sum(weights[s] for s in MACRO))
    return weights


def mtv_target(
    closes: pd.DataFrame,
    day: pd.Timestamp,
    *,
    trend_sessions: int = TREND_SESSIONS,
    vol_sessions: int = VOL_SESSIONS,
    target_vol: float = VOL_TARGET,
) -> dict[str, float]:
    """Rule MTV: inverse-vol across trending ETFs, scaled to 20% mix vol.

    Plain-language steps:
      1. Keep only the ETFs whose Close is above their 200-session average.
      2. If none are trending up, hold 100% BIL (T-bills).
      3. Assign inverse-vol weights across the trending ETFs (summing to 1).
      4. Measure the 63-session volatility of that trending mix (counting how
         the ETFs move together) and scale by min(1.0, 20% / mix_vol).
      5. Park the remaining weight (1 - scale) in BIL.  Never borrows.
    """
    day = pd.Timestamp(day)
    trending = [sym for sym in MACRO if _above_sma(closes[sym], day, trend_sessions)]
    weights = _empty_weights()
    if not trending:
        weights[CASH] = 1.0
        return weights

    hist = closes[trending].loc[:day].dropna()
    rets = hist.pct_change().dropna().tail(vol_sessions)
    if len(rets) < vol_sessions:
        raise ValueError(f"Not enough volatility history for MTV on {day}")

    vols = rets.apply(annual_vol)
    if (vols <= 0).any():
        raise ValueError(f"Zero volatility encountered for MTV on {day}")
    inv = 1.0 / vols
    base = inv / inv.sum()
    mix_vol = annual_vol(rets.to_numpy() @ base.to_numpy())
    k = float(min(1.0, target_vol / mix_vol)) if mix_vol > 0 else 1.0

    for sym in trending:
        weights[sym] = float(k * base[sym])
    weights[CASH] = max(0.0, 1.0 - k)
    return weights


def m_target(
    closes: pd.DataFrame,
    day: pd.Timestamp,
    *,
    vol_sessions: int = VOL_SESSIONS,
    target_vol: float = VOL_TARGET,
) -> dict[str, float]:
    """Rule M (from H-multi-asset): QQQ/TLT/GLD inverse-vol, 20% mix vol."""
    day = pd.Timestamp(day)
    hist = closes[list(M_RISKY)].loc[:day].dropna()
    rets = hist.pct_change().dropna().tail(vol_sessions)
    if len(rets) < vol_sessions:
        raise ValueError(f"Not enough volatility history for M on {day}")

    vols = rets.apply(annual_vol)
    inv = 1.0 / vols
    base = inv / inv.sum()
    mix_vol = annual_vol(rets.to_numpy() @ base.to_numpy())
    k = float(min(1.0, target_vol / mix_vol)) if mix_vol > 0 else 1.0

    weights = _empty_weights()
    for sym in M_RISKY:
        weights[sym] = float(k * base[sym])
    weights[CASH] = max(0.0, 1.0 - k)
    return weights


def v_target(
    qqq_close: pd.Series,
    day: pd.Timestamp,
    *,
    vol_sessions: int = VOL_SESSIONS,
    target_vol: float = VOL_TARGET,
) -> dict[str, float]:
    """Rule V: QQQ = min(1.0, 20% / 63-session QQQ volatility), rest in BIL."""
    rets = qqq_close.loc[:pd.Timestamp(day)].pct_change().dropna().tail(vol_sessions)
    if len(rets) < vol_sessions:
        w = 1.0
    else:
        vol = annual_vol(rets)
        w = float(min(1.0, target_vol / vol)) if vol > 0 else 1.0
    weights = _empty_weights()
    weights["QQQ"] = w
    weights[CASH] = 1.0 - w
    return weights


def target_table(
    rule: str,
    macro_close: pd.DataFrame,
    signal_days: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Build one row of target weights (all 6 ETFs) per month-end signal day."""
    rows: list[dict[str, float]] = []
    for day in signal_days:
        if rule == "MT":
            rows.append(mt_target(macro_close, day))
        elif rule == "MTV":
            rows.append(mtv_target(macro_close, day))
        elif rule == "M":
            rows.append(m_target(macro_close, day))
        elif rule == "V":
            rows.append(v_target(macro_close["QQQ"], day))
        elif rule == "B_QQQ":
            w = _empty_weights()
            w["QQQ"] = 1.0
            rows.append(w)
        else:
            raise ValueError(f"Unknown rule: {rule}")
    return pd.DataFrame(rows, index=signal_days, columns=list(ALL_SYMBOLS))


# ── Portfolio simulation (one shared engine for every rule) ─────────────────

def simulate(
    trade: dict[str, pd.DataFrame],
    targets: pd.DataFrame,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    delay: int = 0,
    cost_bps: float = COST_BPS,
    hold_only: bool = False,
) -> dict[str, Any]:
    """Run any unlevered 6-ETF rule from `start` to `end` on Open/Close prices.

    Every rule uses the exact same loop so comparisons are 100% apples-to-apples:
      1. Overnight move: each ETF held moves from yesterday's Close to today's Open.
      2. Rebalance (on scheduled days): signals decided at month-end Close trade
         at the Open `1 + delay` NYSE sessions later.  Trading cost is paid on
         the sum of absolute weight changes across all 6 ETF legs (including BIL).
         The initial purchase pays on 100% of the portfolio.
      3. Intraday move: each ETF held moves from today's Open to today's Close.
    """
    symbols = list(ALL_SYMBOLS)
    cal = trade[CASH].index
    days = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    if len(days) == 0:
        raise ValueError(f"No trading dates inside {start}..{end}")

    opens = pd.DataFrame({s: trade[s]["Open"] for s in symbols}).reindex(days)
    closes = pd.DataFrame({s: trade[s]["Close"] for s in symbols}).reindex(days)

    trade_on: dict[pd.Timestamp, pd.Series] = {}
    for signal_day, row in targets.iterrows():
        pos = int(cal.searchsorted(signal_day, side="right")) + delay
        if pos < len(cal):
            trade_on[cal[pos]] = row

    first = targets[targets.index < days[0]]
    if first.empty:
        raise ValueError(f"No target decided before {days[0].date()}")
    trade_on[days[0]] = first.iloc[-1]

    cost = cost_bps / 1e4
    hold = pd.Series(0.0, index=symbols)
    value = 1.0
    prev_close = None
    equity: list[float] = []
    weight_rows: list[pd.Series] = []
    turnover = 0.0

    for i, day in enumerate(days):
        o, c = opens.loc[day], closes.loc[day]
        if i > 0:
            hold = hold * (o / prev_close)
            value = float(hold.sum())
        if day in trade_on and (i == 0 or not hold_only):
            target = trade_on[day].astype(float)
            current = hold / value if i > 0 else pd.Series(0.0, index=symbols)
            change = float((target - current).abs().sum())
            value *= 1.0 - cost * change
            turnover += change
            hold = value * target
        hold = hold * (c / o)
        value = float(hold.sum())
        equity.append(value)
        weight_rows.append(hold / value if value > 0 else pd.Series(0.0, index=symbols))
        prev_close = c

    return {
        "equity": pd.Series(equity, index=days),
        "weights": pd.DataFrame(weight_rows, index=days, columns=symbols),
        "turnover": float(turnover),
    }


# ── Metrics & gates ─────────────────────────────────────────────────────────

def metrics(
    curve: pd.Series,
    bil_close: pd.Series,
    *,
    weights: pd.DataFrame | None = None,
    turnover: float | None = None,
) -> dict[str, Any]:
    """CAGR, Sharpe over BIL, max drawdown, total return, turnover, avg weights."""
    rets = curve.pct_change().dropna()
    cash = bil_close.reindex(curve.index).pct_change().reindex(rets.index).fillna(0.0)
    excess = rets - cash
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    total = float(curve.iloc[-1])
    peak = curve.cummax()
    std = float(excess.std(ddof=1)) if len(excess) > 1 else 0.0
    sharpe = float(excess.mean() / std * np.sqrt(TRADING_DAYS)) if std > 0 else None

    out: dict[str, Any] = {
        "cagr_pct": round(100.0 * (total ** (1.0 / years) - 1.0), 3) if years > 0 else None,
        "sharpe": round(sharpe, 3) if sharpe is not None else None,
        "max_drawdown_pct": round(100.0 * float((curve / peak - 1.0).min()), 2),
        "total_return_pct": round(100.0 * (total - 1.0), 2),
    }
    if turnover is not None and years > 0:
        out["turnover_per_year"] = round(float(turnover / years), 2)
    if weights is not None:
        out["avg_weights"] = {col: round(float(weights[col].mean()), 3) for col in weights.columns}
    return out


def _g1_g2(m: dict[str, Any], v: dict[str, Any], ref_m: dict[str, Any]) -> dict[str, bool]:
    """Check G1 (Sharpe vs V and M) and G2 (max drawdown vs V and M)."""
    g1 = (
        m["sharpe"] + _EPS >= v["sharpe"] + G1_SHARPE_EDGE_OVER_V
        and m["sharpe"] + _EPS >= ref_m["sharpe"]
    )
    g2 = (
        m["max_drawdown_pct"] + _EPS >= v["max_drawdown_pct"] + G2_DD_IMPROVEMENT_OVER_V
        and m["max_drawdown_pct"] + _EPS >= ref_m["max_drawdown_pct"]
    )
    return {"G1_sharpe": bool(g1), "G2_drawdown": bool(g2)}


def judge_decision(
    decision: dict[str, dict[str, Any]],
    stress: dict[str, dict[str, Any]],
    subperiods: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Apply pre-registered decision gates G1–G4 to MT and MTV."""
    out: dict[str, dict[str, Any]] = {}
    for rule in RULES:
        base_checks = _g1_g2(decision[rule], decision["V"], decision["M"])
        stress_checks = _g1_g2(stress[rule], stress["V"], stress["M"])
        beats_v_count = sum(
            1 for sp in subperiods.values()
            if sp[rule]["sharpe"] + _EPS >= sp["V"]["sharpe"]
        )
        all_positive = all(sp[rule]["total_return_pct"] > 0.0 for sp in subperiods.values())
        g3 = bool(beats_v_count >= 2 and all_positive)
        g4 = bool(stress_checks["G1_sharpe"] and stress_checks["G2_drawdown"])
        passed = bool(base_checks["G1_sharpe"] and base_checks["G2_drawdown"] and g3 and g4)
        out[rule] = {
            **base_checks,
            "G3_subperiods": g3,
            "G3_detail": {
                "beats_v_sharpe_count": beats_v_count,
                "all_positive_return": all_positive,
            },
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
    v = exam["V"]
    ref_m = exam["M"]
    e1 = (
        m["max_drawdown_pct"] + _EPS >= v["max_drawdown_pct"]
        and m["max_drawdown_pct"] + _EPS >= ref_m["max_drawdown_pct"] - EXAM_DD_SLACK_VS_M
    )
    e2 = (
        m["sharpe"] + _EPS >= v["sharpe"] - EXAM_SHARPE_SLACK_VS_V
        and m["sharpe"] + _EPS >= ref_m["sharpe"] - EXAM_SHARPE_SLACK_VS_M
    )
    e3 = m["cagr_pct"] + _EPS >= bil_exam_cagr + EXAM_CAGR_ABOVE_BIL
    return {
        "E1_drawdown": bool(e1),
        "E2_sharpe": bool(e2),
        "E3_cagr_vs_bil": bool(e3),
        "passes_exam": bool(e1 and e2 and e3),
    }


# ── Diagnostics (recorded, not judged) ──────────────────────────────────────

def yearly_returns(curve: pd.Series) -> dict[int, float]:
    year_end = curve.groupby(curve.index.year).last()
    start = pd.concat([pd.Series([1.0], index=[year_end.index[0] - 1]), year_end]).shift(1).dropna()
    return {int(y): round(100.0 * float(year_end[y] / start[y] - 1.0), 2) for y in year_end.index}


def switches_per_year(weights: pd.DataFrame, threshold: float = 0.01) -> float:
    diff = weights[list(MACRO)].diff().abs().sum(axis=1)
    changes = int((diff > threshold).sum())
    years = (weights.index[-1] - weights.index[0]).days / 365.25
    return round(float(changes / years), 2) if years > 0 else 0.0


# ── Step 1: download data & verify Gate D1 ──────────────────────────────────

def _compare_daily(primary: pd.Series, ref: pd.Series) -> dict[str, Any]:
    shared = primary.index.intersection(ref.index)
    if len(shared) < 30:
        return {"overlap_days": int(len(shared)), "corr": None, "growth_diff_pct": None}
    p = primary.reindex(shared).astype(float)
    r = ref.reindex(shared).astype(float)
    corr = float(p.pct_change().dropna().corr(r.pct_change().dropna()))
    p_growth = float(p.iloc[-1] / p.iloc[0])
    r_growth = float(r.iloc[-1] / r.iloc[0])
    growth_diff = (p_growth / r_growth) - 1.0
    return {
        "overlap_days": int(len(shared)),
        "overlap_start": str(shared[0].date()),
        "overlap_end": str(shared[-1].date()),
        "corr": round(corr, 5),
        "primary_growth": round(p_growth, 4),
        "ref_growth": round(r_growth, 4),
        "growth_diff_pct": round(100.0 * growth_diff, 3),
    }


def run_data_step() -> dict[str, Any]:
    """Download fresh auto-adjusted ETFs into research_evidence/.../data/ and check D1."""
    import yfinance as yf

    DATA_SUBDIR.mkdir(parents=True, exist_ok=True)
    frames: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}
    date_ranges: dict[str, dict[str, Any]] = {}

    for sym in ALL_SYMBOLS:
        raw = yf.download(sym, start="2006-01-01", progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            raise RuntimeError(f"yfinance returned no data for {sym}")
        df = _normalize_frame(raw)
        path = DATA_SUBDIR / f"{sym}.parquet"
        df.to_parquet(path)
        frames[sym] = df
        hashes[sym] = _sha256(path)
        date_ranges[sym] = {
            "rows": int(len(df)),
            "start": str(df.index[0].date()),
            "end": str(df.index[-1].date()),
        }

    # Check local data/ agreement for QQQ, TLT, GLD, BIL.
    local_checks: dict[str, Any] = {}
    local_ok = True
    for sym in LOCAL_CHECK_SYMBOLS:
        local_df = _normalize_frame(pd.read_parquet(Path("data") / f"{sym}.parquet", columns=["Open", "Close"]))
        cmp = _compare_daily(frames[sym]["Close"], local_df["Close"])
        passed = (
            cmp["corr"] is not None
            and cmp["corr"] >= ETF_MIN_DAILY_CORR
            and cmp["growth_diff_pct"] is not None
            and abs(cmp["growth_diff_pct"]) <= 100.0 * ETF_MAX_GROWTH_DIFF
        )
        local_checks[sym] = {**cmp, "passes": bool(passed)}
        local_ok = local_ok and bool(passed)

    # Check pre-2008 history (>= 200 sessions) and missingness/NaNs/non-positives.
    qqq_idx = frames["QQQ"].index
    dec_ref = qqq_idx[(qqq_idx >= DECISION[0]) & (qqq_idx <= DECISION[1])]
    exam_ref = qqq_idx[qqq_idx >= EXAM_START]
    quality_checks: dict[str, Any] = {}
    quality_ok = True
    for sym in ALL_SYMBOLS:
        df = frames[sym]
        pre_count = int((df.index <= PRE_DECISION_CUTOFF).sum())
        miss_dec = round(float(1.0 - dec_ref.isin(df.index).mean()), 5)
        miss_exam = round(float(1.0 - exam_ref.isin(df.index).mean()), 5)
        bad_vals = int(((~np.isfinite(df)) | (df <= 0)).sum().sum())
        history_ok = True if sym == CASH else (pre_count >= TREND_SESSIONS)
        passed = history_ok and miss_dec < MAX_MISSING_SHARE and miss_exam < MAX_MISSING_SHARE and bad_vals == 0
        quality_checks[sym] = {
            "sessions_to_2007_12_31": pre_count,
            "missing_decision": miss_dec,
            "missing_exam": miss_exam,
            "bad_values": bad_vals,
            "passes": bool(passed),
        }
        quality_ok = quality_ok and bool(passed)

    d1_pass = bool(local_ok and quality_ok)
    report = {
        "hypothesis": HYPOTHESIS,
        "step": "D1",
        "d1_pass": d1_pass,
        "date_ranges": date_ranges,
        "sha256": hashes,
        "local_agreement": local_checks,
        "quality_checks": quality_checks,
    }
    D1_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ── Step 2: run the pre-registered test ─────────────────────────────────────

def load_research_data(data_dir: Path = DATA_SUBDIR) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load all 6 ETFs and return shared-date trade dict + 5-ETF close table."""
    raw = {s: _normalize_frame(pd.read_parquet(data_dir / f"{s}.parquet")) for s in ALL_SYMBOLS}
    shared = raw[CASH].index
    for s in MACRO:
        shared = shared.intersection(raw[s].index)
    macro_dates = raw[MACRO[0]].index
    for s in MACRO[1:]:
        macro_dates = macro_dates.intersection(raw[s].index)
    macro_close = pd.DataFrame({s: raw[s]["Close"].reindex(macro_dates) for s in MACRO})
    trade = {s: raw[s].reindex(shared) for s in ALL_SYMBOLS}
    return trade, macro_close


def _evaluate_window(
    trade: dict[str, pd.DataFrame],
    targets: dict[str, pd.DataFrame],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    stress: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    delay = STRESS_EXTRA_DELAY if stress else 0
    cost = STRESS_COST_BPS if stress else COST_BPS
    bil_close = trade[CASH]["Close"]
    results: dict[str, dict[str, Any]] = {}
    sims: dict[str, dict[str, Any]] = {}
    for name in ("V", "M", "B_QQQ", *RULES):
        sim = simulate(
            trade,
            targets[name],
            start,
            end,
            delay=delay,
            cost_bps=cost,
            hold_only=(name == "B_QQQ"),
        )
        results[name] = metrics(
            sim["equity"],
            bil_close,
            weights=sim["weights"],
            turnover=sim["turnover"],
        )
        sims[name] = sim
    return results, sims


def _bil_cagr(bil_close: pd.Series, start: str | pd.Timestamp, end: str | pd.Timestamp) -> float:
    s = bil_close.loc[pd.Timestamp(start):pd.Timestamp(end)]
    years = (s.index[-1] - s.index[0]).days / 365.25
    total = float(s.iloc[-1] / s.iloc[0])
    return round(100.0 * (total ** (1.0 / years) - 1.0), 3)


def run_engine_step() -> dict[str, Any]:
    """Run the pre-registered H-macro-trend backtest (only if D1 passed)."""
    if not D1_JSON.exists():
        raise RuntimeError(f"Missing {D1_JSON}. Run with --step data first.")
    d1 = json.loads(D1_JSON.read_text(encoding="utf-8"))
    if not d1.get("d1_pass"):
        raise RuntimeError("D1 data gate FAILED. Refusing to run H-macro-trend.")

    trade, macro_close = load_research_data(DATA_SUBDIR)
    cal = trade[CASH].index
    last_day = cal[-1]
    sig_days = month_end_sessions(cal)
    sig_days = sig_days[(sig_days >= pd.Timestamp(PRE_DECISION_CUTOFF)) & (sig_days < last_day)]
    targets = {name: target_table(name, macro_close, sig_days) for name in ("V", "M", "B_QQQ", *RULES)}

    decision, dec_sims = _evaluate_window(trade, targets, *DECISION, stress=False)
    stress, _ = _evaluate_window(trade, targets, *DECISION, stress=True)

    subperiods: dict[str, dict[str, dict[str, Any]]] = {}
    for s_start, s_end in SUBPERIODS:
        label = f"{s_start[:4]}_{s_end[:4]}"
        sub_res, _ = _evaluate_window(trade, targets, s_start, s_end, stress=False)
        subperiods[label] = sub_res

    gates = judge_decision(decision, stress, subperiods)

    diagnostics: dict[str, Any] = {}
    for name, sim in dec_sims.items():
        yr = yearly_returns(sim["equity"])
        diagnostics[name] = {
            "yearly_returns_pct": yr,
            "crash_years": {y: yr.get(y) for y in (2008, 2020, 2022)},
            "switches_per_year": switches_per_year(sim["weights"]),
        }

    result: dict[str, Any] = {
        "hypothesis": HYPOTHESIS,
        "research_only": True,
        "approves_trading": False,
        "decision_window": DECISION,
        "latest_common_date": str(last_day.date()),
        "sha256": d1["sha256"],
        "decision": decision,
        "stress": stress,
        "subperiods": subperiods,
        "gates": gates,
        "diagnostics": diagnostics,
    }

    passing = [rule for rule in RULES if gates[rule]["passes_decision"]]
    result["passing_decision_rules"] = passing
    if passing:
        exam, exam_sims = _evaluate_window(trade, targets, EXAM_START, last_day, stress=False)
        bil_exam_cagr = _bil_cagr(trade[CASH]["Close"], EXAM_START, last_day)
        result["exam_window"] = (EXAM_START, str(last_day.date()))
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
    parser = argparse.ArgumentParser(description="Pre-registered H-macro-trend research check.")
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
