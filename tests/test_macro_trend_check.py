"""Unit tests for the pre-registered H-macro-trend check (fake prices only).

PLAIN ENGLISH:
These tests check every rule in `macro_trend_check.py` using tiny made-up
price tables — no internet access and no real market data.  They pin:
  - MT gives fixed inverse-volatility slots across all 5 macro ETFs, moves
    any ETF at/below its 200-session average into BIL, and sums to 1.0.
  - MTV holds 100% BIL when nothing is trending up, otherwise assigns
    inverse-vol weights across the trending subset scaled to 20% mix vol
    (never borrowing above 1.0).
  - V and M match the exact Rule V and Rule M math from H-multi-asset.
  - Trading costs (5 bps / 25 bps), initial 100% purchase cost, next-session
    Open execution timing, and the 1-session stress delay.
  - Pass/fail boundary logic for decision gates G1-G4 and exam gates E1-E3.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mt = _load("macro_trend_check", "research_evidence/macro_trend_20261226/macro_trend_check.py")
ma = _load("multi_asset_check_for_mt", "research_evidence/multi_asset_20261025/multi_asset_check.py")


def _walk(n: int, vol: float, seed: int, drift: float = 0.0005, start: str = "2018-01-01") -> pd.Series:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n)
    rets = rng.normal(drift, vol / np.sqrt(252.0), n)
    return pd.Series(100.0 * np.cumprod(1.0 + rets), index=days, dtype=float)


def _trend_series(n: int, vol: float, seed: int, up: bool) -> pd.Series:
    s = _walk(n, vol, seed, drift=0.0)
    tail = np.linspace(1.0, 2.5 if up else 0.3, 50)
    vals = s.to_numpy().copy()
    vals[-50:] *= tail
    return pd.Series(vals, index=s.index, dtype=float)


def _trade_from_closes(closes: dict[str, pd.Series]) -> dict[str, pd.DataFrame]:
    return {
        sym: pd.DataFrame({"Open": s.to_numpy(), "Close": s.to_numpy()}, index=s.index)
        for sym, s in closes.items()
    }


def test_mt_fixed_inverse_vol_slots_and_sma200_filter():
    closes = pd.DataFrame({
        "QQQ": _trend_series(260, 0.25, 1, up=True),
        "TLT": _trend_series(260, 0.12, 2, up=False),
        "GLD": _trend_series(260, 0.15, 3, up=True),
        "DBC": _trend_series(260, 0.20, 4, up=False),
        "UUP": _trend_series(260, 0.08, 5, up=True),
    })
    day = closes.index[-1]
    w = mt.mt_target(closes, day)
    rets = closes.pct_change().dropna().tail(63)
    vols = rets.apply(mt.annual_vol)
    base = (1.0 / vols) / (1.0 / vols).sum()

    assert sum(w.values()) == pytest.approx(1.0)
    assert w["TLT"] == 0.0 and w["DBC"] == 0.0
    for sym in ("QQQ", "GLD", "UUP"):
        assert w[sym] == pytest.approx(float(base[sym]))
    assert w["BIL"] == pytest.approx(float(base["TLT"] + base["DBC"]))


def test_mtv_all_down_is_cash_and_subset_scales_to_20pct():
    down = pd.DataFrame({
        sym: _trend_series(260, 0.15, i, up=False)
        for i, sym in enumerate(mt.MACRO)
    })
    w_all_down = mt.mtv_target(down, down.index[-1])
    assert w_all_down == pytest.approx({s: (1.0 if s == "BIL" else 0.0) for s in mt.ALL_SYMBOLS})

    # High-vol trending subset should scale down below 1.0 gross.
    mixed = pd.DataFrame({
        "QQQ": _trend_series(260, 0.45, 10, up=True),
        "TLT": _trend_series(260, 0.40, 11, up=True),
        "GLD": _trend_series(260, 0.15, 12, up=False),
        "DBC": _trend_series(260, 0.20, 13, up=False),
        "UUP": _trend_series(260, 0.08, 14, up=False),
    })
    day = mixed.index[-1]
    w = mt.mtv_target(mixed, day)
    assert sum(w.values()) == pytest.approx(1.0)
    assert w["GLD"] == 0.0 and w["DBC"] == 0.0 and w["UUP"] == 0.0
    rets = mixed[["QQQ", "TLT"]].pct_change().dropna().tail(63)
    vols = rets.apply(mt.annual_vol)
    base = (1.0 / vols) / (1.0 / vols).sum()
    mix_vol = mt.annual_vol(rets.to_numpy() @ base.to_numpy())
    k = min(1.0, 0.20 / mix_vol)
    assert w["QQQ"] == pytest.approx(k * float(base["QQQ"]))
    assert w["TLT"] == pytest.approx(k * float(base["TLT"]))
    assert w["BIL"] == pytest.approx(1.0 - k)


def test_v_and_m_match_multi_asset_check():
    closes = pd.DataFrame({
        "QQQ": _walk(260, 0.30, 21),
        "TLT": _walk(260, 0.15, 22),
        "GLD": _walk(260, 0.18, 23),
        "DBC": _walk(260, 0.20, 24),
        "UUP": _walk(260, 0.08, 25),
    })
    day = closes.index[-1]
    w_v = mt.v_target(closes["QQQ"], day)
    ref_v = ma.v_target(closes["QQQ"], day)
    assert w_v["QQQ"] == pytest.approx(ref_v["QQQ"])
    assert w_v["BIL"] == pytest.approx(ref_v["BIL"])

    w_m = mt.m_target(closes, day)
    ref_m = ma.mix_target(closes[["QQQ", "TLT", "GLD"]], day, cap=1.0)
    for sym in ("QQQ", "TLT", "GLD", "BIL"):
        assert w_m[sym] == pytest.approx(ref_m[sym])
    assert w_m["DBC"] == 0.0 and w_m["UUP"] == 0.0


def test_simulate_costs_and_delay():
    days = pd.bdate_range("2021-01-29", periods=6)  # 2021-01-29 is month end
    qqq = pd.Series([100.0, 100.0, 110.0, 121.0, 121.0, 121.0], index=days)
    flat = pd.Series(100.0, index=days)
    trade = _trade_from_closes({s: (qqq if s == "QQQ" else flat) for s in mt.ALL_SYMBOLS})
    row_cash = {s: (1.0 if s == "BIL" else 0.0) for s in mt.ALL_SYMBOLS}
    row_qqq = {s: (1.0 if s == "QQQ" else 0.0) for s in mt.ALL_SYMBOLS}
    targets = pd.DataFrame([row_cash, row_qqq], index=[days[0] - pd.Timedelta(days=1), days[0]])

    # Base: trades at days[1] Open (100), catches 100 -> 110 -> 121.
    on_time = mt.simulate(trade, targets, days[0], days[-1], delay=0, cost_bps=0.0)
    assert on_time["equity"].iloc[-1] == pytest.approx(1.21)
    # Stress: trades at days[2] Open (110), catches 110 -> 121.
    delayed = mt.simulate(trade, targets, days[0], days[-1], delay=1, cost_bps=0.0)
    assert delayed["equity"].iloc[-1] == pytest.approx(1.10)

    # Costs: initial 100% buy (1.0), then full switch BIL -> QQQ (change = 2.0 across 2 legs).
    costed = mt.simulate(trade, targets, days[0], days[-1], delay=0, cost_bps=10.0)
    assert costed["equity"].iloc[-1] == pytest.approx(1.21 * (1.0 - 0.001 * 1.0) * (1.0 - 0.001 * 2.0))
    assert costed["turnover"] == pytest.approx(3.0)


def test_decision_and_exam_gates():
    v = {"sharpe": 0.60, "max_drawdown_pct": -35.0, "cagr_pct": 11.0, "total_return_pct": 200.0}
    m = {"sharpe": 0.85, "max_drawdown_pct": -22.0, "cagr_pct": 9.0, "total_return_pct": 150.0}
    decision = {
        "V": v,
        "M": m,
        "MT": {"sharpe": 0.85, "max_drawdown_pct": -20.0, "cagr_pct": 8.0, "total_return_pct": 120.0},
        "MTV": {"sharpe": 0.84, "max_drawdown_pct": -18.0, "cagr_pct": 8.5, "total_return_pct": 130.0},
    }
    subperiods = {
        "p1": {"V": {"sharpe": 0.5}, "M": m, "MT": {"sharpe": 0.7, "total_return_pct": 10.0}, "MTV": {"sharpe": 0.7, "total_return_pct": 10.0}},
        "p2": {"V": {"sharpe": 0.8}, "M": m, "MT": {"sharpe": 0.6, "total_return_pct": 5.0}, "MTV": {"sharpe": 0.9, "total_return_pct": 15.0}},
        "p3": {"V": {"sharpe": 0.4}, "M": m, "MT": {"sharpe": 0.5, "total_return_pct": 8.0}, "MTV": {"sharpe": 0.5, "total_return_pct": -1.0}},
    }
    gates = mt.judge_decision(decision, decision, subperiods)
    assert gates["MT"]["passes_decision"] is True
    assert gates["MTV"]["G1_sharpe"] is False
    assert gates["MTV"]["G3_subperiods"] is False  # negative subperiod return
    assert gates["MTV"]["passes_decision"] is False

    exam = {
        "V": {"sharpe": 1.00, "max_drawdown_pct": -22.0, "cagr_pct": 25.0},
        "M": {"sharpe": 0.95, "max_drawdown_pct": -10.0, "cagr_pct": 15.0},
        "MT": {"sharpe": 0.80, "max_drawdown_pct": -15.0, "cagr_pct": 7.5},
        "MTV": {"sharpe": 0.80, "max_drawdown_pct": -16.0, "cagr_pct": 7.5},
    }
    assert mt.judge_exam(exam, bil_exam_cagr=4.5, rule="MT")["passes_exam"] is True
    assert mt.judge_exam(exam, bil_exam_cagr=4.5, rule="MTV")["E1_drawdown"] is False
    assert mt.judge_exam(exam, bil_exam_cagr=4.5, rule="MTV")["passes_exam"] is False
