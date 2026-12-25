"""Unit tests for the pre-registered H-crypto-trend check (fake prices only).

PLAIN ENGLISH:
These tests verify every rule in `crypto_trend_check.py` on tiny made-up
price tables — no internet access and no real market data are used.  They pin:
  - ETH stays out (BTC gets 100%) until ETH has 200 days of history, and
    missing ETH prices before launch never turn into NaN.
  - CT turns each coin ON above its 200-day average and OFF at/below it.
  - CV (40%) and CV20 (20%) scale positions down by recent 60-day volatility
    (annualised with sqrt(365)), never borrow above a coin's slot, and return
    0% when below the 200-day average.
  - Trading costs (30 bps / 60 bps) apply only to crypto weight changes;
    USD cash legs pay 0 bps.
  - Next-day Open execution timing and the 1-day stress delay.
  - Every pass/fail boundary of decision gates G1-G4 and exam gates E1-E3.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _load_module():
    path = Path("research_evidence/crypto_trend_20261226/crypto_trend_check.py")
    spec = importlib.util.spec_from_file_location("crypto_trend_check", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ct = _load_module()


def _daily_series(n: int, start: str, start_price: float = 100.0, daily_ret: float = 0.0) -> pd.Series:
    days = pd.date_range(start, periods=n, freq="D")
    vals = start_price * ((1.0 + daily_ret) ** np.arange(n))
    return pd.Series(vals, index=days, dtype=float)


def _noisy_series(n: int, start: str, annual_vol: float, seed: int, drift: float = 0.002) -> pd.Series:
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, periods=n, freq="D")
    rets = rng.normal(drift, annual_vol / np.sqrt(365.0), n)
    vals = 100.0 * np.cumprod(1.0 + rets)
    return pd.Series(vals, index=days, dtype=float)


def _trade_from_closes(closes: dict[str, pd.Series]) -> dict[str, pd.DataFrame]:
    return {
        sym: pd.DataFrame({"Open": s.to_numpy(), "Close": s.to_numpy()}, index=s.index)
        for sym, s in closes.items()
    }


def test_eth_joins_only_after_200_days_and_pre_eth_has_no_nan():
    btc = _daily_series(400, "2017-01-01", daily_ret=0.002)  # rising -> above 200d SMA
    eth = _daily_series(250, "2017-06-01", daily_ret=0.002)  # only starts mid-year
    closes = pd.DataFrame({"BTC-USD": btc, "ETH-USD": eth.reindex(btc.index)})

    # Day with < 200 ETH rows: BTC gets 100% slot, ETH gets 0%.
    early_day = btc.index[300]
    w_early = ct.crypto_target_weights("CT", closes, early_day)
    assert w_early == pytest.approx({"BTC-USD": 1.0, "ETH-USD": 0.0, "CASH": 0.0})

    # Day with >= 200 ETH rows: BTC and ETH split 50/50.
    late_day = btc.index[370]
    w_late = ct.crypto_target_weights("CT", closes, late_day)
    assert w_late == pytest.approx({"BTC-USD": 0.5, "ETH-USD": 0.5, "CASH": 0.0})

    # Simulate across pre-ETH dates where ETH is absent from the trade table.
    sig_days = ct.month_end_days(btc.index)[:-1]
    targets = ct.crypto_target_table("CT", closes, sig_days)
    trade = _trade_from_closes({"BTC-USD": btc, "ETH-USD": eth})
    sim = ct.simulate_crypto(trade, targets, "2017-08-01", btc.index[-1], cost_bps=0.0)
    assert np.isfinite(sim["equity"].to_numpy()).all()
    assert sim["weights"].loc["2017-08-01":"2017-12-31", "ETH-USD"].eq(0.0).all()
    assert sim["weights"].iloc[-1]["ETH-USD"] > 0.4


def test_ct_binary_trend_above_and_below_sma200():
    # Flat then rising -> above SMA200; flat then falling -> below SMA200.
    up = pd.concat([
        pd.Series(100.0, index=pd.date_range("2020-01-01", periods=200, freq="D")),
        pd.Series(120.0, index=pd.date_range("2020-07-19", periods=10, freq="D")),
    ])
    down = pd.concat([
        pd.Series(100.0, index=pd.date_range("2020-01-01", periods=200, freq="D")),
        pd.Series(80.0, index=pd.date_range("2020-07-19", periods=10, freq="D")),
    ])
    closes_up = pd.DataFrame({"BTC-USD": up, "ETH-USD": down})
    w = ct.crypto_target_weights("CT", closes_up, up.index[-1])
    assert w == pytest.approx({"BTC-USD": 0.5, "ETH-USD": 0.0, "CASH": 0.5})

    # Exactly equal to SMA200 should stay in cash (strictly greater rule).
    flat = pd.Series(100.0, index=pd.date_range("2020-01-01", periods=210, freq="D"))
    w_flat = ct.crypto_target_weights("CT", pd.DataFrame({"BTC-USD": flat}), flat.index[-1])
    assert w_flat == pytest.approx({"BTC-USD": 0.0, "ETH-USD": 0.0, "CASH": 1.0})


def test_cv_and_cv20_scale_with_sqrt_365_and_never_exceed_slot():
    btc = _noisy_series(300, "2020-01-01", annual_vol=0.80, seed=42, drift=0.005)
    closes = pd.DataFrame({"BTC-USD": btc})
    day = btc.index[-1]
    rets = btc.pct_change().dropna().tail(60)
    expected_vol = float(rets.std(ddof=1) * np.sqrt(365))
    assert float(btc.iloc[-1]) > float(btc.tail(200).mean())

    w_cv = ct.crypto_target_weights("CV", closes, day)
    w_cv20 = ct.crypto_target_weights("CV20", closes, day)
    assert w_cv["BTC-USD"] == pytest.approx(min(1.0, 0.40 / expected_vol))
    assert w_cv20["BTC-USD"] == pytest.approx(min(1.0, 0.20 / expected_vol))
    assert w_cv["BTC-USD"] + w_cv["CASH"] == pytest.approx(1.0)
    assert w_cv20["BTC-USD"] < w_cv["BTC-USD"]

    # Very calm uptrend: capped at slot (1.0), never levered.
    calm = _daily_series(260, "2020-01-01", daily_ret=0.001)
    w_calm = ct.crypto_target_weights("CV20", pd.DataFrame({"BTC-USD": calm}), calm.index[-1])
    assert w_calm == pytest.approx({"BTC-USD": 1.0, "ETH-USD": 0.0, "CASH": 0.0})

    # Downtrend: volatility target still returns 0% weight.
    bear = _daily_series(260, "2020-01-01", daily_ret=-0.002)
    w_bear = ct.crypto_target_weights("CV", pd.DataFrame({"BTC-USD": bear}), bear.index[-1])
    assert w_bear == pytest.approx({"BTC-USD": 0.0, "ETH-USD": 0.0, "CASH": 1.0})


def test_crypto_costs_charge_only_crypto_legs():
    days = pd.date_range("2021-01-01", periods=15, freq="D")
    flat = pd.Series(100.0, index=days)
    trade = _trade_from_closes({"BTC-USD": flat, "ETH-USD": flat})
    targets = pd.DataFrame(
        [
            {"BTC-USD": 0.5, "ETH-USD": 0.0, "CASH": 0.5},  # initial buy: pay on 0.5 only
            {"BTC-USD": 0.2, "ETH-USD": 0.3, "CASH": 0.5},  # |0.2-0.5| + |0.3-0| = 0.6
        ],
        index=[days[0], days[5]],
    )
    sim = ct.simulate_crypto(trade, targets, days[1], days[-1], cost_bps=30.0)
    expected = (1.0 - 0.003 * 0.5) * (1.0 - 0.003 * 0.6)
    assert sim["equity"].iloc[-1] == pytest.approx(expected)
    assert sim["turnover"] == pytest.approx(1.1)

    # Entering 100% cash pays zero fees.
    cash_targets = pd.DataFrame([{"BTC-USD": 0.0, "ETH-USD": 0.0, "CASH": 1.0}], index=[days[0]])
    sim_cash = ct.simulate_crypto(trade, cash_targets, days[1], days[-1], cost_bps=60.0)
    assert sim_cash["equity"].iloc[-1] == pytest.approx(1.0)
    assert sim_cash["turnover"] == pytest.approx(0.0)


def test_signal_trades_next_day_open_and_stress_delays_one_more_day():
    days = pd.date_range("2021-01-30", periods=6, freq="D")  # 2021-01-31 is index 1 (month end)
    btc = pd.Series([100.0, 100.0, 100.0, 110.0, 121.0, 121.0], index=days)
    trade = _trade_from_closes({"BTC-USD": btc, "ETH-USD": btc})
    targets = pd.DataFrame(
        [
            {"BTC-USD": 0.0, "ETH-USD": 0.0, "CASH": 1.0},
            {"BTC-USD": 1.0, "ETH-USD": 0.0, "CASH": 0.0},
        ],
        index=[days[0] - pd.Timedelta(days=1), days[1]],
    )
    # Signal on 2021-01-31 (days[1]).
    # Base trades at days[2] Open (100) -> catches 100->110->121 (+21%).
    base = ct.simulate_crypto(trade, targets, days[0], days[-1], delay=0, cost_bps=0.0)
    assert base["equity"].iloc[-1] == pytest.approx(1.21)
    # Stress trades at days[3] Open (110) -> catches 110->121 (+10%).
    stress = ct.simulate_crypto(trade, targets, days[0], days[-1], delay=1, cost_bps=0.0)
    assert stress["equity"].iloc[-1] == pytest.approx(1.10)


def test_decision_and_exam_gate_boundaries():
    bh = {"cagr_pct": 40.0, "sharpe": 0.70, "max_drawdown_pct": -80.0, "total_return_pct": 500.0}
    v = {"cagr_pct": 12.0, "sharpe": 0.60, "max_drawdown_pct": -35.0, "total_return_pct": 150.0}
    decision = {
        "BH": bh,
        "V": v,
        "CT": {"cagr_pct": 15.0, "sharpe": 0.75, "max_drawdown_pct": -60.0, "total_return_pct": 200.0},
        "CV": {"cagr_pct": 14.9, "sharpe": 0.80, "max_drawdown_pct": -40.0, "total_return_pct": 190.0},
        "CV20": {"cagr_pct": 11.0, "sharpe": 0.80, "max_drawdown_pct": -35.0, "total_return_pct": 130.0},
    }
    subperiods = {
        "2015_2018": {
            "BH": {"sharpe": 0.60, "total_return_pct": 100.0},
            "V": {"sharpe": 0.50, "total_return_pct": 40.0},
            "CT": {"sharpe": 0.60, "total_return_pct": 0.1},
            "CV": {"sharpe": 0.70, "total_return_pct": 50.0},
            "CV20": {"sharpe": 0.80, "total_return_pct": 30.0},
        },
        "2019_2022": {
            "BH": {"sharpe": 0.50, "total_return_pct": 80.0},
            "V": {"sharpe": 0.55, "total_return_pct": 60.0},
            "CT": {"sharpe": 0.65, "total_return_pct": 70.0},
            "CV": {"sharpe": 0.65, "total_return_pct": 60.0},
            "CV20": {"sharpe": 0.49, "total_return_pct": 40.0},  # fails G3 vs BH
        },
    }
    gates = ct.judge_decision(decision, decision, subperiods)
    assert gates["CT"]["passes_decision"] is True
    assert gates["CV"]["G2_beats_v"] is False
    assert gates["CV"]["passes_decision"] is False
    assert gates["CV20"]["G2_beats_v"] is True
    assert gates["CV20"]["G3_both_subperiods"] is False
    assert gates["CV20"]["passes_decision"] is False

    # Exam gates.
    exam = {
        "BH": {"cagr_pct": 30.0, "sharpe": 1.0, "max_drawdown_pct": -30.0},
        "V": {"cagr_pct": 25.0, "sharpe": 1.1, "max_drawdown_pct": -20.0},
        "CT": {"cagr_pct": 9.5, "sharpe": 0.90, "max_drawdown_pct": -30.0},
        "CV20": {"cagr_pct": 9.0, "sharpe": 0.95, "max_drawdown_pct": -26.0},  # >5 pts worse than V
    }
    assert ct.judge_exam(exam, bil_exam_cagr=4.5, rule="CT")["passes_exam"] is True
    assert ct.judge_exam(exam, bil_exam_cagr=4.5, rule="CV20")["E1_drawdown"] is False
    assert ct.judge_exam(exam, bil_exam_cagr=4.5, rule="CV20")["passes_exam"] is False
