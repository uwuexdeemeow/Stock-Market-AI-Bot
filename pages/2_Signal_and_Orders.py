"""
Signal & Orders page — what rule V wants to hold, and what was sent

PLAIN ENGLISH: Rule V holds two funds, QQQ and BIL.  Once a month it decides
how much of each from how jumpy QQQ has been.  This page shows that decision,
the last order plan and the recent order log with fill results.
"""

import streamlit as st

from dashboard import data
from dashboard.components import (
    friendly_columns,
    top_bar,
    stat_row,
    status_chip,
)


st.set_page_config(page_title="Signal & Orders", page_icon="•", layout="wide")
top_bar()
st.title("Signal & Orders")

signal = data.load_current_signal()
if signal is None:
    st.warning("No signal file yet. Run `python v_rule_signal.py` to make one.")
    st.stop()

problems = data.signal_problems(signal)
status_chip("Ready to trade" if not problems else "Blocked: " + ", ".join(problems),
            "ok" if not problems else "fail")
st.caption(f"Signal written {str(signal.get('predicted_at', 'n/a')).replace('T', ' ')[:16]}")

if signal.get("paper_signal_type") != "v_rule":
    st.info("This signal file is from the old strategy. Pull the latest results to see rule V.")
else:
    st.markdown("##### Target")
    volatility = signal.get("v_qqq_volatility")
    stat_row([
        ("QQQ", f"{float(signal.get('target_qqq_weight') or 0):.1%}", "Nasdaq 100 fund"),
        ("BIL", f"{float(signal.get('target_bil_weight') or 0):.1%}", "T-bill fund"),
        ("QQQ volatility",
         f"{float(volatility):.1%}" if volatility == volatility and volatility not in (None, "") else "—",
         f"per year, last {int(signal.get('v_vol_sessions') or 63)} days"),
        ("Aimed-for volatility", f"{float(signal.get('v_vol_target') or 0):.0%}", "per year"),
    ])
    st.markdown("##### Calendar")
    stat_row([
        ("Decided on", str(signal.get("v_signal_day") or "—"), "month-end close"),
        ("Next decision", str(signal.get("next_scheduled_rebalance_date") or "—"), "month-end close"),
        ("Prices up to", str(signal.get("latest_factor_date") or "—"), ""),
    ])
    st.caption("Orders go out the trading day after a decision. In between, the account holds.")

# ── Order plan ─────────────────────────────────────────────────────
st.markdown("##### Last order plan")
orders_df = data.load_order_plan()
if orders_df.empty:
    st.info("No order plan yet.")
else:
    # PLAIN ENGLISH: The plan is the target intent before broker/cash guards.
    # The order log below shows what was actually submitted or skipped.
    display = orders_df.copy()
    if "action" not in display.columns and "side" in display.columns:
        display["action"] = display["side"].astype(str).str.upper()
    cols = [
        "ticker",
        "action",
        "side",
        "quantity",
        "current_qty",
        "target_qty",
        "price",
        "limit_price",
        "trade_value",
        "order_value",
    ]
    cols = [c for c in cols if c in display.columns]
    st.dataframe(friendly_columns(display[cols] if cols else display), hide_index=True, use_container_width=True)

# ── Recent Alpaca order log ─────────────────────────────────────
st.markdown("##### Orders sent to Alpaca (last 50)")
orders_log = data.load_alpaca_orders()
if orders_log.empty:
    st.info("No Alpaca order log yet. After the first --submit run, this will populate.")
else:
    display_log = orders_log.copy()
    if "fill_status" not in display_log.columns and "status" in display_log.columns:
        display_log["fill_status"] = display_log["status"]
    interesting_cols = [
        c for c in [
            "submitted_at",
            "ticker",
            "side",
            "quantity",
            "submitted_order_type",
            "limit_price",
            "trade_value",
            "original_quantity_before_cash_clamp",
            "cash_clamped_to_available",
            "cash_clamp_reason",
            "cash_buffer_reserved",
            "cash_available_after_buffer",
            "buying_power_used_for_cash_check",
            "limit_reference",
            "fill_status",
            "filled_qty",
            "filled_avg_price",
        ]
        if c in display_log.columns
    ]
    if not interesting_cols:
        interesting_cols = list(display_log.columns)[:8]
    st.dataframe(friendly_columns(display_log[interesting_cols].head(50)),
                 hide_index=True, use_container_width=True)
