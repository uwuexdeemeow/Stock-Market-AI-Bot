"""
dashboard.py — Stock Bot Dashboard (main entry point)

PLAIN ENGLISH: Run with `streamlit run dashboard.py`.  The home page puts
everything on one screen.  Each box has a link to the page with the detail.
"""

# ── Imports ────────────────────────────────────────────────────────────
from datetime import date

import streamlit as st

from dashboard import data
from dashboard.components import (
    account_block,
    as_of,
    big_figure,
    equity_curve_chart,
    friendly_columns,
    live_fragment_decorator,
    plain,
    progress_cells,
    status_list,
    target_mix,
    top_bar,
)


# ── Page config (always first) ─────────────────────────────────────────
st.set_page_config(page_title="Stock Bot", page_icon="•", layout="wide")
top_bar()

signal = data.load_current_signal() or {}


# ── Top row: account, target, next decision, forward test ─────────────
def _render_account() -> None:
    """Reruns on its own timer so the figures stay live."""
    s = data.compute_account_summary()
    equity = s.get("equity", 0) or 0
    ready = data.signal_trade_gate_state(data.load_current_signal() or {})["trade_ready"]
    run = data.load_latest_daily_run() or {}
    total, passed = run.get("steps_total", 0), run.get("steps_ok", 0)
    bad = [plain(r.get("name", "")) for r in run.get("results", []) or []
           if str(r.get("status", "")).lower() not in {"ok", "pass", "success", "skipped"}]
    # One verdict: the worst thing first, with where to look.
    states = []
    if not ready:
        states.append(("fail", "Orders blocked: see Signal and orders"))
    if total and passed < total:
        states.append(("fail", f"Last run failed at {', '.join(bad) or 'a step'}: see Health"))
    if not states:
        states.append(("ok", "Signal ready and last run passed"))
    states.append(("unknown", as_of(s.get("generated_at"))))
    if equity <= 0:
        account_block("—", "No account data yet.", "", states)
        return
    account_block(
        f"${equity:,.0f}",
        f"{s.get('change_pct_today', 0):+.2f}% day change",
        f"/ {abs(s.get('current_drawdown_pct', 0)):.2f}% below peak / cash ${s.get('cash', 0):,.0f}",
        states,
    )


account, target, decision, forward = st.columns([2.6, 1.3, 1, 1.5], gap="large",
                                                vertical_alignment="bottom")
with account:
    _live = live_fragment_decorator()
    (_live(_render_account) if _live else _render_account)()
with target:
    if signal.get("paper_signal_type") == "v_rule":
        target_mix(float(signal.get("target_qqq_weight") or 0),
                   float(signal.get("target_bil_weight") or 0))
    else:
        big_figure("QQQ / BIL", "—", "no rule V signal yet")
    st.page_link("pages/2_Signal_and_Orders.py", label="Signal and orders")
with decision:
    next_day = str(signal.get("next_scheduled_rebalance_date") or "")
    try:
        day = date.fromisoformat(next_day)
        left = (day - date.today()).days
        big_figure("Next decision", f"{day.day} {day:%b}",
                   f"in {left} days" if left > 0 else "due now or passed")
    except ValueError:
        big_figure("Next decision", "—", "")
with forward:
    done = len(data.v_rebalance_days())
    progress_cells(f"Forward test, {done} of {data.FV_CHECKPOINT}", done, data.FV_CHECKPOINT)
    st.page_link("pages/3_Forward_Test.py", label="Is the rule working?")


# ── Middle: the account over time ─────────────────────────────────────
equity_df = data.load_alpaca_equity_history()
if equity_df.empty:
    st.caption("No equity history yet.")
else:
    figure = equity_curve_chart(equity_df.tail(90), data.load_etf_data("QQQ", days=90))
    figure.update_layout(height=290, margin=dict(l=0, r=0, t=10, b=0),
                         showlegend=len(figure.data) > 1)
    st.plotly_chart(figure, use_container_width=True, config={"displayModeBar": False})
st.page_link("pages/1_Performance.py", label="Performance over any period")


# ── Bottom: last orders and checks ────────────────────────────────────
orders_side, checks_side = st.columns(2, gap="large")

with orders_side:
    log = data.load_alpaca_orders()
    columns = [c for c in ("ticker", "side", "quantity", "limit_price", "fill_status") if c in log.columns]
    if log.empty or not columns:
        st.markdown("##### Last orders")
        st.caption("No orders yet.")
    else:
        title = "Last orders"
        if "submitted_at" in log.columns:
            day = log["submitted_at"].astype(str).str[:10]
            log = log[day == day.max()]
            title = f"Last orders, {day.max()}"
        st.markdown(f"##### {title}")
        shown = log[columns].head(4).replace({"fill_status": {"new": "still open"}})
        st.dataframe(friendly_columns(shown), hide_index=True, use_container_width=True)
    st.page_link("pages/2_Signal_and_Orders.py", label="All orders")

with checks_side:
    st.markdown("##### Checks")
    actions = data.build_action_checklist()
    if actions.empty:
        status_list([("ok", "All clear", "nothing needs doing")])
    else:
        status_list([(str(r["severity"]), str(r["area"]),
                      plain(r["why"]) + (f". Next: {r['action']}" if n == 0 else ""))
                     for n, r in enumerate(actions.head(4).to_dict("records"))])
    st.page_link("pages/5_System_Health.py",
                 label=f"System health ({len(actions)} to check)" if len(actions) > 4 else "System health")
