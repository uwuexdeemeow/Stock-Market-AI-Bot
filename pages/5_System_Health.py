"""
System Health page — pipeline status, broker connectivity, data freshness

PLAIN ENGLISH: "Is the infrastructure working?"  This page tells you
whether the daily run succeeded, whether Alpaca is reachable, whether
data files are fresh, and whether the drift detector is happy.
"""

import streamlit as st
import pandas as pd
from datetime import datetime

from dashboard import data
from dashboard.components import detail_links, friendly_columns, plain, stat_row, status_chip, top_bar
from v_rule_helper import VOL_SESSIONS, VOL_TARGET


st.set_page_config(page_title="System Health", page_icon="•", layout="wide")
top_bar()
st.title("System Health")
detail_links([("pages/0_Run_Scripts.py", "Run scripts"),
              ("pages/6_GitHub_Actions.py", "GitHub workflow runs")])

# ── 1. Latest daily run ──────────────────────────────────────────
st.markdown("### Latest daily pipeline run")
last_run = data.load_latest_daily_run()
if last_run is None:
    st.error("No daily_run log found. The pipeline hasn't executed yet.")
else:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        ts = last_run.get("timestamp", "")
        st.metric("Timestamp", ts.split("T")[0] if "T" in ts else ts)
    with c2:
        total = last_run.get("steps_total", 0)
        passed = last_run.get("steps_ok", 0)
        ratio = passed / total if total else 0
        status = "ok" if total and passed == total else "warn" if ratio >= 0.6 and not last_run.get("steps_failed") else "fail"
        status_chip(f"{passed}/{total} steps", status)
    with c3:
        elapsed = last_run.get("total_elapsed_seconds", 0)
        st.metric("Elapsed", f"{elapsed:.0f}s")
    with c4:
        failed = last_run.get("steps_failed", 0) or sum(
            1 for s in (last_run.get("results", []) or [])
            if s.get("status") not in ("ok", "skipped")
        )
        st.metric("Failed steps", failed)

    # Per-step list
    results = [{**r, "name": plain(r.get("name", ""))} for r in last_run.get("results", []) or []]
    if results:
        st.markdown("**Steps:**")
        steps_df = pd.DataFrame(results)
        if "status" in steps_df.columns:
            # Tag with icons
            steps_df["status_icon"] = steps_df["status"].map({
                "ok": "✅", "failed": "❌", "skipped": "⏭", "blocked": "🚫", "timeout": "⏱"
            }).fillna("❔")
        show_cols = [c for c in ["status_icon", "name", "status", "elapsed", "error"] if c in steps_df.columns]
        st.dataframe(friendly_columns((steps_df[show_cols] if show_cols else steps_df)
                                      .rename(columns={"status_icon": " ", "elapsed": "seconds"})),
                     hide_index=True, use_container_width=True)

# ── 2. Broker connectivity ───────────────────────────────────────
st.markdown("### Broker connectivity")
broker = data.load_broker_health()
if broker is None:
    st.info("No broker health snapshot. The broker_health step hasn't run.")
else:
    brokers = broker.get("brokers", broker)  # support both flat + nested
    cols = st.columns(len(brokers)) if isinstance(brokers, dict) and brokers else None
    if isinstance(brokers, dict) and cols:
        for i, (name, info) in enumerate(brokers.items()):
            if not isinstance(info, dict):
                continue
            with cols[i]:
                healthy = info.get("healthy", info.get("connected", False))
                status_chip(name, "ok" if healthy else "fail")
                if "latency_ms" in info:
                    st.caption(f"Latency: {info['latency_ms']}ms")
                if "equity" in info:
                    st.caption(f"Equity: ${float(info['equity']):,.2f}")
    else:
        st.json(broker)

# ── 3. Execution and account-alignment evidence ─────────────────
st.markdown("### Execution and alignment evidence")
execution_state = data.execution_evidence_state(data.load_execution_scorecard())
alignment_state = data.account_alignment_evidence_state(data.load_health_report())
e1, e2 = st.columns(2)
with e1:
    status_chip(execution_state["label"], execution_state["chip_status"])
    st.caption(plain(execution_state["reason"]))
with e2:
    status_chip(alignment_state["label"], alignment_state["chip_status"])
    st.caption(plain(alignment_state["reason"]))

st.caption(
    "Measured failure means complete evidence failed. Insufficient evidence is still collecting. "
    "Stale evidence is old. Operational failure means the report is missing or broken."
)

# ── 4. Data freshness ──────────────────────────────────────────
st.markdown("### Data file freshness")
st.dataframe(data.file_status_table(), use_container_width=True, hide_index=True)

# ── 5. The rule being traded ───────────────────────────────────
st.markdown("### Strategy")
stat_row([
    ("Rule", "V", "QQQ and BIL, decided monthly"),
    ("Aimed-for volatility", f"{VOL_TARGET:.0%}", "per year"),
    ("Look-back", f"{VOL_SESSIONS} days", "of QQQ returns"),
])
st.caption("Fixed for the forward test: see Documentation/V_RULE_FORWARD_TEST.md.")
