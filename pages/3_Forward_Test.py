"""
Forward Test page — is rule V passing its pre-written test?

PLAIN ENGLISH: Before the first rule V trade, the pass conditions were written
down.  This page shows how far the test has got, those conditions, and the
monthly log, all read from Documentation/V_RULE_FORWARD_TEST.md.
"""

import streamlit as st

from dashboard import data
from dashboard.components import top_bar, stat_row


st.set_page_config(page_title="Forward Test", page_icon="•", layout="wide")
top_bar()
st.title("Forward Test")

days = data.v_rebalance_days()
st.progress(min(len(days) / data.FV_CHECKPOINT, 1.0),
            text=f"{len(days)} of {data.FV_CHECKPOINT} rebalances")
st.caption(("Orders sent on " + ", ".join(days) + ". " if days else "")
           + "The rule is judged only at the checkpoint.")

st.markdown("##### What it needs to pass")
stat_row([
    ("Worst fall", "No worse than QQQ", "over the same days"),
    ("Sharpe", "QQQ − 0.20 or better", "return for the risk taken"),
    ("Trading cost", "20 bps or less", "average per rebalance"),
])

st.markdown("##### Monthly log")
log = data.load_forward_test_log()
if log.empty:
    st.caption("No monthly rows yet.")
else:
    st.dataframe(log, hide_index=True, use_container_width=True)
st.caption("A new row is added on the 3rd of each month. Full rules: Documentation/V_RULE_FORWARD_TEST.md.")
