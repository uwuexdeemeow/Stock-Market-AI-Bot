"""
Portfolio Review page — the REAL account's monthly check-up (read only)

PLAIN ENGLISH: "How is my real Interactive Brokers account doing?"  This page
shows the report written by the separate, private portfolio-review project.
It is NOT the paper-trading account shown on the other pages.  Nothing here
can place an order.
"""

from datetime import date

import plotly.express as px
import streamlit as st

from dashboard import portfolio
from dashboard.components import sidebar_refresh


st.set_page_config(page_title="Portfolio Review", page_icon="•", layout="wide")
sidebar_refresh()
st.title("Portfolio Review")
st.caption("REAL Interactive Brokers account · monthly · read only · not the paper account")

root = portfolio.review_root()
months = portfolio.list_months(root)

# Nothing to show yet: explain what to do and stop here.
if not months:
    st.info(
        f"No report found in `{root}`.\n\n"
        "1. Clone the private `portfolio-review` repository next to this project "
        "(or set `PORTFOLIO_REVIEW_DIR`).\n"
        "2. Run its monthly workflow once.\n"
        "3. Run `git pull` inside that folder, then press Refresh."
    )
    st.stop()

month = st.selectbox("Month", months)
snapshot, text = portfolio.load_review(root, month)

# Warn when even the newest report is old.
if portfolio.months_behind(months[0], date.today()) > 0:
    st.warning(f"Newest report is {months[0]}. Run `git pull` in `{root}` or check its workflow.")

if snapshot is None:
    st.warning("The raw numbers file for this month is missing or damaged; showing the report only.")
else:
    value, stocks, cash = st.columns(3)
    value.metric("Account value", f"S${snapshot.get('net_liquidation_sgd', 0):,.0f}")
    stocks.metric("Single stocks", f"{snapshot.get('combined_weight', 0):.1%}")
    cash.metric("Cash", f"S${snapshot.get('cash_sgd', 0):,.0f}")

st.divider()
st.markdown(portfolio.safe_markdown(text))

# ── History: how value, weights and signals changed month to month ──────
st.divider()
st.subheader("History")
history = portfolio.load_history(root)
if len(history["value"]) < 2:
    st.caption("Charts appear after two months of reports.")
else:
    left, right = st.columns(2)
    with left:
        fig = px.line(history["value"], x="month", y="value", markers=True,
                      labels={"value": "Account value (S$)", "month": ""})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(history["weights"], x="month", y="weight", color="ticker",
                     labels={"weight": "Share of account", "month": ""})
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("**Signals by month**")
    st.dataframe(history["signals"], use_container_width=True)
