# dashboard.py - Project Dashboard

## What this script does

`dashboard.py` opens the beginner-friendly Streamlit dashboard. It summarizes
the active Alpaca paper account, strategy state, workflow health and execution
quality.

The home page fits everything on one screen: the account value, rule V's target,
the next decision date, forward-test progress, the 90-day chart, the last orders
and the checks. A bar across the top links to the detail pages, and Refresh
rereads the files. Run Scripts and GitHub Actions are reached from System Health.
Scripts that can send paper orders need a tick before they run. Performance leaves
out a fund whose saved prices do not cover the period. The account figures also refresh by themselves every 30
seconds. It uses a dark theme only (`.streamlit/config.toml`).

The dashboard shows only what the paper account runs today. The retired
core-alpha views (walkforward, features, shadow accounts) were removed, and the
Run Scripts page no longer lists core-alpha scripts.

A **Portfolio Review** page shows the monthly report on the real IBKR account,
read from the separate private `portfolio-review` folder. See
`doc_dashboard_portfolio.md`.

## How to run it

```bash
streamlit run dashboard.py
```

Open the local address printed in the terminal, normally
`http://localhost:8501`.

## Key concepts

**Dashboard:** A visual summary of project evidence files.

**Paper account:** Alpaca's simulated brokerage account.

**Freshness:** How recently evidence was updated versus its normal schedule.

