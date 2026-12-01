# dashboard/portfolio.py and the Portfolio Review page

## What it does

Shows the monthly review of the **real** Interactive Brokers account inside the
dashboard. The review itself is made by a separate **private** project,
`portfolio-review`. This side only reads its report files. It never trades,
never uses the internet and copies no account data into this public project.

## How to run it

1. Put the private repository next to this project (for example
   `D:\portfolio-review`), or set `PORTFOLIO_REVIEW_DIR` to its folder.
2. Get the newest report: run `git pull` inside that folder.
3. In this project: `streamlit run dashboard.py`
4. Open **Portfolio Review** in the sidebar.

**Input:** `reports/portfolio/YYYY-MM.md` and `data/YYYY-MM.json` in the private
folder. **Output:** the page on your screen. If no report exists, the page says
what to do.

Below the report, a **History** section draws account value, each holding's
share of the account, and a table of signals by month. It needs at least two
months of reports.

**Do not host this dashboard online** while the private folder is on the same
machine: anyone with the link would see your holdings.

## Key terms

- **Read only:** it can look at files but not change them or place orders.
- **Private repository:** a code folder on GitHub that only you can see.
- **Snapshot:** the month's raw numbers saved as a JSON file.
- **Paper account:** Alpaca's pretend-money account shown on the other pages.
