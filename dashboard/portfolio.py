"""
dashboard/portfolio.py — read the private portfolio review reports

PLAIN ENGLISH: The monthly review of the REAL Interactive Brokers account
lives in a separate, private folder.  This helper only READS the report
files from that folder so the dashboard can show them.  It never writes,
never uses the internet and never trades.  No report data is copied into
this (public) project.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path

BOT_ROOT = Path(__file__).resolve().parents[1]
# Where the private review folder is expected: next to the bot's folder.
DEFAULT_REVIEW_DIR = BOT_ROOT.parent / "portfolio-review"
# Month files are named like 2026-12.md
MONTH_NAME = re.compile(r"^\d{4}-\d{2}$")


def review_root(environ=None) -> Path:
    """Return the private folder; PORTFOLIO_REVIEW_DIR overrides the default."""
    environ = os.environ if environ is None else environ
    custom = environ.get("PORTFOLIO_REVIEW_DIR")
    return Path(custom) if custom else DEFAULT_REVIEW_DIR


def _reports(root: Path) -> Path:
    return root / "reports" / "portfolio"


def list_months(root: Path) -> list[str]:
    """Months that have a report, newest first.  Empty if the folder is missing."""
    names = [path.stem for path in _reports(root).glob("*.md") if MONTH_NAME.match(path.stem)]
    return sorted(names, reverse=True)


def load_review(root: Path, month: str) -> tuple[dict | None, str]:
    """Return (raw numbers or None if unreadable, report text)."""
    text = (_reports(root) / f"{month}.md").read_text(encoding="utf-8")
    try:
        data_file = _reports(root) / "data" / f"{month}.json"
        snapshot = json.loads(data_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        snapshot = None
    return snapshot, text


def safe_markdown(text: str) -> str:
    """Stop Streamlit reading two "$" signs as a maths formula."""
    return text.replace("$", "\\$")


def months_behind(month: str, today: date) -> int:
    """How many calendar months old a report is (0 = this month's)."""
    year, number = (int(part) for part in month.split("-"))
    return (today.year - year) * 12 + today.month - number
