"""Tests for the dashboard's read-only Portfolio Review page (made-up data)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from dashboard import portfolio

ROOT = Path(__file__).resolve().parents[1]


def _review(folder: Path, month: str, value: float = 1000.0, snapshot: str | None = None):
    """Write one made-up month the way the private review repo does."""
    reports = folder / "reports" / "portfolio"
    (reports / "data").mkdir(parents=True, exist_ok=True)
    (reports / f"{month}.md").write_text(f"# Portfolio review {month}\n\nS$200 and S$50", encoding="utf-8")
    text = snapshot if snapshot is not None else json.dumps(
        {"month": month, "net_liquidation_sgd": value, "cash_sgd": 10.0, "combined_weight": 0.08})
    (reports / "data" / f"{month}.json").write_text(text, encoding="utf-8")


def test_default_folder_sits_next_to_the_bot_folder():
    assert portfolio.review_root({}) == ROOT.parent / "portfolio-review"


def test_folder_can_be_set_with_an_environment_variable(tmp_path):
    assert portfolio.review_root({"PORTFOLIO_REVIEW_DIR": str(tmp_path)}) == tmp_path


def test_months_are_listed_newest_first(tmp_path):
    for month in ("2026-11", "2027-01", "2026-12"):
        _review(tmp_path, month)
    assert portfolio.list_months(tmp_path) == ["2027-01", "2026-12", "2026-11"]


def test_missing_folder_gives_no_months(tmp_path):
    assert portfolio.list_months(tmp_path / "nowhere") == []


def test_review_is_loaded(tmp_path):
    _review(tmp_path, "2026-12", value=1234.0)
    snapshot, text = portfolio.load_review(tmp_path, "2026-12")
    assert snapshot["net_liquidation_sgd"] == 1234.0
    assert "Portfolio review 2026-12" in text


def test_damaged_snapshot_still_shows_the_report(tmp_path):
    _review(tmp_path, "2026-12", snapshot="{not json")
    snapshot, text = portfolio.load_review(tmp_path, "2026-12")
    assert snapshot is None and "2026-12" in text


def test_dollar_signs_are_not_read_as_maths():
    assert portfolio.safe_markdown("S$200 and S$50") == "S\\$200 and S\\$50"


@pytest.mark.parametrize("month, behind", [("2026-12", 0), ("2026-11", 1), ("2025-12", 12)])
def test_age_in_months(month, behind):
    assert portfolio.months_behind(month, date(2026, 12, 15)) == behind


def _history_snapshot(month, value, nvda, signal):
    return json.dumps({"month": month, "net_liquidation_sgd": value, "holdings": [
        {"ticker": "NVDA", "weight": nvda, "signal": signal, "value_sgd": value * nvda},
        {"ticker": "SPYL", "weight": 1 - nvda, "signal": "CORE", "value_sgd": value * (1 - nvda)}]})


def test_history_collects_value_weights_and_signals(tmp_path):
    _review(tmp_path, "2026-11", snapshot=_history_snapshot("2026-11", 1000, 0.25, "TRIM / STOP ADDING"))
    _review(tmp_path, "2026-12", snapshot=_history_snapshot("2026-12", 1200, 0.20, "HOLD"))
    _review(tmp_path, "2027-01", snapshot="{broken")           # damaged month is skipped
    history = portfolio.load_history(tmp_path)
    assert list(history["value"]["month"]) == ["2026-11", "2026-12"]
    assert list(history["value"]["value"]) == [1000, 1200]
    weights = history["weights"]
    assert weights[(weights.month == "2026-12") & (weights.ticker == "NVDA")].weight.iloc[0] == 0.20
    assert history["signals"].loc["NVDA", "2026-11"] == "TRIM / STOP ADDING"
    assert history["signals"].loc["SPYL", "2026-12"] == "CORE"


def test_history_is_empty_without_reports(tmp_path):
    history = portfolio.load_history(tmp_path / "nowhere")
    assert history["value"].empty and history["weights"].empty and history["signals"].empty


def test_page_draws_charts_once_there_are_two_months(tmp_path, monkeypatch):
    _review(tmp_path, "2026-11", snapshot=_history_snapshot("2026-11", 1000, 0.25, "HOLD"))
    _review(tmp_path, "2026-12", snapshot=_history_snapshot("2026-12", 1200, 0.20, "HOLD"))
    page = _run_page(monkeypatch, tmp_path)
    assert not page.exception
    assert any("History" in h.value for h in page.subheader)
    assert len(page.dataframe) == 1                    # the signals table
    assert "two months" not in " ".join(c.value for c in page.caption)


def test_page_with_one_month_explains_charts_need_two(tmp_path, monkeypatch):
    _review(tmp_path, "2026-12", snapshot=_history_snapshot("2026-12", 1200, 0.20, "HOLD"))
    page = _run_page(monkeypatch, tmp_path)
    assert not page.exception
    assert any("two months" in c.value for c in page.caption)


def test_helper_cannot_trade():
    text = (ROOT / "dashboard" / "portfolio.py").read_text(encoding="utf-8").lower()
    for word in ("alpaca", "ibapi", "ib_insync", "requests", "subprocess"):
        assert f"import {word}" not in text and f"from {word}" not in text


def _run_page(monkeypatch, folder: Path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("PORTFOLIO_REVIEW_DIR", str(folder))
    return AppTest.from_file(str(ROOT / "pages" / "7_Portfolio_Review.py"), default_timeout=60).run()


def test_page_shows_latest_review(tmp_path, monkeypatch):
    _review(tmp_path, "2026-12", value=1234.0)
    page = _run_page(monkeypatch, tmp_path)
    assert not page.exception
    assert any("S$1,234" == m.value for m in page.metric)
    assert any("Portfolio review 2026-12" in m.value for m in page.markdown)


def test_page_without_the_private_folder_shows_nothing_but_help(tmp_path, monkeypatch):
    page = _run_page(monkeypatch, tmp_path / "nowhere")
    assert not page.exception
    assert page.info and not page.metric
