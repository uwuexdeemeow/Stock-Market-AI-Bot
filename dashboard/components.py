"""
dashboard/components.py — Reusable UI widgets

PLAIN ENGLISH: These are little Streamlit "widgets" — health-status
chips, account summary cards, equity charts.  Pages compose them
instead of duplicating the same layout code.
"""

# ── Imports ────────────────────────────────────────────────────────────
from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from safe_io import popen_utf8


# ── Color palette (consistent across pages) ────────────────────────────
COLOR_OK = "#4ade80"      # green
COLOR_WARN = "#ffb020"    # amber
COLOR_FAIL = "#ff6b6b"    # red
COLOR_NEUTRAL = "#94a3b8" # slate


def status_chip(label: str, status: str) -> None:
    """Render a status pill: a colored dot plus plain text.

    status: 'ok' | 'warn' | 'fail' | 'unknown'
    """
    st.markdown(
        f"<span class='pill'>{_dot(status)}{escape(label)}</span>",
        unsafe_allow_html=True,
    )


def _dot(status: str) -> str:
    colors = {"ok": COLOR_OK, "warn": COLOR_WARN, "fail": COLOR_FAIL}
    return f"<span class='dot' style='background:{colors.get(status, COLOR_NEUTRAL)}'></span>"


def stat_row(stats: list[tuple[str, str, str]]) -> None:
    """Render cards of (label, value, small note) that wrap on narrow screens."""
    cards = "".join(
        f"<div class='stat'><div class='stat-label'>{escape(label)}</div>"
        f"<div class='stat-value'>{escape(value)}</div>"
        f"<div class='stat-note'>{escape(note) or '&nbsp;'}</div></div>"
        for label, value, note in stats
    )
    st.markdown(f"<div class='stats'>{cards}</div>", unsafe_allow_html=True)


def status_list(rows: list[tuple[str, str, str]], ) -> None:
    """Render (status, name, note) as one line each."""
    body = "".join(
        f"<div class='row'>{_dot(status)}<span class='row-name'>{escape(name)}</span>"
        f"<span class='row-note'>{escape(note)}</span></div>"
        for status, name, note in rows
    )
    st.markdown(f"<div class='rows'>{body}</div>", unsafe_allow_html=True)


def account_block(total: str, today: str, rest: str, states: list[tuple[str, str]]) -> None:
    """The account value, large, with its figures and any state flags under it."""
    flags = "".join(f"<span>{_dot(s)}{escape(text)}</span>" for s, text in states)
    st.markdown(
        f"<div class='account'><b>{escape(total)}</b>{escape(today)} <i>{escape(rest)}</i>"
        f"<div class='states'>{flags}</div></div>",
        unsafe_allow_html=True,
    )


def target_mix(qqq: float, bil: float) -> None:
    """Rule V's two funds: the shares, then one bar."""
    st.markdown(
        f"<div class='label'>QQQ / BIL</div>"
        f"<div class='big'>{qqq * 100:.1f} / {bil * 100:.1f}</div>"
        f"<div class='mix'><span style='flex:{qqq};background:#6c6cff'></span>"
        f"<span style='flex:{bil};background:#3a3c4a'></span></div>",
        unsafe_allow_html=True,
    )


def big_figure(label: str, value: str, note: str) -> None:
    st.markdown(f"<div class='label'>{escape(label)}</div><div class='big'>{escape(value)}</div>"
                f"<div class='small'>{escape(note)}</div>", unsafe_allow_html=True)


def progress_cells(label: str, done: int, total: int) -> None:
    cells = "".join(f"<span class='{'on' if i < done else ''}'></span>" for i in range(total))
    st.markdown(f"<div class='label'>{escape(label)}</div><div class='cells'>{cells}</div>",
                unsafe_allow_html=True)


def plain(text: object) -> str:
    """Turn code-like words such as broker_status_missing into plain ones."""
    return str(text).replace("=false", ": no").replace("_", " ")


def friendly_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Turn file column names such as limit_price into 'Limit price'."""
    return df.rename(columns=lambda c: str(c).replace("_", " ").capitalize())


def as_of(generated_at: object) -> str:
    """"as of 1 Dec 15:01", so old figures are not mistaken for current ones."""
    if not generated_at:
        return "date unknown"
    try:
        when = datetime.fromisoformat(str(generated_at).replace("Z", ""))
    except ValueError:
        return f"as of {generated_at}"
    return f"as of {when.day} {when:%b %H:%M}"


def account_summary_card(summary: dict) -> None:
    """Render the top-of-page account summary (equity, cash, drawdown).

    summary is the dict returned by data.compute_account_summary().  With no
    equity on file the cards show a dash, never a made-up $0.00.
    """
    equity = summary.get("equity", 0) or 0
    gen = summary.get("generated_at", "")
    age = ""
    if gen:
        try:
            gen_dt = datetime.fromisoformat(gen.replace("Z", ""))
            age = f"as of {gen_dt:%d %b %H:%M}"
        except Exception:
            age = str(gen)
    if equity <= 0:
        stat_row([(label, "—", "no account data yet")
                  for label in ("Account value", "Cash", "Below peak", "Positions")])
        return
    cash = summary.get("cash", 0)
    change = summary.get("change_pct_today", 0)
    stat_row([
        ("Account value", f"${equity:,.2f}", f"{change:+.2f}% day change" if change else age),
        ("Cash", f"${cash:,.2f}", f"{cash / equity * 100:.1f}% of account"),
        ("Below peak", f"{summary.get('current_drawdown_pct', 0):.2f}%",
         f"peak ${summary.get('peak_equity', 0):,.2f}"),
        ("Positions", str(summary.get("position_count", 0)), age),
    ])


def equity_curve_chart(equity_df: pd.DataFrame, qqq_df: Optional[pd.DataFrame] = None) -> go.Figure:
    """Return a plotly equity-curve figure with optional QQQ benchmark overlay.

    equity_df: must have 'date' and 'equity' columns.
    qqq_df: optional, with 'date' and 'qqq_close' columns.  If provided, we
            normalize QQQ to the same starting equity for an apples-to-apples comparison.
    """
    fig = go.Figure()

    if not equity_df.empty and "equity" in equity_df.columns:
        fig.add_trace(go.Scatter(
            x=equity_df["date"],
            y=equity_df["equity"],
            name="Account",
            mode="lines",
            line=dict(color="#6c6cff", width=2.5),
            fill="tozeroy",
            fillcolor="rgba(108,108,255,0.13)",
        ))

        # Benchmark overlay (only if both have data)
        # A comparison line that stops weeks early would mislead, so old prices
        # are left out instead.
        if (qqq_df is not None and not qqq_df.empty and "qqq_close" in qqq_df.columns
                and pd.to_datetime(equity_df["date"]).max() - pd.to_datetime(qqq_df["date"]).max()
                <= pd.Timedelta(days=7)):
            # Normalize QQQ to start at the strategy's starting equity
            start_equity = float(equity_df["equity"].iloc[0])
            qqq_aligned = qqq_df.copy()
            qqq_start = float(qqq_aligned["qqq_close"].iloc[0])
            qqq_aligned["qqq_normalized"] = qqq_aligned["qqq_close"] / qqq_start * start_equity
            fig.add_trace(go.Scatter(
                x=qqq_aligned["date"],
                y=qqq_aligned["qqq_normalized"],
                name="QQQ from the same start",
                mode="lines",
                line=dict(color="#94a3b8", width=1.5, dash="dash"),
            ))

    if not equity_df.empty and "equity" in equity_df.columns:
        # The fill reaches down to zero, so keep the axis on the account's range.
        low, high = float(equity_df["equity"].min()), float(equity_df["equity"].max())
        pad = (high - low) * 0.12 or high * 0.02
        fig.update_yaxes(range=[low - pad, high + pad])

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_title=None,
        yaxis_tickprefix="$",
        hovermode="x unified",
        height=400,
        margin=dict(l=40, r=20, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def drawdown_chart(equity_df: pd.DataFrame) -> go.Figure:
    """Return a plotly drawdown chart (underwater chart)."""
    fig = go.Figure()

    if not equity_df.empty and "equity" in equity_df.columns:
        df = equity_df.copy()
        df["peak"] = df["equity"].cummax()
        df["drawdown_pct"] = (df["equity"] / df["peak"] - 1) * 100

        fig.add_trace(go.Scatter(
            x=df["date"],
            y=df["drawdown_pct"],
            name="Drawdown",
            mode="lines",
            fill="tozeroy",
            line=dict(color="#ef4444", width=1.5),
            fillcolor="rgba(239,68,68,0.2)",
        ))

    fig.update_layout(
        title="Drawdown from Peak",
        xaxis_title="Date",
        yaxis_title="% from peak",
        height=300,
        margin=dict(l=40, r=20, t=40, b=40),
    )
    return fig


def freshness_badge(age_minutes: Optional[float]) -> None:
    """Show a small freshness indicator for the page top-right."""
    if age_minutes is None:
        status_chip("data missing", "fail")
    elif age_minutes < 30:
        status_chip(f"fresh ({age_minutes:.0f}m)", "ok")
    elif age_minutes < 24 * 60:
        status_chip(f"stale ({age_minutes:.0f}m)", "warn")
    else:
        hours = age_minutes / 60
        status_chip(f"old ({hours:.1f}h)", "fail")


def broker_truth_panel(payload: dict, table: pd.DataFrame) -> None:
    """Render the broker-truth operations panel.

    PLAIN ENGLISH: This turns broker_truth.py output into a small dashboard
    panel: status first, then the ticker rows that need attention.
    """
    payload = payload or {}
    summary = payload.get("summary") or {}
    status = str(payload.get("status") or "missing").lower()
    score = payload.get("score")
    if status == "pass":
        chip_status = "ok"
    elif status == "warning":
        chip_status = "warn"
    elif status == "fail":
        chip_status = "fail"
    else:
        chip_status = "unknown"

    st.markdown("##### Broker check")
    if status == "missing":
        st.caption("No broker report yet. Run `python broker_truth.py`.")
        return
    status_chip(status.capitalize(), chip_status)
    stat_row([
        ("Score", "n/a" if score is None else f"{float(score):.1f}", ""),
        ("Fails", str(int(summary.get("fail_count") or 0)), ""),
        ("Warnings", str(int(summary.get("warning_count") or 0)), ""),
        ("Open orders", str(summary.get("live_open_orders_count", 0)),
         "live" if summary.get("live_open_orders_available") else "live check unavailable"),
    ])

    if summary.get("latest_log_date"):
        st.caption(f"Latest paper-log date: {summary.get('latest_log_date')}")

    global_issues = payload.get("global_issues") or []
    if global_issues:
        issue_text = "; ".join(
            plain(item.get("issue", ""))
            for item in global_issues[:4]
            if isinstance(item, dict)
        )
        if issue_text:
            st.caption(f"Global issues: {issue_text}")

    if table.empty:
        st.info("Broker truth table missing. Run `python broker_truth.py`.")
        return

    issue_table = table.copy()
    if "issue_severity" in issue_table.columns:
        severity = issue_table["issue_severity"].astype(str).str.lower().str.strip()
        issue_table = issue_table[severity.isin({"fail", "warning"})]
    else:
        issue_table = pd.DataFrame()

    if issue_table.empty:
        st.caption("No ticker-level broker truth issues.")
        return

    severity_order = {"fail": 0, "warning": 1}
    issue_table["_rank"] = (
        issue_table["issue_severity"].astype(str).str.lower().map(severity_order).fillna(2)
    )
    issue_table = issue_table.sort_values(["_rank", "ticker"]).drop(columns=["_rank"])
    display_cols = [
        col
        for col in [
            "ticker",
            "issue_severity",
            "target_weight",
            "broker_weight",
            "broker_qty",
            "open_sell_qty",
            "trailing_stop_qty",
            "issues",
        ]
        if col in issue_table.columns
    ]
    shown = issue_table[display_cols].head(10).copy()
    if "issues" in shown.columns:
        shown["issues"] = shown["issues"].map(plain)
    st.dataframe(
        friendly_columns(shown),
        hide_index=True,
        use_container_width=True,
    )


def action_checklist_panel(actions: pd.DataFrame) -> None:
    """Render what needs doing, most urgent first."""
    st.markdown("##### To do")
    if actions is None or actions.empty:
        status_chip("Nothing needs doing", "ok")
        return

    rows = actions.to_dict("records")
    status_list([
        (str(r.get("severity", "warn")).lower(), str(r.get("action", "")), plain(r.get("why", "")))
        for r in rows
    ])
    with st.expander("Commands to run"):
        for r in rows:
            if r.get("command"):
                st.caption(str(r.get("action", "")))
                st.code(str(r["command"]), language="bash")


def apply_page_style() -> None:
    """Inject the shared CSS used on every page.

    The look: near-black ground, a blue bar across the top, large thin figures
    and hairlines instead of boxes.
    """
    st.markdown(
        """
        <style>
          :root { --line: #23242e; --blue: #2b2bf5; --accent: #6c6cff; }
          header[data-testid="stHeader"] { display: none; }
          .block-container { max-width: 1360px; padding: 0 3rem 2rem !important;
                             font-variant-numeric: tabular-nums; }
          h1 { font-size: 1.7rem !important; font-weight: 600 !important; }
          h2, h3, h4, h5 { font-size: 1rem !important; font-weight: 600 !important; }
          hr { display: none !important; }
          h1, .account b, .stat-value, .big, [data-testid="stMetricValue"] {
              font-family: "Bahnschrift", "DIN Alternate", "Segoe UI", sans-serif !important; }
          ::selection { background: rgba(108,108,255,.4); }
          a:focus-visible, button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

          /* Top bar: the page links, on a blue band that spans the window. */
          .st-key-topbar { background: var(--blue); box-sizing: border-box; width: 100vw !important;
              max-width: 100vw !important; margin: -1rem 0 .5rem calc(50% - 50vw);
              padding: .45rem max(1.5rem, calc(50vw - 640px)); }
          .st-key-topbar [data-testid="stColumn"] { flex: 0 0 auto !important;
              width: auto !important; min-width: 0 !important; }
          .st-key-topbar [data-testid="stColumn"]:last-child { margin-left: auto; }
          /* Links to detail pages read as links. */
          [data-testid="stMain"] [data-testid="stPageLink"] a { padding-left: 0; }
          [data-testid="stMain"] [data-testid="stPageLink"] p { color: #9d9dff; }
          .st-key-topbar a, .st-key-topbar a * { color: #fff !important; }
          .st-key-topbar a { border-radius: 6px; }
          .st-key-topbar a:hover { background: rgba(255,255,255,.16) !important; }
          .st-key-topbar a[aria-current="page"], .st-key-topbar a[disabled] {
              background: rgba(255,255,255,.22) !important; }
          .st-key-topbar button { background: transparent; border-color: rgba(255,255,255,.45);
              color: #fff; }

          /* Figures: a hairline above, no box. */
          [data-testid="stMetric"], .stat { border-top: 1px solid var(--line); padding: .6rem 0; }
          [data-testid="stMetricValue"], .stat-value { font-size: 1.6rem !important;
              font-weight: 400; line-height: 1.35; }
          [data-testid="stMetricLabel"], .stat-label { font-size: .85rem !important; opacity: .75; }
          .stats { display: grid; gap: 2rem; margin-bottom: .75rem;
              grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }
          .stat-note { font-size: .8rem; opacity: .7; }

          .pill { display: inline-flex; align-items: center; gap: .45rem; font-size: .85rem; }
          .dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }
          .row { display: flex; gap: .75rem; align-items: baseline; padding: .45rem 0;
              border-bottom: 1px solid var(--line); }
          .row .dot { align-self: center; }
          .row-name { flex: 0 0 12rem; }
          .row-note { flex: 1; text-align: right; opacity: .75; font-size: .92rem; }

          /* Home page */
          .account b { display: block; font-size: 6rem; font-weight: 300; line-height: 1;
              letter-spacing: -.01em; }
          .account i { font-style: normal; opacity: .7; }
          .account .states { display: flex; gap: 1.25rem; margin-top: .25rem; }
          .account .states span { display: inline-flex; align-items: center; gap: .45rem; }
          .label { font-size: .9rem; opacity: .7; margin-bottom: .35rem; }
          .big { font-size: 2.3rem; font-weight: 300; line-height: 1.15; }
          .small { font-size: .85rem; opacity: .7; }
          .mix, .cells { display: flex; gap: 3px; margin: .5rem 0 .25rem; }
          .mix span { height: 12px; }
          .cells span { flex: 1; height: 22px; background: #23242e; }
          .cells span.on { background: var(--accent); }
        </style>
        """,
        unsafe_allow_html=True,
    )


_PAGES = (
    ("dashboard.py", "Overview"),
    ("pages/1_Performance.py", "Performance"),
    ("pages/2_Signal_and_Orders.py", "Orders"),
    ("pages/3_Forward_Test.py", "Forward test"),
    ("pages/5_System_Health.py", "Health"),
    ("pages/7_Portfolio_Review.py", "Portfolio"),
)


def top_bar() -> None:
    """The bar shown on every page: links to the other pages and Refresh.

    Also applies the shared page CSS so each page picks up the styling
    without each one repeating the markdown block.
    """
    apply_page_style()
    with st.container(key="topbar"):
        columns = st.columns([1.1] * len(_PAGES) + [1.2], vertical_alignment="center")
        for column, (path, label) in zip(columns, _PAGES):
            try:
                column.page_link(path, label=label)
            except KeyError:
                # A page run on its own (as the tests do) has no other pages to link to.
                column.markdown(label)
        if columns[-1].button("Refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()


def detail_links(links: list[tuple[str, str]]) -> None:
    """A row of links to pages that are not in the top bar."""
    for column, (path, label) in zip(st.columns([1, 1, 3]), links):
        try:
            column.page_link(path, label=label)
        except KeyError:
            column.markdown(label)


def live_fragment_decorator():
    """Return a Streamlit fragment decorator for non-disruptive live tiles.

    PLAIN ENGLISH: A normal Streamlit rerun redraws the entire page, which can
    interrupt filters, forms, and scrolling.  A fragment rerun redraws only the
    small function it wraps.  When auto-refresh is off, the fragment still
    exists but has no timer.
    """
    if not hasattr(st, "fragment"):
        return None
    # Only the account figures rerun on this timer, not the whole page.
    return st.fragment(run_every="30s")


# ── Subprocess runner with live streaming + logging ────────────────────
import subprocess
import sys as _sys
from pathlib import Path as _Path
from datetime import datetime as _datetime


def run_script(cmd: list[str], label: str, *,
               cwd: str | _Path | None = None,
               max_lines_shown: int = 200,
               output_container=None,
               height: int = 400,
               expanded: bool = True,
               wrap_in_expander: bool = True) -> dict:
    """Run a subprocess and stream its output into the Streamlit UI.

    PLAIN ENGLISH: Click a button → this function fires the command,
    captures its output line by line, and shows it live in the page.
    Also tees the full output to logs/dashboard_*.log for later review.

    UI layout (added 2026-05-22 — fixed the "output pushes the entire
    page down" problem):

      - The whole panel is wrapped in `st.expander` so the user can
        collapse it after the run completes (or while it's running)
        without losing the live tail.
      - The streamed text lives in `st.container(height=N, border=True)`
        which gives a FIXED-HEIGHT scrollable box.  Lines beyond N
        pixels of content scroll INSIDE the box instead of pushing the
        rest of the page down — so other dashboard widgets stay in
        place regardless of how chatty the script gets.
      - Pass `output_container` to render the whole panel inside an
        existing layout container (e.g. `col1, col2 = st.columns([1,3])`
        ; `script_button(..., output_container=col2)`).  Defaults to
        the current Streamlit layout root if not provided.

    Other parameters:
        height           : pixel height of the scrollable output box
                           (default 400 — fits a 5-row excerpt + headers
                           on most laptops without dwarfing the page).
        expanded         : whether the expander starts open (default
                           True so the user immediately sees streaming
                           output).
        max_lines_shown  : how many tail-lines to keep in the in-memory
                           buffer that gets re-rendered.  Older lines
                           are still in the log file, just not in the UI.

    Returns a dict with:
        success    : bool
        returncode : int
        log_file   : Path
        line_count : int
    """
    # Where to save the live log file
    log_dir = _Path(cwd or ".") / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = _datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_label = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in label.lower())
    log_file = log_dir / f"dashboard_{stamp}_{safe_label}.log"

    # Choose the layout root.  If the caller passed an `output_container`
    # we render the whole panel inside it (useful for side-by-side
    # layouts where the button lives in a narrow left column and the
    # output occupies a wider right column).  Otherwise default to
    # `st` (the page root).
    layout_root = output_container if output_container is not None else st

    # Pick the outer wrapper.  When the caller is ALREADY inside an
    # `st.expander` (pages/0_Run_Scripts.py wraps each script in its
    # own expander), we can't open another one — Streamlit forbids
    # nested expanders.  Use a plain container in that case; the
    # caller's outer expander handles collapse, this function just
    # owns the bounded-height streaming box.
    if wrap_in_expander:
        wrapper_cm = layout_root.expander(f"▶ {label}", expanded=expanded)
    else:
        wrapper_cm = layout_root.container()

    with wrapper_cm:
        # Command line as a small caption so the user sees what's
        # running without it eating vertical space.
        st.caption(f"`{' '.join(cmd)}`")

        # ── Fixed-height scrollable container ─────────────────────
        # `height=N` clips the visible region; content scrolls INSIDE
        # it.  Without this the streaming output would grow the page
        # by hundreds of pixels per run and push everything else down.
        output_container_inner = st.container(height=height, border=True)
        output_box = output_container_inner.empty()

        # Status message lives OUTSIDE the bounded container so the
        # success/fail verdict stays visible even if the user scrolls
        # the output buffer to the top.
        status_box = st.empty()

        lines: list[str] = []

        # Run the subprocess with line-buffered output
        try:
            proc = popen_utf8(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                cwd=str(cwd) if cwd else None,
                env={**__import__("os").environ, "PYTHONUNBUFFERED": "1"},
            )
        except FileNotFoundError as e:
            status_box.error(f"✗ Command not found: {e}")
            return {"success": False, "returncode": -1, "log_file": log_file, "line_count": 0}

        with open(log_file, "w", encoding="utf-8") as f:
            if proc.stdout is None:
                proc.wait()
            else:
                for raw in iter(proc.stdout.readline, ""):
                    line = raw.rstrip("\n")
                    lines.append(line)
                    f.write(raw)
                    f.flush()
                    # Throttle UI updates — only redraw every 5 lines (or last lines)
                    # to avoid Streamlit slowdown on bursty output.
                    if len(lines) % 5 == 0 or len(line) > 80:
                        output_box.code("\n".join(lines[-max_lines_shown:]), language="text")
                proc.stdout.close()
            rc = proc.wait()

        # Final redraw + verdict
        output_box.code("\n".join(lines[-max_lines_shown:]) or "(no output)", language="text")
        if rc == 0:
            status_box.success(f"✓ **{label}** finished successfully  ·  {len(lines)} lines  ·  log: `{log_file.name}`")
        else:
            status_box.error(f"✗ **{label}** failed with exit code {rc}  ·  log: `{log_file.name}`")

    return {
        "success": rc == 0,
        "returncode": rc,
        "log_file": log_file,
        "line_count": len(lines),
    }


def script_button(label: str, cmd: list[str], *,
                  key: str | None = None,
                  help_text: str | None = None,
                  expected_runtime: str = "fast",
                  destructive: bool = False,
                  output_container=None,
                  output_height: int = 400,
                  output_expanded: bool = True) -> None:
    """Render a button that runs a script when clicked.

    expected_runtime: free-text label ("fast", "1-3 min", "hours") —
        shown as a small caption so the user knows what to expect.
    destructive: if True, the button uses a warning style.  Use for
        submit/order operations that send real orders.
    output_container: optional Streamlit container (st.empty, column,
        etc.) where the streamed output should land.  Default behavior
        renders the output directly below the button.  Pass a column
        when you want a left-controls / right-output layout:
            col_btn, col_out = st.columns([1, 3])
            with col_btn: script_button("Refresh", cmd,
                                        output_container=col_out)
    output_height: pixel height of the bounded scrollable output box
        (forwarded to run_script — default 400).
    output_expanded: whether the output expander starts open
        (forwarded to run_script — default True).
    """
    btn_label = label
    if expected_runtime and expected_runtime != "fast":
        btn_label = f"{label}  ·  ⏱ {expected_runtime}"
    if destructive:
        btn_label = f"⚠️  {btn_label}"

    if st.button(btn_label, key=key, help=help_text, use_container_width=True):
        run_script(
            cmd,
            label,
            cwd=_Path(__file__).resolve().parent.parent,
            output_container=output_container,
            height=output_height,
            expanded=output_expanded,
        )
        # Invalidate cached data after any script run — chances are some
        # signal/log file just changed and the dashboard should reflect it.
        st.cache_data.clear()
