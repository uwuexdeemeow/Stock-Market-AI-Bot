"""
Guard: rule V's live path must not load core-alpha strategy code.

PLAIN ENGLISH: core-alpha (the old factor stock-picking strategy) is being
retired (Documentation/CORE_ALPHA_RETIREMENT_PLAN.md).  The paper account now
trades rule V, which uses none of it.  Later phases move that code away.  If a
rule V script still imported one of those files, the daily run would crash with
"No module named ...".  This test catches that early.

How it works: start a fresh Python, import every script the rule V daily run
and workflows start, then look at which modules got loaded.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Every script the V-mode daily steps and the V workflows start.
V_PATH_ENTRY_POINTS = [
    "daily_run", "refresh_etf_data", "fill_monitor", "broker_health",
    "alpaca_paper_trading", "v_rule_signal", "regime_monitor",
    "execution_guard", "broker_truth", "paper_health", "execution_scorecard",
    "execution_cost_calibration", "alpaca_paper_gauntlet",
    "paper_validation_epoch", "monitor_heartbeat", "run_evidence",
    "log_cleanup", "forward_test_monitor", "workflow_watchdog",
    "workflow_failure_annotation",
]

# The "core-alpha strategy and research" group from the plan.
CORE_ALPHA_MODULES = {
    "core_satellite_alpha", "core_satellite_calendar_robustness",
    "core_satellite_drawdown_throttle", "core_satellite_execution_stress",
    "core_satellite_nested_walkforward", "core_satellite_survivorship_audit",
    "core_satellite_tqqq", "alpha_factor_backtest", "factor_decay_monitor",
    "factor_data_health", "ranker_utils", "feature_health",
    "feature_quality_diagnostic", "feature_research",
    "cross_sectional_features", "fundamental_features", "intraday_features",
    "options_iv_provider", "pipeline_shared", "sentiment_engine",
    "social_sentiment", "research", "survivorship_audit",
    "universe_membership", "membership_reconciliation", "robustness_review",
    "robustness_scoring", "robustness_snapshot_gate", "research_output_guard",
    "validation_bundle", "validate_fixed_live_config",
    "publish_live_config_from_csv", "walkforward_analyzer",
    "walkforward_selector_diagnostics", "run_walkforward_batched",
    "prepare_colab_walkforward", "refresh_local_research_data",
    "score_predictiveness_audit", "edge_ablation", "edge_evidence",
    "quant_performance_audit", "quant_common", "portfolio_manager",
    "trade_rules", "execution_model", "experiment_ledger", "causal_research",
    "corrected_audit", "corrected_data", "portfolio_ledger",
    "audit_gap_register", "shadow_paper_journal", "fractional_shadow_paper",
    "paper_shadow_compare", "paper_scorecard",
}


def test_v_path_loads_no_core_alpha_module():
    code = (
        "import importlib, json, sys\n"
        f"for name in {V_PATH_ENTRY_POINTS!r}:\n"
        "    importlib.import_module(name)\n"
        "print(json.dumps(sorted({m.split('.')[0] for m in sys.modules})))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    loaded = set(json.loads(done.stdout.strip().splitlines()[-1]))
    assert sorted(loaded & CORE_ALPHA_MODULES) == []
