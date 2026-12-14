"""Regression guard for the performance policy (AGENTS.md, docs/performance_exceptions.md).

Parses the source with `ast` (comments and strings never match):
  * pandas may be imported only by the modules listed in PANDAS_MODULES (the adapter + legacy modules
    with a documented removal condition); a new import elsewhere fails;
  * row-wise iteration / per-row callbacks (iterrows, itertuples, apply, applymap, to_dicts, iter_rows,
    map_elements, map_rows) may not exceed the per-module counts recorded in ROW_ITER_ALLOWED.
Lower a count / drop a module here when the code is migrated; never raise one without an entry in
docs/performance_exceptions.md."""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

# adapter + legacy modules (docs/performance_exceptions.md)
PANDAS_MODULES = {
    "hlhist/pandas_compat.py",
    "hlhist/audit_events.py", "hlhist/candles_check.py", "hlhist/control_backtest.py",
    "hlhist/control_backtest_report.py", "hlhist/extract.py", "hlhist/fees.py", "hlhist/funding.py",
    "hlhist/inventory.py", "hlhist/ohlcv_profile.py", "hlhist/ohlcv_profile_report.py", "hlhist/oracle.py",
    "hlhist/overlap.py", "hlhist/readiness.py", "hlhist/readiness_report.py", "hlhist/report.py",
    "hlhist/tardis.py",
    "trilevel_v1/benchmark.py", "trilevel_v1/costs.py", "trilevel_v1/features.py", "trilevel_v1/sim.py",
}
ROW_ITER = {"iterrows", "itertuples", "apply", "applymap", "to_dicts", "iter_rows", "map_elements", "map_rows"}
# measured 2026-11-04 after the Polars migration of bars / daily profile / control-backtest funding
ROW_ITER_ALLOWED = {
    "hlhist/audit_events.py": 1,          # evidence rows of a handful of minutes (report)
    "hlhist/extract.py": 1,               # inventory rows -> download tasks (network bound)
    "hlhist/oracle.py": 1,                # inventory rows -> download tasks (network bound)
    "hlhist/ohlcv_profile.py": 6,         # figure helpers + small tables (legacy report module)
    "hlhist/ohlcv_profile_report.py": 6,  # markdown rows of small tables
    "hlhist/readiness_report.py": 1,      # markdown rows of a small table
    "trilevel_v1/oracle_family_report.py": 4,  # markdown rows of small audit tables (2026-11-04)
    "trilevel_v1/oracle_epsilon_report.py": 5,  # markdown rows of the small epsilon v2 tables (2026-11-04)
    "trilevel_v1/oracle_action_targets.py": 1,  # <= 36 audit rows of the family stage per config (2026-11-04)
    "trilevel_v1/oracle_targets_report.py": 1,  # one example row per case of the report (2026-11-04)
    # 2026-11-12: name matches that are not row iteration / small report tables (the guard failed at 65a024d)
    "trilevel_v1/students/market_only/campaign.py": 1,    # prep.apply(X, pp): vectorised NumPy scaler, not pandas
    "trilevel_v1/students/market_only/expanding.py": 1,   # prep.apply(X, pp): vectorised NumPy scaler, not pandas
    "trilevel_v1/students/market_only/profile_es.py": 1,  # prep.apply(X, pp): vectorised NumPy scaler, not pandas
    "trilevel_v1/students/market_only/family_refit.py": 1,  # PP.apply(X, pp): vectorised NumPy scaler (since 45e4351)
    "trilevel_v1/students/market_only/family_eval.py": 1,   # PP.apply(X, pp): vectorised NumPy scaler (since 45e4351)
    "trilevel_v1/rl/features.py": 1,   # prep.apply(X, pp): vectorised NumPy scaler of the Student (2026-11-24)
    "trilevel_v1/students/ownstates.py": 1,               # value_counts().to_dicts() of <= 10 groups (summary)
    "trilevel_v1/students/report_own.py": 1,              # markdown rows of a small result table
    # 2026-12-13: checked match by match on main (618c94d line); prep.apply = vectorised NumPy scaler, not pandas
    "trilevel_v1/extopt/meta5.py": 1,          # prep.apply(X, pp)
    "trilevel_v1/extopt/meta5_pnl.py": 1,      # prep.apply(X, pp)
    "trilevel_v1/extopt/meta6.py": 1,          # prep.apply(X, pp)
    "trilevel_v1/extopt/netsearch5.py": 1,     # prep.apply(X, pp)
    "trilevel_v1/nets2/stage2.py": 1,          # prep.apply(X, pp)
    "trilevel_v1/rl/features2.py": 1,          # prep.apply(X, pp)
    "trilevel_v1/rl/ppo_n155.py": 1,           # prep.apply(X, pp)
    "trilevel_v1/rl/t136_ppo.py": 2,           # prep.apply(X, pp)
    "trilevel_v1/rl/weights_export.py": 1,     # prep.apply(X, pp)
    "trilevel_v1/rl/execdepth_report.py": 2,   # markdown rows of small depth tables
    "trilevel_v1/rl/feature_audit.py": 5,      # prep.apply checks + head(<=50) report rows
    "trilevel_v1/rl/feature_audit_figs.py": 1,  # <= a few period rows of a figure
    "trilevel_v1/rl/feature_audit_html.py": 8,  # prep.apply checks + per-feature report rows (354 features)
    "trilevel_v1/rl/meta_reward_v2.py": 2,     # to_dicts of small summary tables
}


def _modules():
    for p in sorted(SRC.rglob("*.py")):
        yield p.relative_to(SRC).as_posix(), ast.parse(p.read_text(encoding="utf-8"))


def _imports_pandas(tree: ast.AST) -> bool:
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] == "pandas" for a in n.names):
            return True
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] == "pandas":
            return True
    return False


def _row_iter_calls(tree: ast.AST) -> int:
    return sum(1 for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr in ROW_ITER)


def test_pandas_only_in_listed_modules():
    offenders = [m for m, t in _modules() if _imports_pandas(t) and m not in PANDAS_MODULES]
    assert not offenders, f"new pandas import outside the adapter/legacy list: {offenders}"


def test_core_paths_are_pandas_free():
    core = {"hlhist/bars.py", "hlhist/parsers.py", "hlhist/io.py", "hlhist/layout.py", "hlhist/config.py"}
    mods = dict(_modules())
    assert not [m for m in core if _imports_pandas(mods[m])]


def test_row_iteration_not_growing():
    over = {m: n for m, t in _modules() if (n := _row_iter_calls(t)) > ROW_ITER_ALLOWED.get(m, 0)}
    assert not over, f"row-wise iteration above the recorded allowance: {over}"


# Frozen historical paths only; docs/performance_exceptions.md. The active v5
# path has zero allowance. Never add entries for new code.
RAW_NPZ_ALLOWED = {
    'trilevel_v1/repair_mc.py': 1,
    'trilevel_v1/featgen/gen3.py': 1,
    'trilevel_v1/featgen/experiments/lgbm_pilot_search.py': 1,
    'trilevel_v1/featgen/metric3.py': 1,
    'trilevel_v1/featgen/seqsearch.py': 1,
    'trilevel_v1/featgen/state.py': 1,
    'trilevel_v1/featgen/v5pf.py': 1,
    'trilevel_v1/students/common.py': 1,
    'trilevel_v1/students/models.py': 1,
    'trilevel_v1/students/ownstates.py': 2,
    'trilevel_v1/students/market_only/family_refit.py': 1,
    'trilevel_v1/students/neural/prep.py': 1,
    'trilevel_v1/students/tp_models.py': 1,
    'trilevel_v1/students/tp_run.py': 5,
}


def test_no_new_uncompressed_npz_writers():
    over = {}
    for module, tree in _modules():
        aliases = {a.asname or a.name for n in ast.walk(tree)
                   if isinstance(n, ast.ImportFrom) and n.module == 'numpy'
                   for a in n.names if a.name == 'savez'}
        count = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Call) and (
            isinstance(n.func, ast.Attribute) and n.func.attr == 'savez' or
            isinstance(n.func, ast.Name) and n.func.id in aliases))
        if count > RAW_NPZ_ALLOWED.get(module, 0):
            over[module] = count
    assert not over, f'new uncompressed NPZ writer: {over}; use hlhist.array_cache.write_npz'
