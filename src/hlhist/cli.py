"""Command line entry point: python -m hlhist <command> ..."""
from __future__ import annotations

import argparse
import json
import logging
import sys

from . import config


def setup_logging(name: str) -> None:
    config.logs_dir().mkdir(parents=True, exist_ok=True)
    fmt = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(config.logs_dir() / f"{name}.log", encoding="utf-8")])
    logging.getLogger("botocore").setLevel(logging.WARNING)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="hlhist")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("diagnose", help="check AWS identity, S3 list/get on each source, public API")

    p = sub.add_parser("inventory", help="full paginated listing of S3 sources")
    p.add_argument("--sources", nargs="*")

    p = sub.add_parser("funding", help="download full BTC fundingHistory")

    p = sub.add_parser("oracle", help="extract BTC rows from hyperliquid-archive asset_ctxs")
    p.add_argument("--workers", type=int, default=4)

    p = sub.add_parser("trades", help="extract BTC trades from hourly S3 files (resumable)")
    p.add_argument("--source", required=True, choices=config.TRADE_SOURCES)
    p.add_argument("--start", help="YYYY-MM-DD (inclusive)")
    p.add_argument("--end", help="YYYY-MM-DD (exclusive)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reprocess-changed", action="store_true",
                   help="re-extract files whose ETag/size changed since last run")
    p.add_argument("--refresh-inventory", action="store_true",
                   help="re-list the source first (tail update)")

    p = sub.add_parser("bars", help="build 1m OHLCV per day from extracted trades")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--force", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--build", action="store_true",
                   help="full rebuild into the staging dir of the code's bar version (see bars-promote)")

    p = sub.add_parser("bars-validate", help="validate staged (default) or current bar version")
    p.add_argument("--current", action="store_true")
    p = sub.add_parser("bars-promote", help="validate and atomically promote the staged bar version")
    p = sub.add_parser("bars-rollback", help="point the current bar version back to the previous one")

    p = sub.add_parser("audit-events", help="event-class impact + API comparison of bar variants")

    p = sub.add_parser("candles-check", help="compare own bars against candleSnapshot")
    p.add_argument("--no-fetch", action="store_true", help="use stored API snapshots only")
    p = sub.add_parser("readiness", help="funding units, oracle coverage, fee windows, feature warm-up checks")
    p = sub.add_parser("tardis-compare", help="compare free Tardis first-of-month samples with S3 bars")
    p = sub.add_parser("readiness-report", help="write reports/hyperliquid_v1_1x_readiness.md")
    p.add_argument("--tests", help="pytest summary line to include")

    p = sub.add_parser("ohlcv-profile", help="time profile of the promoted 1m OHLCV + daily API history (stage 3)")
    p.add_argument("--no-fetch", action="store_true", help="use the stored candleSnapshot 1d response")

    p = sub.add_parser("control-backtest", help="stage-4 control benchmark FLAT / HOLD_LONG / HOLD_SHORT (local data)")
    p.add_argument("--equity", type=float, default=10_000.0, help="initial capital per scenario (USDC)")
    p.add_argument("--slippage-bps", type=float, default=0.0, help="optional fixed slippage via worse fills")
    p.add_argument("--tests", help="pytest summary line to include in the report")

    p = sub.add_parser("oracle-reference", help="Oracle V1: solver audit + full reference run (local data)")
    p = sub.add_parser("oracle-population", help="Oracle V1 family: folds, feature-fit, Students, Pareto, test")
    p.add_argument("--stage", choices=["validate", "test", "report", "all"], default="all")
    p.add_argument("--oracles", nargs="*", help="subset of oracle ids (default: the whole registry)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--folds", nargs="*", help="subset of validation folds (pilot)")

    p = sub.add_parser("oracle-family", help="Oracle family (f, h_min, epsilon): calibration, full diagnostic, Q audit")
    p.add_argument("--stage", choices=["calibrate", "full", "audit", "report", "all"], default="all")
    p.add_argument("--threads", type=int, default=None, help="threads of the budget DP (default: config)")

    p = sub.add_parser("oracle-epsilon", help="Oracle family epsilon correction (relative log growth v2)")
    p.add_argument("--stage", choices=["run", "report", "all"], default="all")
    p.add_argument("--threads", type=int, default=None, help="threads of the Q queries (default 14)")

    p = sub.add_parser("oracle-targets", help="Oracle action-value targets for every minute (full + calibration)")
    p.add_argument("--stage", choices=["run", "check", "report", "all"], default="all")
    p.add_argument("--threads", type=int, default=None, help="threads of the search (default: config)")
    p.add_argument("--periods", nargs="*", help="subset of periods (full, calibration)")
    p.add_argument("--only", nargs="*", help="subset of oracle ids (default: the whole registry)")

    p = sub.add_parser("oracle-targets-fill", help="complete the Oracle targets: only the missing values")
    p.add_argument("--stage", choices=["refs", "queue", "repro", "fill", "merge", "check", "report", "all"], default="all")
    p.add_argument("--threads", type=int, default=None, help="threads (default: config)")
    p.add_argument("--periods", nargs="*", help="subset of periods (full, calibration)")
    p.add_argument("--only", nargs="*", help="subset of oracle ids (f16_h0 f32_h0 f64_h0 f97.4_h0)")
    p.add_argument("--band-up", type=int, default=None, help="relaxed band above the reference (new attempt)")
    p.add_argument("--reason", default=None, help="recorded reason of a new fill attempt")

    p = sub.add_parser("base-features", help="BASE features: inputs, history build, checks, source audit")
    p.add_argument("--stage", choices=["inputs", "build", "check", "resume", "audit", "all"], default="all")
    p.add_argument("--start", help="ISO UTC (default: contract start)")
    p.add_argument("--end", help="ISO UTC exclusive (default: contract end)")
    p.add_argument("--force", action="store_true", help="recompute every day (default: resume)")
    p.add_argument("--no-fetch", action="store_true", help="audit without the public API re-read")
    p = sub.add_parser("base-live", help="BASE live: bounded public feed recording (no orders), replay, compare")
    p.add_argument("--stage", choices=["record", "replay", "compare", "all"], default="all")
    p.add_argument("--seconds", type=int, default=None, help="connection budget (default config, max 300)")
    p.add_argument("--session", help="recording session id (default: newest)")
    p = sub.add_parser("base-report", help="write reports/base_features_history_live.md")
    p.add_argument("--tests", help="pytest summary line to include")

    p = sub.add_parser("overlap", help="compare trade sources on overlapping hours")
    p.add_argument("--hours", type=int, default=24)

    p = sub.add_parser("report", help="write reports/hyperliquid_btc_history_coverage.md")
    p = sub.add_parser("status", help="print pipeline status JSON")

    a = ap.parse_args(argv)
    setup_logging(a.cmd)
    log = logging.getLogger("hlhist")

    if a.cmd == "diagnose":
        from . import diagnose
        return diagnose.run()
    if a.cmd == "inventory":
        from . import inventory
        s = inventory.run(a.sources)
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "missing_periods"}
                          if isinstance(v, dict) else v for k, v in s.items()}, indent=1, default=str))
        return 0
    if a.cmd == "funding":
        from . import funding
        return funding.run()
    if a.cmd == "oracle":
        from . import oracle
        return oracle.run(workers=a.workers)
    if a.cmd == "trades":
        from . import extract
        return extract.run(a.source, a.start, a.end, a.workers, a.reprocess_changed, a.refresh_inventory)
    if a.cmd == "bars":
        from . import bars
        try:
            return bars.run(a.start, a.end, a.force, build=a.build, workers=a.workers)
        except bars.VersionError as e:
            log.error("%s", e)
            return 1
    if a.cmd == "bars-validate":
        from . import bars
        root = bars.current_root() if a.current else bars.build_dir(bars.dataset_version())
        res = bars.validate(root)
        print(json.dumps(res, indent=1, default=str))
        return 0 if res["ok"] else 1
    if a.cmd == "bars-promote":
        from . import bars
        print(json.dumps(bars.promote(), indent=1, default=str))
        return 0
    if a.cmd == "bars-rollback":
        from . import bars
        print(json.dumps(bars.rollback(), indent=1, default=str))
        return 0
    if a.cmd == "audit-events":
        from . import audit_events
        return audit_events.run()
    if a.cmd == "candles-check":
        from . import candles_check
        return candles_check.run(fetch=not a.no_fetch)
    if a.cmd == "readiness":
        from . import readiness
        return readiness.run()
    if a.cmd == "readiness-report":
        from . import readiness_report
        return readiness_report.run(a.tests)
    if a.cmd == "tardis-compare":
        from . import tardis
        return tardis.run()
    if a.cmd == "ohlcv-profile":
        from . import ohlcv_profile
        return ohlcv_profile.run(no_fetch=a.no_fetch)
    if a.cmd == "control-backtest":
        from . import control_backtest
        return control_backtest.run(equity0=a.equity, slippage_bps=a.slippage_bps, tests=a.tests)
    if a.cmd == "oracle-reference":
        from trilevel_v1 import oracle_reference
        return oracle_reference.run()
    if a.cmd == "oracle-family":
        from trilevel_v1 import oracle_family
        return oracle_family.run(stage=a.stage, threads=a.threads)
    if a.cmd == "oracle-epsilon":
        from trilevel_v1 import oracle_epsilon
        return oracle_epsilon.run(stage=a.stage, threads=a.threads)
    if a.cmd == "oracle-targets":
        from trilevel_v1 import oracle_action_targets
        return oracle_action_targets.run(stage=a.stage, threads=a.threads, periods=a.periods, only=a.only)
    if a.cmd == "oracle-targets-fill":
        from trilevel_v1 import oracle_targets_fill
        return oracle_targets_fill.run(stage=a.stage, threads=a.threads, periods=a.periods, only=a.only,
                                       band_up=a.band_up, reason=a.reason)
    if a.cmd == "oracle-population":
        from trilevel_v1 import population
        return population.run(stage=a.stage, oracles=a.oracles, workers=a.workers, folds=a.folds)
    if a.cmd == "base-features":
        from trilevel_v1 import base_pipeline
        return base_pipeline.run(stage=a.stage, start=a.start, end=a.end, force=a.force, no_fetch=a.no_fetch)
    if a.cmd == "base-live":
        from trilevel_v1 import base_live
        return base_live.run(stage=a.stage, seconds=a.seconds, session=a.session)
    if a.cmd == "base-report":
        from trilevel_v1 import base_report
        return base_report.run(tests=a.tests)
    if a.cmd == "overlap":
        from . import overlap
        return overlap.run(a.hours)
    if a.cmd == "report":
        from . import report
        return report.run()
    if a.cmd == "status":
        from . import status
        print(json.dumps(status.collect(), indent=1, default=str))
        return 0
    log.error("unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
