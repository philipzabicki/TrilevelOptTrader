"""API boundary of the legacy feature-generator targets against the soft teacher family (soft_oracle_family_v1,
docs/soft_oracle_family_contract.md §9).

The v4 metric (score_v4, loss adv-sq-minute-1.0) is defined on Oracle action advantages Q_log(a) - Q_log(KEEP)
with legality masks (data.load_targets). Soft position probabilities q_flat / q_long / q_short are a different
object; the metric has NOT been migrated. A soft teacher id or the soft target kind reaching the legacy path is
refused explicitly - never answered with the old Q targets, a one-hot or argmax(q).

Installed on featgen.data.load_targets from featgen/__init__.py, so the hashed score modules of the finished v4
campaign (common.V4_SCORE_MODULES, including data.py) keep their bytes and hashes."""
from __future__ import annotations

import functools
import re

LEGACY_TARGET_KIND = "oracle_action_delta_log_v1"
SOFT_TARGET_KIND = "soft_position_probabilities"
SOFT_ID_RE = re.compile(r"__tau[0-9.]+__W[0-9]+__")


class UnsupportedTargetSemantics(RuntimeError):
    pass


def check_legacy_target(oracle, target_kind: str = LEGACY_TARGET_KIND) -> None:
    if target_kind != LEGACY_TARGET_KIND:
        raise UnsupportedTargetSemantics(
            f"target_kind {target_kind!r}: the legacy feature-generator metric supports only {LEGACY_TARGET_KIND!r} "
            "(Q_log advantages + legality masks). Soft targets need a migrated metric (not performed in this scope); "
            "no conversion to Q / one-hot / argmax.")
    if isinstance(oracle, str) and SOFT_ID_RE.search(oracle):
        raise UnsupportedTargetSemantics(
            f"{oracle!r} is a soft teacher id ({SOFT_TARGET_KIND}); the legacy feature-generator path reads only Oracle "
            "action targets and does not support soft semantics (metric migration NOT_PERFORMED_IN_THIS_SCOPE).")


def install(data_module) -> None:
    f = data_module.load_targets
    if getattr(f, "_soft_guard", False):
        return

    @functools.wraps(f)
    def load_targets(period, oracle, *a, target_kind: str = LEGACY_TARGET_KIND, **k):
        check_legacy_target(oracle, target_kind)
        return f(period, oracle, *a, **k)

    load_targets._soft_guard = True
    data_module.load_targets = load_targets
