"""Hyperliquid TESTNET check: reversal with one IOC (reduce_only=false) vs close + reopen with two orders.

    # plan only (public testnet info, no key):
    python -m trilevel_v1.rl.testnet_reversal --dry-run --account-value 1000
    # real check on a funded testnet account (key from the environment, never written anywhere):
    $env:HL_TESTNET_SECRET_KEY = "<api / agent wallet key>"; $env:HL_TESTNET_ACCOUNT_ADDRESS = "<main account>"
    python -m trilevel_v1.rl.testnet_reversal --out data/rl/runs/testnet_reversal

The case is chosen so that the free margin before the reversal does NOT cover the new side, but would after the old
position is closed: isolated, leverage L, a long of notional ~frac * account value * L (frac 0.7 by default). Then
the new side needs ~0.7 V of margin while ~0.3 V is free; after closing, ~V would be free.

Case A: open long q (IOC) -> one IOC sell 2q, reduce_only=false -> record -> flatten.
Case B: open long q (IOC) -> IOC sell q reduce_only=true -> IOC sell q -> record -> flatten.
Recorded per order: requested size and limit, exchange response (status, filled size, average price, error),
fills of the account (userFillsByTime), position (szi, entry, marginUsed, leverage) and margin summary before and
after. The engine rule stays an assumption until this file has been run and compared
(rust/hlsim/src/tests.rs::reversal_needs_free_margin_for_the_new_side_assumed_rule).
Mainnet is refused.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import time
from pathlib import Path

COIN = "BTC"


def _px(x: float) -> float:
    """Hyperliquid price rule: integers are always valid for BTC (szDecimals 5 -> <= 1 decimal, 5 sig. figures)."""
    return float(round(x))


def _sz(x: float, dec: int) -> float:
    return math.floor(x * 10 ** dec) / 10 ** dec


def _pos(state: dict) -> dict:
    for p in state.get("assetPositions", []):
        q = p.get("position", {})
        if q.get("coin") == COIN:
            return {k: q.get(k) for k in ("szi", "entryPx", "marginUsed", "leverage", "positionValue", "unrealizedPnl",
                                          "liquidationPx")}
    return {"szi": "0"}


def _snap(info, addr: str) -> dict:
    st = info.user_state(addr)
    return {"t_ms": int(time.time() * 1000), "position": _pos(st), "marginSummary": st.get("marginSummary"),
            "withdrawable": st.get("withdrawable")}


def plan(info, account_value: float, lev: int, frac: float) -> dict:
    meta = info.meta()
    dec = next(a["szDecimals"] for a in meta["universe"] if a["name"] == COIN)
    mid = float(info.all_mids()[COIN])
    q = _sz(frac * account_value * lev / mid, dec)
    n = q * mid
    return {"coin": COIN, "mid": mid, "sz_decimals": dec, "leverage": lev, "isolated": True,
            "account_value_assumed": account_value, "open_qty": q, "open_notional": n,
            "margin_open": n / lev, "free_before_reversal_approx": account_value - n / lev,
            "new_side_margin": n / lev, "free_after_close_approx": account_value,
            "case_condition": n / lev > account_value - n / lev and n / lev <= account_value,
            "min_notional_ok": n >= 10.0}


def ioc(ex, is_buy: bool, sz: float, px: float, reduce_only: bool) -> dict:
    req = {"is_buy": is_buy, "sz": sz, "limit_px": px, "tif": "Ioc", "reduce_only": reduce_only,
           "t_ms": int(time.time() * 1000)}
    res = ex.order(COIN, is_buy, sz, px, {"limit": {"tif": "Ioc"}}, reduce_only=reduce_only)
    return {"request": req, "response": res}


def flatten(ex, info, addr: str) -> dict | None:
    if float(_pos(info.user_state(addr)).get("szi") or 0) != 0:
        return ex.market_close(COIN)
    return None


def run_case(ex, info, addr: str, p: dict, case: str) -> dict:
    mid = float(info.all_mids()[COIN])
    up, dn = _px(mid * 1.01), _px(mid * 0.99)
    q = p["open_qty"]
    out = {"case": case, "t0_ms": int(time.time() * 1000), "steps": []}
    out["steps"].append({"step": "open long", **ioc(ex, True, q, up, False)})
    time.sleep(1.5)
    out["before_reversal"] = _snap(info, addr)
    if case == "A_one_ioc":
        out["steps"].append({"step": "reverse: one IOC sell 2q, reduce_only=false", **ioc(ex, False, 2 * q, dn, False)})
    else:
        out["steps"].append({"step": "close: IOC sell q, reduce_only=true", **ioc(ex, False, q, dn, True)})
        time.sleep(1.0)
        out["between"] = _snap(info, addr)
        out["steps"].append({"step": "reopen short: IOC sell q", **ioc(ex, False, q, dn, False)})
    time.sleep(1.5)
    out["after"] = _snap(info, addr)
    out["fills"] = info.user_fills_by_time(addr, out["t0_ms"] - 1000)
    out["flatten"] = flatten(ex, info, addr)
    time.sleep(1.5)
    out["flat"] = _snap(info, addr)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.testnet_reversal")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--account-value", type=float, default=None, help="dry run: assumed account value (USDC)")
    ap.add_argument("--leverage", type=int, default=10)
    ap.add_argument("--frac", type=float, default=0.7)
    ap.add_argument("--out", default="data/rl/runs/testnet_reversal")
    a = ap.parse_args(argv)
    from hyperliquid.info import Info
    from hyperliquid.utils import constants
    url = constants.TESTNET_API_URL
    if "testnet" not in url:
        raise SystemExit("refusing: not the testnet URL")
    info = Info(url, skip_ws=True)
    if a.dry_run:
        print(json.dumps(plan(info, a.account_value or 1000.0, a.leverage, a.frac), indent=1))
        return 0
    key, addr = os.environ.get("HL_TESTNET_SECRET_KEY"), os.environ.get("HL_TESTNET_ACCOUNT_ADDRESS")
    if not key:
        raise SystemExit("HL_TESTNET_SECRET_KEY not set: testnet check not run (engine rule stays an assumption)")
    import eth_account
    from hyperliquid.exchange import Exchange
    wallet = eth_account.Account.from_key(key)
    addr = addr or wallet.address
    ex = Exchange(wallet, url, account_address=addr)
    st = info.user_state(addr)
    if float(_pos(st).get("szi") or 0) != 0:
        raise SystemExit("account has an open BTC position: flatten it first")
    v = float(st["marginSummary"]["accountValue"])
    lev_res = ex.update_leverage(a.leverage, COIN, is_cross=False)
    p = plan(info, v, a.leverage, a.frac)
    if not (p["case_condition"] and p["min_notional_ok"]):
        raise SystemExit(f"case condition not met: {p}")
    res = {"network": "testnet", "url": url, "account": addr, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "plan": p, "update_leverage": lev_res, "start": _snap(info, addr),
           "cases": [run_case(ex, info, addr, p, "A_one_ioc"), run_case(ex, info, addr, p, "B_close_then_open")]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"reversal_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}.json"
    f.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(f)
    for c in res["cases"]:
        print(c["case"], [s["response"] for s in c["steps"][1:]], c["after"]["position"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
