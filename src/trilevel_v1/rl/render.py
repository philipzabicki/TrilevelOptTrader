"""Frame renderer of one recorded episode: the market and the agent as they were at any simulated instant.

    python -m trilevel_v1.rl.render --run <rollout dir> --trace trace_0_1 [--recomputed] --out episode.html

The engine trace holds a book/account state after every historical snapshot, every historical trade, every agent
action and at every decision, with the agent's resting orders (queue ahead) at each of them. The page plays
these states in simulated time (play/pause, speed, scrub, jump to a decision, step event by event) and draws
only what was known at the current instant:

  * price window: Datashader depth heat map of the simulated book (net of the agent's depletion), best bid/ask,
    historical trades, the agent's resting orders, fills, entry, mark and liquidation price, decision markers;
  * order book ladder (20 levels per side) with the agent's orders and the volume queued ahead of them;
  * account (position, entry, mark, uPnL, equity, margin, leverage, liquidation price, fees, funding);
  * the current decision (observation time, action in words, result, reward of every version and components);
  * engine event log (click a fill: engine event id, time, price, size, fill kind, queue ahead, trade id);
  * Plotly history up to the current instant: equity, position and reward per decision for each reward version.

The embedded payload is returned by build_payload() and checked against the engine log in tests.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_text

KIND = {0: "place", 1: "reject", 2: "cancel", 3: "fill", 4: "funding", 5: "liquidation", 6: "ioc_expire",
        7: "leverage", 8: "trigger", 9: "tpsl_set", 10: "tpsl_cancel"}
FILL_KIND = {0: "taker", 1: "maker_queue", 2: "maker_trade_through", 3: "maker_snapshot_cross", 4: "liquidation"}
OPS = {0: "NOOP", 1: "CANCEL_ALL", 2: "CLOSE", 3: "GTC", 4: "ALO", 5: "IOC"}
REJECT = {0: "", 1: "price tick", 2: "size zero", 3: "below min notional", 4: "insufficient margin",
          5: "ALO would cross", 6: "no book", 7: "max open orders", 8: "leverage locked", 9: "no position",
          10: "IOC no fill", 11: "leverage change needs more margin than free",
          12: "SL/TP price not positive / wrong side after tick rounding"}
DATA_LIMIT = {1: "S3 archive gap", 2: "no calibrated estimate", 3: "needs depth beyond the calibrated best level",
              4: "no trade yet"}
PX, SZ = 10.0, 100_000.0
HEAT_DT_MS = 500          # heat map column width (simulated time)


def _pack(a: np.ndarray, dtype) -> str:
    """Typed array -> gzip -> base64 (decoded in the page with DecompressionStream)."""
    b = np.ascontiguousarray(np.asarray(a).astype(dtype, copy=False)).tobytes()
    return base64.b64encode(gzip.compress(b, 6, mtime=0)).decode()


def _int32(a: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=np.int64)
    if a.size and (a.max() >= 2**31 or a.min() < -2**31):
        raise ValueError(f"{name} does not fit int32")
    return a.astype(np.int32)


def _catalog(run_info: dict) -> dict:
    import hlsim
    from . import env as E
    market, _ = E.make_market(run_info["fragment"])
    core = hlsim.HlEnv(market, run_info["config"]["env"], 1, 1, [])
    return {k: np.asarray(v).tolist() for k, v in core.catalog().items()}


def describe_action(cat: dict, a: int, lev: int | None = None, lev_before: int | None = None) -> str:
    """Order element in words, followed by the leverage element (target leverage) when it changes leverage."""
    tail = ""
    if lev is not None and lev_before is not None and lev != lev_before:
        tail = f"; set leverage {lev_before}x -> {lev}x"
    op = OPS[cat["op"][a]]
    if cat["op"][a] < 3:
        return {"NOOP": "do nothing", "CANCEL_ALL": "cancel all resting orders",
                "CLOSE": "close the position (reduce-only IOC)"}[op] + tail
    buy = cat["side"][a] > 0
    st = int(cat["step"][a])
    # engine.action_price: IOC buy = ask + st, IOC sell = bid - st, resting buy = bid - st, resting sell = ask + st
    if op == "IOC":
        ref, off = ("best ask", st) if buy else ("best bid", -st)
    else:
        ref, off = ("best bid", -st) if buy else ("best ask", st)
    unit = "price step" if abs(off) == 1 else "price steps"
    where = ref if off == 0 else f"{ref} {'+' if off > 0 else '−'}{abs(off)} {unit}"
    return f"{op} {'BUY' if buy else 'SELL'} at {where}, {cat['size_frac'][a]:.0%} of available size" + tail


def build_payload(run: Path, trace: str, recomputed: bool = False) -> dict:
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    d = run / trace
    ev = pl.read_parquet(d / "events.parquet")
    book = pl.read_parquet(d / "book.parquet")
    dec = pl.read_parquet(d / "decisions.parquet")
    if "kind" not in book.columns or not (d / "orders.parquet").exists():
        raise ValueError(f"{d} was recorded by an older engine without per-trade frames: run the rollout again")
    ords = pl.read_parquet(d / "orders.parquet")
    env_id, ep_id = (int(x) for x in trace.split("_")[1:3])
    tr = (pl.read_parquet(run / "transitions.parquet")
          .filter((pl.col("env") == env_id) & (pl.col("episode") == ep_id)).sort("step"))
    meta = info["fragment_meta"]
    cat = _catalog(info)
    L = sum(1 for c in book.columns if c.startswith("bid_px_"))
    n = len(book)

    # ---------------------------------------------------------------- frames (every recorded engine state)
    t_ns = book["t"].to_numpy()
    if np.any(np.diff(t_ns) < 0):
        raise ValueError("book states are not in time order")
    side_cols = {k: np.stack([book[f"{k}_{j}"].to_numpy() for j in range(L)], axis=1) for k in
                 ("bid_px", "bid_sz", "ask_px", "ask_sz")}
    o_row = ords["row"].to_numpy().astype(np.int64)
    ostart = np.searchsorted(o_row, np.arange(n + 1), side="left")
    frames = {
        "n": n,
        "t": _pack(t_ns / 1e6, np.float64),
        "kind": _pack(book["kind"].to_numpy(), np.uint8),
        "bid_px": _pack(_int32(side_cols["bid_px"], "bid_px"), np.int32),
        "bid_sz": _pack(_int32(side_cols["bid_sz"], "bid_sz"), np.int32),
        "ask_px": _pack(_int32(side_cols["ask_px"], "ask_px"), np.int32),
        "ask_sz": _pack(_int32(side_cols["ask_sz"], "ask_sz"), np.int32),
        "mark": _pack(book["mark"].to_numpy(), np.float64),
        "pos": _pack(_int32(book["pos"].to_numpy(), "pos"), np.int32),
        "entry": _pack(book["entry"].to_numpy(), np.float64),
        "equity": _pack(book["equity"].to_numpy(), np.float64),
        "balance": _pack(book["balance"].to_numpy(), np.float64),
        "margin": _pack(book["margin"].to_numpy(), np.float64),
        "lev": _pack(book["lev"].to_numpy(), np.uint16),
        "ostart": _pack(_int32(ostart, "ostart"), np.int32),
        "o_oid": _pack(_int32(ords["oid"].to_numpy(), "oid"), np.int32),
        "o_side": _pack(ords["side"].to_numpy(), np.int8),
        "o_px": _pack(_int32(ords["px"].to_numpy(), "o_px"), np.int32),
        "o_rem": _pack(_int32(ords["remaining"].to_numpy(), "o_rem"), np.int32),
        "o_qa": _pack(_int32(ords["queue_ahead"].to_numpy(), "o_qa"), np.int32),
    }

    # ---------------------------------------------------------------- historical trades of the episode
    from . import data as rldata
    arr, _ = rldata.load_fragment(info["fragment"])
    t0_ns, t1_ns = int(t_ns[0]), int(max(t_ns[-1], tr["t_after"].max() if len(tr) else t_ns[-1]))
    lo, hi = np.searchsorted(arr["tr_t"], [t0_ns, t1_ns], side="left")
    tape = {"n": int(hi - lo),
            "t": _pack(arr["tr_t"][lo:hi] / 1e6, np.float64),
            "px": _pack(_int32(arr["tr_px"][lo:hi], "tr_px"), np.int32),
            "sz": _pack(_int32(arr["tr_sz"][lo:hi], "tr_sz"), np.int32),
            "side": _pack(arr["tr_side"][lo:hi], np.int8)}

    # ---------------------------------------------------------------- engine events, decisions, rewards
    evi = ev.with_row_index("idx")
    fills = evi.filter(pl.col("kind").is_in([3, 5]))
    events = {"idx": evi["idx"].cast(pl.Int64).to_list(), "t_ms": (evi["t"] / 1e6).to_list(),
              "kind": [KIND[int(k)] for k in evi["kind"].to_list()], "oid": evi["oid"].to_list(),
              "side": evi["side"].to_list(), "px": (evi["px"] / PX).to_list(), "sz": (evi["sz"] / SZ).to_list(),
              "queue_ahead": (evi["queue_ahead"] / SZ).to_list(), "fee": evi["fee"].to_list(),
              "fill_kind": evi["fill_kind"].to_list(), "code": evi["code"].to_list(),
              "reason": [REJECT.get(int(c), str(c)) for c in evi["code"].to_list()],
              "hist_tid": evi["hist_tid"].to_list(), "step": evi["step"].to_list()}
    rewards = {"stored": tr["reward"].to_list()}
    if recomputed and (run / "recomputed_rewards.parquet").exists():
        rr = (pl.read_parquet(run / "recomputed_rewards.parquet")
              .filter((pl.col("env") == env_id) & (pl.col("episode") == ep_id)).sort("spec_idx", "step"))
        for (idx, name), g in rr.group_by(["spec_idx", "spec"], maintain_order=True):
            rewards[f"v{idx}:{name}"] = g["reward"].to_list()
    comps = {c[3:]: tr[c].to_list() for c in tr.columns if c.startswith("rc_")}
    acts = dec["action"].to_list()
    levs = dec["lev"].to_list()
    # leverage before each decision = the account leverage recorded in the decision frame
    dframes = book.filter(pl.col("kind") == 1)
    lev0 = dframes["lev"].to_list()[:len(acts)]
    decisions = [{"i": i, "t_ms": t, "obs_t_ms": ot, "action": int(a), "lev": int(lv),
                  "desc": describe_action(cat, int(a), int(lv), int(lb))}
                 for i, (t, ot, a, lv, lb) in enumerate(zip((dec["t"] / 1e6).to_list(), (dec["obs_t"] / 1e6).to_list(),
                                                            acts, levs, lev0))]
    env_cfg = info["config"]["env"]
    src = env_cfg.get("exec_cal_source") or {}
    if env_cfg.get("exec_model") == "cal":
        exec_txt = (f"execution: calibrated best level (hyb, {src.get('variant', '?')}; beyond the best level: "
                    f"{src.get('beyond_best', '?')}) · maker fills not validated")
    else:
        exec_txt = "execution: S3 replay book (last snapshot net of trades) · maker fills not validated"
    col = lambda c, d=0: tr[c].to_list() if c in tr.columns else [d] * len(tr)  # noqa: E731
    return {
        "run": str(run), "trace": trace, "env": env_id, "episode": ep_id, "levels": L,
        "policy": info.get("policy"), "fragment": info["fragment"],
        "config_sha256": info["config_sha256"], "reward_source_sha256": info["reward_source_sha256"],
        "config": {**{k: env_cfg[k] for k in ("decision_interval_ms", "obs_delay_ms", "action_latency_ms",
                                              "cancel_model", "equity0_usd", "max_open_orders")}, "exec": exec_txt},
        "market": {"mmr": meta["maintenance_margin_rate"], "taker_rate": meta["taker_rate"],
                   "maker_rate": meta["maker_rate"], "coin": meta["coin"]},
        "t0_ms": t0_ns / 1e6, "t1_ms": t1_ns / 1e6,
        "frames": frames, "tape": tape, "events": events,
        "fills": {"event_idx": fills["idx"].cast(pl.Int64).to_list(),
                  "t_ms": (fills["t"] / 1e6).to_list(), "kind": fills["kind"].to_list(),
                  "oid": fills["oid"].to_list(), "side": fills["side"].to_list(),
                  "px": (fills["px"] / PX).to_list(), "sz": (fills["sz"] / SZ).to_list(),
                  "queue_ahead": (fills["queue_ahead"] / SZ).to_list(), "fee": fills["fee"].to_list(),
                  "fill_kind": [FILL_KIND.get(int(k), str(k)) for k in fills["fill_kind"].to_list()],
                  "hist_tid": fills["hist_tid"].to_list(), "step": fills["step"].to_list()},
        "steps": {"t_after_ms": (tr["t_after"] / 1e6).to_list(), "t_before_ms": (tr["t_before"] / 1e6).to_list(),
                  "equity": tr["equity_after"].to_list(), "equity_before": tr["equity_before"].to_list(),
                  "pos_btc": (tr["pos_after"] / SZ).to_list(), "fees": tr["fees"].to_list(),
                  "funding": tr["funding"].to_list(), "n_fills": tr["n_fills"].to_list(),
                  "n_rejects": tr["n_rejects"].to_list(), "lev_reject": tr["lev_reject"].to_list(),
                  "data_limited": col("data_limited", False),
                  "data_limit": [DATA_LIMIT.get(int(r), "") for r in col("data_limit_reason")],
                  "est_px": [x / PX for x in col("est_px")], "est_sz": [x / SZ for x in col("est_sz")],
                  "est_wide": col("est_wide", False), "unverified_btc": [x / SZ for x in col("unverified_lots")]},
        "rewards": rewards, "components": comps, "decisions": decisions,
    }


def depth_image(run: Path, trace: str, dt_ms: int = HEAT_DT_MS) -> dict:
    """Heat map of the simulated book: one column per `dt_ms` of simulated time showing the book state active at
    the column's start, one row per price step (1 USD for BTC at 5 significant figures). Datashader shades it."""
    import datashader.transfer_functions as tf
    import xarray as xr
    book = pl.read_parquet(run / trace / "book.parquet")
    L = sum(1 for c in book.columns if c.startswith("bid_px_"))
    t = book["t"].to_numpy() // 1_000_000
    px = np.concatenate([np.stack([book[f"{s}_px_{j}"].to_numpy() for j in range(L)], 1) for s in ("bid", "ask")], 1)
    sz = np.concatenate([np.stack([book[f"{s}_sz_{j}"].to_numpy() for j in range(L)], 1) for s in ("bid", "ask")], 1)
    pos = px[px > 0]
    step = int(np.gcd.reduce(np.diff(np.unique(pos)))) if len(np.unique(pos)) > 1 else 10
    step = max(step, 1)
    p0, p1 = int(pos.min()), int(pos.max())
    H = (p1 - p0) // step + 1
    W = int((t[-1] - t[0]) // dt_ms) + 1
    if H * W > 40_000_000:
        raise ValueError(f"heat map {W}x{H} too large")
    col_t = t[0] + np.arange(W) * dt_ms
    fi = np.searchsorted(t, col_t, side="right") - 1
    pxs, szs = px[fi], sz[fi] / SZ                       # (W, 2L)
    ok = pxs > 0
    rows = ((pxs - p0) // step)[ok]
    cols = np.broadcast_to(np.arange(W)[:, None], pxs.shape)[ok]
    grid = np.full((H, W), np.nan)
    grid[rows, cols] = szs[ok]
    da = xr.DataArray(grid, coords={"y": p0 + np.arange(H) * step, "x": col_t}, dims=("y", "x"))
    img = tf.shade(da, cmap=["#132a44", "#1d4f78", "#2b7aa3", "#58a9c4", "#a9dbe6"], how="log", min_alpha=90)
    buf = io.BytesIO()
    img.to_pil().save(buf, format="PNG", optimize=True)
    return {"src": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            "t0_ms": float(col_t[0]), "dt_ms": dt_ms, "W": W, "H": H,
            "p_top": (p0 + (H - 1) * step) / PX, "p_step": step / PX}


def render(run: Path, trace: str, out: Path, recomputed: bool = False) -> dict:
    from plotly.offline import get_plotlyjs_version
    p = build_payload(run, trace, recomputed)
    heat = depth_image(run, trace)
    payload = json.dumps({**p, "heat": heat}, separators=(",", ":")).replace("</", "<\\/")
    html = (TEMPLATE.replace("__TITLE__", f"hlsim render · {trace}")
            .replace("__PLOTLY__", f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js")
            .replace("__PAYLOAD__", payload))
    atomic_write_text(html, out)
    return p


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="__PLOTLY__"></script>
<style>
:root{--bg:#0b0f14;--panel:#121821;--panel2:#18202b;--line:#232d3b;--text:#d7dee8;--dim:#7d8a9c;--faint:#4a5566;
--bid:#2ecc71;--ask:#ff5c5c;--buy:#4da3ff;--sell:#ffa53d;--accent:#c792ea;--yellow:#f6d55c}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);
font:13px/1.35 "Segoe UI",system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums;overflow:hidden}
#app{display:grid;height:100vh;grid-template-rows:52px 46px minmax(0,1fr) 34%;grid-template-columns:minmax(0,1fr) 290px 330px;
gap:6px;padding:6px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden;position:relative}
.ttl{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--dim);padding:7px 10px 4px}
header{grid-column:1/4;display:flex;align-items:center;gap:16px;padding:0 12px;white-space:nowrap}
header>div:first-child{min-width:0;flex:1;overflow:hidden}
header .name{font-weight:600;font-size:15px}
header .sub{color:var(--dim);font-size:12px;overflow:hidden;text-overflow:ellipsis}
#clock{font-size:22px;font-weight:600;letter-spacing:.02em;text-align:right;line-height:1.05;min-width:150px}
#clock small{display:block;font-size:11px;color:var(--dim);font-weight:400}
.ctrl{display:flex;gap:6px;align-items:center}
button,select{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:6px;
height:30px;padding:0 10px;font:inherit;cursor:pointer;white-space:nowrap}
button:hover,select:hover{border-color:#3a4a60}
button.primary{background:#2b3f5c;border-color:#3c5a85;min-width:76px;font-weight:600}
input[type=number]{background:var(--panel2);color:var(--text);border:1px solid var(--line);border-radius:6px;height:30px;
width:64px;padding:0 6px;font:inherit}
label.chk{display:flex;gap:5px;align-items:center;color:var(--dim);font-size:12px;cursor:pointer}
#tl{grid-column:1/4}
#tl canvas{width:100%;height:100%;display:block;cursor:pointer}
#chartP{grid-column:1/2}
#chart{position:absolute;inset:0;width:100%;height:100%;display:block}
#legend{position:absolute;left:10px;top:8px;display:flex;gap:12px;font-size:11px;color:var(--dim);pointer-events:none}
#legend i{display:inline-block;width:10px;height:3px;margin-right:4px;vertical-align:middle;border-radius:2px}
#tip{position:absolute;pointer-events:none;background:#0b0f14ee;border:1px solid #3a4a60;border-radius:6px;padding:6px 8px;
font-size:12px;white-space:pre;display:none;z-index:5}
#ladderP{grid-column:2/3;display:flex;flex-direction:column}
#ladder{flex:1;display:flex;flex-direction:column;padding:0 6px 6px;min-height:0}
.lrow{position:relative;display:grid;grid-template-columns:1fr 70px 70px;align-items:center;height:calc((100% - 30px)/40);
min-height:12px;font-size:12px;padding:0 6px}
.lrow .bar{position:absolute;right:0;top:1px;bottom:1px;border-radius:2px;opacity:.22}
.lrow.ask .bar{background:var(--ask)} .lrow.bid .bar{background:var(--bid)}
.lrow .p{z-index:1} .lrow.ask .p{color:var(--ask)} .lrow.bid .p{color:var(--bid)}
.lrow .s,.lrow .c{z-index:1;text-align:right;color:var(--text)} .lrow .c{color:var(--dim)}
.lrow.me{outline:1px solid var(--yellow);outline-offset:-1px;border-radius:3px}
.lrow .tag{position:absolute;left:62px;z-index:2;font-size:10px;padding:0 4px;border-radius:3px;background:var(--yellow);color:#111;
font-weight:600;white-space:nowrap}
#spread{height:30px;display:flex;align-items:center;justify-content:space-between;padding:0 8px;margin:2px 0;background:var(--panel2);
border-radius:5px;font-size:12px;color:var(--dim)}
#spread b{color:var(--text);font-size:14px}
#side{grid-column:3/4;grid-row:3/5;display:flex;flex-direction:column;gap:6px;min-height:0}
#side .panel{flex:none}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 12px;padding:2px 12px 10px}
.kv span{color:var(--dim)} .kv b{text-align:right;font-weight:500}
.big{display:flex;justify-content:space-between;align-items:baseline;padding:0 12px 6px}
.big .v{font-size:22px;font-weight:600} .pos{color:var(--bid)} .neg{color:var(--ask)} .flat{color:var(--dim)}
.pill{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:600}
.pill.long{background:#173d2a;color:var(--bid)} .pill.short{background:#4a1f22;color:var(--ask)} .pill.none{background:#222b37;color:var(--dim)}
#decision .act{padding:0 12px 4px;font-size:13px;font-weight:500}
#decision .res{padding:0 12px 4px;color:var(--dim);font-size:12px}
#rw{padding:2px 12px 10px;font-size:12px}
#rw table{width:100%;border-collapse:collapse} #rw td{padding:1px 0} #rw td:last-child{text-align:right}
#side #logP{flex:1 1 0;min-height:0;display:flex;flex-direction:column}
#log{overflow:auto;flex:1;font-size:12px;padding:0 6px 6px}
#log table{width:100%;border-collapse:collapse} #log td{padding:2px 4px;white-space:nowrap;border-bottom:1px solid #1a222d}
#log tr.fill{cursor:pointer} #log tr.fill:hover td{background:#1d2735}
#log tr.future{display:none} #log tr.cur td{background:#1a2433}
#hist{grid-column:1/3}
#histPlot{position:absolute;inset:26px 4px 2px 4px}
#orders{padding:0 12px 10px;font-size:12px}
#orders table{width:100%;border-collapse:collapse} #orders td{padding:1px 2px} #orders td.r{text-align:right}
#modal{position:fixed;inset:0;background:#0008;display:none;align-items:center;justify-content:center;z-index:10}
#modal .box{background:var(--panel);border:1px solid #3a4a60;border-radius:10px;padding:16px 20px;min-width:380px}
#modal h3{margin:0 0 10px;font-size:15px}
#modal .kv{padding:0}
.kbd{color:var(--faint);font-size:11px}
</style></head><body>
<div id="app">
 <header class="panel">
  <div><div class="name" id="hname"></div><div class="sub" id="hsub"></div></div>
  <div class="ctrl">
   <button id="bStart" title="Episode start (Home)">⏮</button>
   <button id="bPrevD" title="Previous decision (←)">◀◀</button>
   <button id="bPrevE" title="Previous engine state (,)">◀</button>
   <button id="bPlay" class="primary" title="Play / pause (space)">▶ play</button>
   <button id="bNextE" title="Next engine state (.)">▶</button>
   <button id="bNextD" title="Next decision (→)">▶▶</button>
   <button id="bEnd" title="Episode end (End)">⏭</button>
   <select id="speed" title="Simulated seconds per second (+/-)">
    <option value="1">1×</option><option value="5">5×</option><option value="20" selected>20×</option>
    <option value="60">60×</option><option value="300">300×</option></select>
   <select id="win" title="Price window">
    <option value="2">2 min</option><option value="5" selected>5 min</option><option value="15">15 min</option>
    <option value="30">30 min</option><option value="60">60 min</option></select>
   <label class="chk" title="Stop playback at every decision"><input type="checkbox" id="stopDec">stop at decisions</label>
   <span style="color:var(--dim)">decision</span><input id="goto" type="number" min="0" value="0"><button id="bGo">go</button>
  </div>
  <div id="clock"></div>
 </header>
 <div id="tl" class="panel"><canvas id="tlc"></canvas></div>
 <div id="chartP" class="panel"><canvas id="chart"></canvas>
  <div id="legend"><span><i style="background:var(--bid)"></i>best bid</span><span><i style="background:var(--ask)"></i>best ask</span>
   <span><i style="background:#9aa5b5;height:1px"></i>mark</span><span>● trades (size ∝ volume)</span>
   <span><i style="background:var(--buy)"></i>your buy</span><span><i style="background:var(--sell)"></i>your sell</span>
   <span><i style="background:var(--yellow)"></i>entry</span><span><i style="background:#e5484d"></i>liquidation</span>
   <span>heat map = simulated book depth</span></div>
  <div id="tip"></div></div>
 <div id="ladderP" class="panel"><div class="ttl">Order book · simulated</div><div id="ladder"></div></div>
 <div id="side">
  <div class="panel"><div class="ttl">Account · isolated</div>
   <div class="big"><span id="aPos" class="pill none">FLAT</span><span class="v" id="aEq"></span></div>
   <div class="kv" id="acct"></div></div>
  <div class="panel" id="decision"><div class="ttl" id="dTtl">Decision</div><div class="act" id="dAct"></div>
   <div class="res" id="dRes"></div><div id="rw"></div></div>
  <div class="panel"><div class="ttl">Your resting orders</div><div id="orders"></div></div>
  <div class="panel" id="logP"><div class="ttl">Engine events · click a fill</div><div id="log"></div></div>
 </div>
 <div id="hist" class="panel"><div class="ttl">History up to now · equity, position, reward per decision</div><div id="histPlot"></div></div>
</div>
<div id="modal"><div class="box"><h3 id="mT"></h3><div class="kv" id="mKV"></div>
 <div style="text-align:right;margin-top:12px"><button id="mClose">close</button></div></div></div>
<script id="payload" type="application/json">__PAYLOAD__</script>
<script>window.onerror = (m, s, l, c) => { document.body.insertAdjacentHTML('afterbegin',
  '<pre id="err" style="position:fixed;z-index:99;top:0;left:0;right:0;margin:0;background:#400;color:#fcc;padding:10px">' +
  m + ' (line ' + l + ':' + c + ')</pre>'); };</script>
<script>
"use strict";
const P = JSON.parse(document.getElementById('payload').textContent);
const $ = id => document.getElementById(id);
const PXS = 10, SZS = 1e5, L = P.levels;
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const C = {bid: css('--bid'), ask: css('--ask'), buy: css('--buy'), sell: css('--sell'), yellow: css('--yellow'),
  dim: css('--dim'), faint: css('--faint'), line: css('--line'), text: css('--text'), bg: css('--panel')};
async function unpack(b64, T) {
  const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  const s = new Blob([bin]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new T(await new Response(s).arrayBuffer());
}
const fmtT = ms => new Date(ms).toISOString().slice(11, 23);
const fmtTs = ms => new Date(ms).toISOString().slice(11, 19);
const usd = (v, d = 2) => (v < 0 ? '−' : '') + '$' + Math.abs(v).toLocaleString('en-US', {minimumFractionDigits: d, maximumFractionDigits: d});
const sgn = (v, d = 2) => (v > 0 ? '+' : v < 0 ? '−' : '') + '$' + Math.abs(v).toLocaleString('en-US', {minimumFractionDigits: d, maximumFractionDigits: d});
const btc = v => (+v).toFixed(5);
const pxs = v => (+v).toLocaleString('en-US', {minimumFractionDigits: 1, maximumFractionDigits: 1});
function bsearch(a, x) { let lo = 0, hi = a.length - 1; if (x < a[0]) return -1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (a[m] <= x) lo = m; else hi = m - 1; } return lo; }

let F, T, heatImg, now, playing = false, lastReal = 0, needDraw = true, histTimer = 0;
const D = P.decisions, E = P.events, S = P.steps;
const opOf = {};          // oid -> order type from the PLACE event
const life = {};          // oid -> {side, px, t0, t1, op}
const cumFee = [], cumFund = [];

async function init() {
  const f = P.frames, t = P.tape;
  F = {n: f.n};
  for (const [k, Tp] of [['t', Float64Array], ['kind', Uint8Array], ['bid_px', Int32Array], ['bid_sz', Int32Array],
      ['ask_px', Int32Array], ['ask_sz', Int32Array], ['mark', Float64Array], ['pos', Int32Array], ['entry', Float64Array],
      ['equity', Float64Array], ['balance', Float64Array], ['margin', Float64Array], ['lev', Uint16Array],
      ['ostart', Int32Array], ['o_oid', Int32Array], ['o_side', Int8Array], ['o_px', Int32Array], ['o_rem', Int32Array],
      ['o_qa', Int32Array]]) F[k] = await unpack(f[k], Tp);
  T = {n: t.n};
  for (const [k, Tp] of [['t', Float64Array], ['px', Int32Array], ['sz', Int32Array], ['side', Int8Array]]) T[k] = await unpack(t[k], Tp);
  const OPN = {3: 'GTC', 4: 'ALO', 5: 'IOC'};
  let cf = 0, cu = 0;
  for (let i = 0; i < E.t_ms.length; i++) {
    if (E.kind[i] === 'place') opOf[E.oid[i]] = OPN[E.fill_kind[i]] || '?';
    if (E.kind[i] === 'fill' || E.kind[i] === 'liquidation') cf += E.fee[i];
    if (E.kind[i] === 'funding') cu += E.fee[i];
    cumFee.push(cf); cumFund.push(cu);
  }
  for (let r = 0; r < F.n; r++) for (let k = F.ostart[r]; k < F.ostart[r + 1]; k++) {
    const o = F.o_oid[k], tt = F.t[r];
    if (!life[o]) life[o] = {side: F.o_side[k], px: F.o_px[k] / PXS, t0: tt, t1: tt, last: r, op: opOf[o] || '?'};
    life[o].t1 = r + 1 < F.n ? F.t[r + 1] : tt; life[o].last = r;
  }
  heatImg = new Image(); heatImg.src = P.heat.src; await heatImg.decode();
  $('hname').textContent = `${P.market.coin}-PERP · episode ${P.episode} · env ${P.env}`;
  $('hsub').textContent = `policy ${P.policy} · decision every ${P.config.decision_interval_ms / 1000} s · obs delay ${P.config.obs_delay_ms} ms · ` +
    `latency ${P.config.action_latency_ms} ms · cancels ${P.config.cancel_model} · ${F.n.toLocaleString()} engine states · ${P.config.exec}`;
  $('goto').max = D.length - 1;
  buildLadder(); buildLog(); buildHist();
  now = D.length ? D[0].t_ms : P.t0_ms;
  const h = new URLSearchParams(location.hash.slice(1));     // #d=12 (decision) or #t=<ms offset> deep links
  if (h.has('d') && D[+h.get('d')]) now = D[+h.get('d')].t_ms + (+h.get('s') || 0) * 1000;
  if (h.has('w')) $('win').value = h.get('w');
  bind(); resize(); requestAnimationFrame(loop);
}

// ------------------------------------------------------------------ time control
function seek(t) { now = Math.max(P.t0_ms, Math.min(P.t1_ms, t)); needDraw = true; }
function curDecision() { let k = -1; for (let i = 0; i < D.length; i++) if (D[i].t_ms <= now) k = i; return k; }
function setPlay(v) { playing = v; $('bPlay').textContent = v ? '❚❚ pause' : '▶ play'; lastReal = performance.now(); }
function loop(ts) {
  if (playing) {
    const dt = (ts - lastReal) / 1000 * +$('speed').value * 1000; lastReal = ts;
    let target = now + dt;
    if ($('stopDec').checked) { const nd = D.find(d => d.t_ms > now + 1e-6); if (nd && target >= nd.t_ms) { target = nd.t_ms; setPlay(false); } }
    if (target >= P.t1_ms) { target = P.t1_ms; setPlay(false); }
    seek(target);
  }
  if (needDraw) { needDraw = false; draw(); }
  requestAnimationFrame(loop);
}
function bind() {
  $('bPlay').onclick = () => setPlay(!playing);
  $('bStart').onclick = () => seek(P.t0_ms); $('bEnd').onclick = () => seek(P.t1_ms);
  const nextD = () => { const d = D.find(d => d.t_ms > now + 1e-6); if (d) seek(d.t_ms); };
  const prevD = () => { const ds = D.filter(d => d.t_ms < now - 1e-6); if (ds.length) seek(ds[ds.length - 1].t_ms); };
  const stepE = k => { const i = bsearch(F.t, now); const j = Math.max(0, Math.min(F.n - 1, i + k)); seek(F.t[j] + (k < 0 && F.t[j] === now ? 0 : 0)); };
  $('bNextD').onclick = nextD; $('bPrevD').onclick = prevD;
  $('bNextE').onclick = () => stepE(1); $('bPrevE').onclick = () => { const i = bsearch(F.t, now); if (i > 0) seek(F.t[i - 1]); };
  $('bGo').onclick = () => { const k = +$('goto').value; if (D[k]) { setPlay(false); seek(D[k].t_ms); } };
  $('win').onchange = () => { needDraw = true; };
  $('mClose').onclick = () => $('modal').style.display = 'none';
  $('modal').onclick = e => { if (e.target.id === 'modal') $('modal').style.display = 'none'; };
  addEventListener('keydown', e => {
    if (e.target.tagName === 'INPUT') return;
    const sp = $('speed');
    if (e.code === 'Space') { e.preventDefault(); setPlay(!playing); }
    else if (e.key === 'ArrowRight') e.shiftKey ? seek(now + 1000) : nextD();
    else if (e.key === 'ArrowLeft') e.shiftKey ? seek(now - 1000) : prevD();
    else if (e.key === '.') stepE(1);
    else if (e.key === ',') { const i = bsearch(F.t, now); if (i > 0) seek(F.t[i - 1]); }
    else if (e.key === '+' || e.key === '=') sp.selectedIndex = Math.min(sp.options.length - 1, sp.selectedIndex + 1);
    else if (e.key === '-') sp.selectedIndex = Math.max(0, sp.selectedIndex - 1);
    else if (e.key === 'Home') seek(P.t0_ms); else if (e.key === 'End') seek(P.t1_ms);
    else if (e.key === 'Escape') $('modal').style.display = 'none';
  });
  addEventListener('resize', resize);
  const tl = $('tlc'); let drag = false;
  const tlSeek = e => { const r = tl.getBoundingClientRect(); seek(P.t0_ms + (e.clientX - r.left) / r.width * (P.t1_ms - P.t0_ms)); };
  tl.onmousedown = e => { drag = true; tlSeek(e); }; addEventListener('mouseup', () => drag = false);
  addEventListener('mousemove', e => { if (drag) tlSeek(e); });
  const ch = $('chart');
  ch.onmousemove = e => hover(e); ch.onmouseleave = () => { $('tip').style.display = 'none'; hoverPt = null; };
  ch.onclick = () => { if (hoverPt && hoverPt.fill != null) showFill(hoverPt.fill); };
}
function resize() {
  for (const c of [$('chart'), $('tlc')]) { const r = c.getBoundingClientRect(), dpr = devicePixelRatio || 1;
    c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr); }
  if (window.Plotly) Plotly.Plots.resize('histPlot');
  needDraw = true;
}

// ------------------------------------------------------------------ drawing
let yLo = null, yHi = null, hoverPt = null, geo = null;
function draw() {
  const i = Math.max(0, bsearch(F.t, now));
  const k = curDecision();
  const d = new Date(now);
  $('clock').innerHTML = `${fmtT(now)}<small>UTC · ${d.toISOString().slice(0, 10)}</small>`;
  drawTimeline(); drawChart(i, k); drawLadder(i); drawAccount(i); drawDecision(k); drawOrders(i); drawLog(); throttleHist();
}
function drawTimeline() {
  const c = $('tlc'), g = c.getContext('2d'), w = c.width, h = c.height, dpr = devicePixelRatio || 1;
  g.clearRect(0, 0, w, h);
  const X = t => (t - P.t0_ms) / (P.t1_ms - P.t0_ms) * w;
  // mid price sparkline
  let lo = Infinity, hi = -Infinity; const step = Math.max(1, Math.floor(F.n / w));
  for (let r = 0; r < F.n; r += step) { const m = F.mark[r]; if (m > 0) { lo = Math.min(lo, m); hi = Math.max(hi, m); } }
  g.strokeStyle = '#3b4a5e'; g.lineWidth = dpr; g.beginPath();
  for (let r = 0, first = true; r < F.n; r += step) {
    const b = F.bid_px[r * L] / PXS, a = F.ask_px[r * L] / PXS; if (!(b > 0 && a > 0)) continue;
    const y = h - 6 * dpr - ((a + b) / 2 - lo) / (hi - lo || 1) * (h - 12 * dpr);
    if (first) { g.moveTo(X(F.t[r]), y); first = false; } else g.lineTo(X(F.t[r]), y);
  }
  g.stroke();
  g.fillStyle = 'rgba(77,163,255,0.08)'; g.fillRect(0, 0, X(now), h);
  for (const dd of D) { g.fillStyle = '#2c3a4e'; g.fillRect(X(dd.t_ms), h - 7 * dpr, dpr, 7 * dpr); }
  const fl = P.fills;
  for (let j = 0; j < fl.t_ms.length; j++) { g.fillStyle = fl.side[j] > 0 ? C.buy : C.sell; g.fillRect(X(fl.t_ms[j]) - dpr, 0, 2 * dpr, 8 * dpr); }
  g.fillStyle = '#fff'; g.fillRect(X(now) - dpr, 0, 2 * dpr, h);
  g.fillStyle = C.dim; g.font = `${11 * dpr}px Segoe UI`; g.textBaseline = 'middle';
  g.fillText(fmtTs(P.t0_ms), 6 * dpr, h / 2); const e = fmtTs(P.t1_ms); g.fillText(e, w - g.measureText(e).width - 6 * dpr, h / 2);
}
function niceStep(range, n) { const r = range / n, p = Math.pow(10, Math.floor(Math.log10(r))), m = r / p;
  return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p; }
function drawChart(i, k) {
  const c = $('chart'), g = c.getContext('2d'), w = c.width, h = c.height, dpr = devicePixelRatio || 1;
  const winMs = +$('win').value * 60000, right = 92 * dpr, bottom = 24 * dpr, top = 26 * dpr;
  const pw = w - right, ph = h - bottom - top;
  const tR = now + winMs * 0.18, tL = now - winMs * 0.82;      // the area right of "now" stays empty: no future
  const X = t => (t - tL) / (tR - tL) * pw;
  // y range from what is visible up to now
  const i0 = Math.max(0, bsearch(F.t, tL));
  let lo = Infinity, hi = -Infinity;
  for (let r = i0; r <= i; r++) { const b = F.bid_px[r * L], a = F.ask_px[r * L];
    if (b > 0) { lo = Math.min(lo, b); hi = Math.max(hi, b); } if (a > 0) { lo = Math.min(lo, a); hi = Math.max(hi, a); } }
  lo /= PXS; hi /= PXS;
  for (let q = F.ostart[i]; q < F.ostart[i + 1]; q++) { const p = F.o_px[q] / PXS; lo = Math.min(lo, p); hi = Math.max(hi, p); }
  if (F.pos[i] !== 0) { lo = Math.min(lo, F.entry[i]); hi = Math.max(hi, F.entry[i]); }
  if (!isFinite(lo)) { lo = F.mark[i] - 10; hi = F.mark[i] + 10; }
  const pad = Math.max((hi - lo) * 0.12, 4); lo -= pad; hi += pad;
  if (yLo === null || $('win').dataset.last !== $('win').value) { yLo = lo; yHi = hi; $('win').dataset.last = $('win').value; }
  else { const a = playing ? 0.15 : 1; yLo += (lo - yLo) * a; yHi += (hi - yHi) * a; }
  const Y = p => top + (yHi - p) / (yHi - yLo) * ph;
  geo = {X, Y, tL, tR, pw, ph, top, dpr};
  g.fillStyle = '#0d131b'; g.fillRect(0, 0, w, h);
  // heat map, clipped at now
  const H = P.heat, sx0 = (tL - H.t0_ms) / H.dt_ms, sx1 = (now - H.t0_ms) / H.dt_ms;
  const sy0 = (H.p_top - yHi) / H.p_step + 0.5, sy1 = (H.p_top - yLo) / H.p_step + 0.5;
  g.save(); g.beginPath(); g.rect(0, top, Math.min(X(now), pw), ph); g.clip(); g.imageSmoothingEnabled = false; g.globalAlpha = 0.6;
  g.drawImage(heatImg, sx0, sy0, sx1 - sx0, sy1 - sy0, X(tL), Y(yHi), X(now) - X(tL), Y(yLo) - Y(yHi));
  g.restore();
  // grid + axes
  g.font = `${11 * dpr}px Segoe UI`; g.textBaseline = 'middle';
  const ps = niceStep(yHi - yLo, 8);
  for (let p = Math.ceil(yLo / ps) * ps; p <= yHi; p += ps) { const y = Y(p);
    g.fillStyle = 'rgba(255,255,255,0.05)'; g.fillRect(0, y, pw, dpr);
    g.fillStyle = C.dim; g.fillText(pxs(p), pw + 8 * dpr, y); }
  const ts = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600].map(s => s * 1000).find(s => winMs / s <= 10) || 600000;
  g.textAlign = 'center';
  for (let t = Math.ceil(tL / ts) * ts; t <= tR; t += ts) { const x = X(t);
    g.fillStyle = 'rgba(255,255,255,0.04)'; g.fillRect(x, top, dpr, ph);
    g.fillStyle = C.dim; g.fillText(fmtTs(t), x, h - bottom / 2); }
  g.textAlign = 'left';
  g.save(); g.beginPath(); g.rect(0, top, pw, ph); g.clip();
  // decisions
  for (const dd of D) { if (dd.t_ms < tL || dd.t_ms > now) continue; const x = X(dd.t_ms);
    g.strokeStyle = dd.i === k ? 'rgba(199,146,234,0.9)' : 'rgba(199,146,234,0.35)'; g.setLineDash([4 * dpr, 4 * dpr]); g.lineWidth = dpr;
    g.beginPath(); g.moveTo(x, top); g.lineTo(x, top + ph); g.stroke(); g.setLineDash([]);
    g.fillStyle = 'rgba(199,146,234,0.9)'; g.fillText('#' + dd.i, x + 3 * dpr, top + 9 * dpr); }
  // best bid / ask (step lines)
  for (const [col, arr] of [[C.bid, F.bid_px], [C.ask, F.ask_px]]) {
    g.strokeStyle = col; g.lineWidth = 1.6 * dpr; g.beginPath(); let pen = false, py = 0;
    for (let r = i0; r <= i; r++) { const p = arr[r * L] / PXS; const x = Math.max(0, X(F.t[r]));
      if (!(p > 0)) { pen = false; continue; } const y = Y(p);
      if (!pen) { g.moveTo(x, y); pen = true; } else { g.lineTo(x, py); g.lineTo(x, y); } py = y; }
    if (pen) g.lineTo(X(now), py); g.stroke(); }
  // mark
  g.strokeStyle = 'rgba(154,165,181,0.7)'; g.lineWidth = dpr; g.setLineDash([2 * dpr, 3 * dpr]); g.beginPath();
  for (let r = i0, pen = false, py = 0; r <= i; r++) { const x = Math.max(0, X(F.t[r])), y = Y(F.mark[r]);
    if (!pen) { g.moveTo(x, y); pen = true; } else { g.lineTo(x, py); g.lineTo(x, y); } py = y; if (r === i) g.lineTo(X(now), y); }
  g.stroke(); g.setLineDash([]);
  // historical trades
  const j0 = Math.max(0, bsearch(T.t, tL)), j1 = bsearch(T.t, now);
  for (let j = j0; j <= j1; j++) { const r = Math.min(9, 1.5 + 3 * Math.sqrt(T.sz[j] / SZS)) * dpr;
    g.fillStyle = T.side[j] > 0 ? 'rgba(46,204,113,0.45)' : 'rgba(255,92,92,0.45)';
    g.beginPath(); g.arc(X(T.t[j]), Y(T.px[j] / PXS), r, 0, 7); g.fill(); }
  // agent orders (lifetimes up to now)
  for (const o in life) { const L_ = life[o]; if (L_.t1 < tL || L_.t0 > now) continue;
    const x0 = Math.max(0, X(L_.t0)), alive = L_.t1 > now || (L_.last === F.n - 1);
    const x1 = X(Math.min(L_.t1, now)), y = Y(L_.px);
    g.strokeStyle = L_.side > 0 ? C.buy : C.sell; g.lineWidth = 3 * dpr; g.beginPath(); g.moveTo(x0, y); g.lineTo(x1, y); g.stroke();
    g.fillStyle = g.strokeStyle; g.fillRect(x0 - dpr, y - 5 * dpr, 2 * dpr, 10 * dpr); }
  // live orders extend to the price axis with a tag
  for (let q = F.ostart[i]; q < F.ostart[i + 1]; q++) { const y = Y(F.o_px[q] / PXS), col = F.o_side[q] > 0 ? C.buy : C.sell;
    g.strokeStyle = col; g.setLineDash([6 * dpr, 4 * dpr]); g.lineWidth = 1.5 * dpr;
    g.beginPath(); g.moveTo(X(now), y); g.lineTo(pw, y); g.stroke(); g.setLineDash([]);
    const lab = `${opOf[F.o_oid[q]] || ''} ${F.o_side[q] > 0 ? 'BUY' : 'SELL'} ${btc(F.o_rem[q] / SZS)} · ahead ${(F.o_qa[q] / SZS).toFixed(3)}`;
    g.font = `600 ${11 * dpr}px Segoe UI`; const tw = g.measureText(lab).width + 10 * dpr;
    g.fillStyle = col; roundRect(g, X(now) + 6 * dpr, y - 9 * dpr, tw, 18 * dpr, 4 * dpr); g.fill();
    g.fillStyle = '#0b0f14'; g.fillText(lab, X(now) + 11 * dpr, y); g.font = `${11 * dpr}px Segoe UI`; }
  // entry / liquidation
  if (F.pos[i] !== 0) { hline(g, Y(F.entry[i]), C.yellow, 'entry ' + pxs(F.entry[i]), pw, dpr);
    const lq = liqPrice(i); if (lq > yLo && lq < yHi) hline(g, Y(lq), '#e5484d', 'liq ' + pxs(lq), pw, dpr); }
  // fills
  const fl = P.fills; hoverTargets = [];
  for (let j = 0; j < fl.t_ms.length; j++) { if (fl.t_ms[j] < tL || fl.t_ms[j] > now) continue;
    const x = X(fl.t_ms[j]), y = Y(fl.px[j]), up = fl.side[j] > 0, s = 8 * dpr;
    g.fillStyle = up ? C.buy : C.sell; g.strokeStyle = '#fff'; g.lineWidth = 1.2 * dpr; g.beginPath();
    if (up) { g.moveTo(x, y - s); g.lineTo(x - s, y + s * 0.7); g.lineTo(x + s, y + s * 0.7); }
    else { g.moveTo(x, y + s); g.lineTo(x - s, y - s * 0.7); g.lineTo(x + s, y - s * 0.7); }
    g.closePath(); g.fill(); g.stroke(); hoverTargets.push({x, y, fill: j}); }
  g.restore();
  // now line + future area
  const xn = X(now);
  g.fillStyle = 'rgba(11,15,20,0.55)'; g.fillRect(xn, top, pw - xn, ph);
  g.fillStyle = 'rgba(255,255,255,0.85)'; g.fillRect(xn, top, dpr, ph);
  // last price tag on the axis
  const bb = F.bid_px[i * L] / PXS, ba = F.ask_px[i * L] / PXS;
  if (bb > 0) axisTag(g, pw, Y(bb), pxs(bb), C.bid, dpr); if (ba > 0) axisTag(g, pw, Y(ba), pxs(ba), C.ask, dpr);
  g.fillStyle = C.faint; g.font = `${10 * dpr}px Segoe UI`; g.textAlign = 'right';
  g.fillText('no future shown', pw - 6 * dpr, top + ph - 8 * dpr); g.textAlign = 'left';
}
let hoverTargets = [];
function roundRect(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }
function hline(g, y, col, lab, pw, dpr) { g.strokeStyle = col; g.lineWidth = 1.2 * dpr; g.setLineDash([8 * dpr, 4 * dpr]);
  g.beginPath(); g.moveTo(0, y); g.lineTo(pw, y); g.stroke(); g.setLineDash([]);
  g.fillStyle = col; g.font = `600 ${11 * dpr}px Segoe UI`; g.fillText(lab, 8 * dpr, y - 8 * dpr); g.font = `${11 * dpr}px Segoe UI`; }
function axisTag(g, pw, y, txt, col, dpr) { g.fillStyle = col; roundRect(g, pw + 2 * dpr, y - 9 * dpr, 84 * dpr, 18 * dpr, 4 * dpr); g.fill();
  g.fillStyle = '#0b0f14'; g.font = `600 ${11 * dpr}px Segoe UI`; g.fillText(txt, pw + 8 * dpr, y); g.font = `${11 * dpr}px Segoe UI`; }
function liqPrice(i) { const q = Math.abs(F.pos[i]) / SZS, m = F.margin[i], e = F.entry[i], mmr = P.market.mmr;
  return F.pos[i] > 0 ? (q * e - m) / (q * (1 - mmr)) : (m + q * e) / (q * (1 + mmr)); }
function hover(e) {
  if (!geo) return; const r = $('chart').getBoundingClientRect(), dpr = devicePixelRatio || 1;
  const mx = (e.clientX - r.left) * dpr, my = (e.clientY - r.top) * dpr;
  hoverPt = null; let best = 12 * dpr;
  for (const h of hoverTargets) { const d = Math.hypot(h.x - mx, h.y - my); if (d < best) { best = d; hoverPt = h; } }
  const tip = $('tip');
  if (hoverPt) { const f = P.fills, j = hoverPt.fill;
    tip.textContent = `${f.side[j] > 0 ? 'BUY' : 'SELL'} fill · ${f.fill_kind[j]}\n${btc(f.sz[j])} BTC @ ${pxs(f.px[j])}\n${fmtT(f.t_ms[j])} UTC · click for details`;
    $('chart').style.cursor = 'pointer';
  } else { const t = geo.tL + mx / geo.pw * (geo.tR - geo.tL), p = yHi - (my - geo.top) / geo.ph * (yHi - yLo);
    if (mx > geo.pw || t > now) { tip.style.display = 'none'; $('chart').style.cursor = 'default'; return; }
    tip.textContent = `${fmtT(t)} UTC\n${pxs(p)}`; $('chart').style.cursor = 'crosshair'; }
  tip.style.display = 'block'; tip.style.left = (e.clientX - r.left + 14) + 'px'; tip.style.top = (e.clientY - r.top + 10) + 'px';
}

// ------------------------------------------------------------------ ladder
let LR = [];
function buildLadder() {
  const el = $('ladder'); el.innerHTML = '';
  const mk = cls => { const d = document.createElement('div'); d.className = 'lrow ' + cls;
    d.innerHTML = '<div class="bar"></div><span class="p"></span><span class="s"></span><span class="c"></span>'; el.appendChild(d); return d; };
  for (let j = L - 1; j >= 0; j--) LR.push({el: mk('ask'), side: -1, j});
  const sp = document.createElement('div'); sp.id = 'spread'; el.appendChild(sp);
  for (let j = 0; j < L; j++) LR.push({el: mk('bid'), side: 1, j});
  const hdr = document.createElement('div'); hdr.className = 'lrow'; hdr.style.color = 'var(--dim)';
  hdr.innerHTML = '<span>price</span><span class="s" style="color:var(--dim)">size BTC</span><span class="c">cum BTC</span>';
  el.insertBefore(hdr, el.firstChild);
}
function drawLadder(i) {
  let mx = 0; for (let j = 0; j < L; j++) mx = Math.max(mx, F.bid_sz[i * L + j], F.ask_sz[i * L + j]);
  const mine = {}; for (let q = F.ostart[i]; q < F.ostart[i + 1]; q++) mine[F.o_side[q] + ':' + F.o_px[q]] = q;
  const cum = {1: 0, '-1': 0};
  const order = LR.slice(L).concat(LR.slice(0, L).reverse());  // cumulate from the touch outwards
  for (const r of order) {
    const pxA = r.side > 0 ? F.bid_px : F.ask_px, szA = r.side > 0 ? F.bid_sz : F.ask_sz;
    const p = pxA[i * L + r.j], s = szA[i * L + r.j]; const e = r.el;
    if (!(p > 0)) { e.children[1].textContent = '—'; e.children[2].textContent = ''; e.children[3].textContent = ''; e.children[0].style.width = '0';
      e.classList.remove('me'); const t = e.querySelector('.tag'); if (t) t.remove(); continue; }
    cum[r.side] += s;
    e.children[1].textContent = pxs(p / PXS); e.children[2].textContent = (s / SZS).toFixed(4); e.children[3].textContent = (cum[r.side] / SZS).toFixed(3);
    e.children[0].style.width = (mx ? 100 * s / mx : 0) + '%';
    const q = mine[r.side + ':' + p]; let t = e.querySelector('.tag');
    if (q !== undefined) { e.classList.add('me'); if (!t) { t = document.createElement('span'); t.className = 'tag'; e.appendChild(t); }
      t.textContent = `YOU ${btc(F.o_rem[q] / SZS)} · ${(F.o_qa[q] / SZS).toFixed(3)} ahead`; }
    else { e.classList.remove('me'); if (t) t.remove(); }
  }
  const bb = F.bid_px[i * L] / PXS, ba = F.ask_px[i * L] / PXS;
  $('spread').innerHTML = bb > 0 && ba > 0 ? `<span>spread <b>${(ba - bb).toFixed(1)}</b> · ${((ba - bb) / ((ba + bb) / 2) * 1e4).toFixed(2)} bps</span><span>mid <b>${pxs((ba + bb) / 2)}</b></span>`
    : '<span style="color:var(--ask)">one side of the book is empty</span>';
}

// ------------------------------------------------------------------ panels
function drawAccount(i) {
  const pos = F.pos[i] / SZS, mark = F.mark[i], eq = F.equity[i], eq0 = P.config.equity0_usd;
  const upnl = pos !== 0 ? pos * (mark - F.entry[i]) : 0;
  const pill = $('aPos'); pill.className = 'pill ' + (pos > 0 ? 'long' : pos < 0 ? 'short' : 'none');
  pill.textContent = pos > 0 ? `LONG ${btc(pos)} BTC` : pos < 0 ? `SHORT ${btc(-pos)} BTC` : 'FLAT';
  $('aEq').textContent = usd(eq);
  const ei = bsearch(E.t_ms, now), fee = ei >= 0 ? cumFee[ei] : 0, fund = ei >= 0 ? cumFund[ei] : 0;
  const cls = v => v > 0 ? 'pos' : v < 0 ? 'neg' : 'flat';
  const rows = [
    ['P&L since start', `<b class="${cls(eq - eq0)}">${sgn(eq - eq0)} (${((eq / eq0 - 1) * 100).toFixed(3)}%)</b>`],
    ['unrealized P&L', `<b class="${cls(upnl)}">${sgn(upnl)}</b>`],
    ['entry price', `<b>${pos !== 0 ? pxs(F.entry[i]) : '—'}</b>`],
    ['mark price', `<b>${pxs(mark)}</b>`],
    ['liquidation (mark)', `<b>${pos !== 0 ? pxs(liqPrice(i)) : '—'}</b>`],
    ['notional', `<b>${usd(Math.abs(pos) * mark)}</b>`],
    ['leverage', `<b>${F.lev[i]}×</b>`],
    ['position margin', `<b>${usd(F.margin[i])}</b>`],
    ['free balance', `<b>${usd(F.balance[i])}</b>`],
    ['fees paid', `<b class="${fee > 0 ? 'neg' : 'flat'}">${usd(fee, 4)}</b>`],
    ['funding paid', `<b class="${fund > 0 ? 'neg' : fund < 0 ? 'pos' : 'flat'}">${usd(fund, 4)}</b>`]];
  $('acct').innerHTML = rows.map(([a, b]) => `<span>${a}</span>${b}`).join('');
}
function drawDecision(k) {
  if (k < 0) { $('dTtl').textContent = 'Decision · none yet'; $('dAct').textContent = ''; $('dRes').textContent = ''; $('rw').innerHTML = ''; return; }
  const d = D[k];
  $('dTtl').textContent = `Decision #${k} of ${D.length - 1} · ${fmtTs(d.t_ms)}`;
  $('dAct').textContent = `action ${d.action}: ${d.desc}`;
  const evs = []; for (let j = 0; j < E.t_ms.length; j++) if (E.step[j] === k) evs.push(j);
  const placed = evs.filter(j => E.kind[j] === 'place').length, rej = evs.filter(j => E.kind[j] === 'reject');
  const nf = evs.filter(j => E.kind[j] === 'fill').length;
  const arrive = d.t_ms + P.config.action_latency_ms, done = now >= d.t_ms + P.config.decision_interval_ms;
  let res = `observed at ${fmtT(d.obs_t_ms)} · reaches the exchange ${fmtT(arrive)}`;
  if (now >= arrive) res += ` · ${placed} placed, ${nf} fills${rej.length ? ', rejected: ' + rej.map(j => E.reason[j]).join(', ') : ''}`;
  if (S.lev_reject[k] && now >= arrive) res += ' · leverage change refused (needs more margin than free)';
  if (now >= arrive && S.est_px[k] > 0) res += ` · estimated best ${pxs(S.est_px[k])} for ${btc(S.est_sz[k])}${S.est_wide[k] ? ' (wider calibration group)' : ''}`;
  if (now >= arrive && S.unverified_btc[k] > 0) res += ` · ${btc(S.unverified_btc[k])} from replay depth (unverified)`;
  if (now >= arrive && S.data_limited[k]) res += ` · DATA LIMIT: ${S.data_limit[k]} — the episode ends here (no exchange reject, no forced close)`;
  $('dRes').textContent = res;
  if (!done) { $('rw').innerHTML = `<span style="color:var(--faint)">reward known at ${fmtTs(d.t_ms + P.config.decision_interval_ms)}</span>`; return; }
  const cls = v => v > 0 ? 'pos' : v < 0 ? 'neg' : 'flat';
  let h = '<table>';
  for (const [n, v] of Object.entries(P.rewards)) h += `<tr><td>reward <b>${n}</b></td><td class="${cls(v[k])}">${(+v[k]).toFixed(6)}</td></tr>`;
  for (const [n, v] of Object.entries(P.components)) h += `<tr><td style="color:var(--dim)">${n.replace(/_/g, ' ')}</td><td>${sgn(+v[k], 4)}</td></tr>`;
  $('rw').innerHTML = h + '</table>';
}
function drawOrders(i) {
  const a = F.ostart[i], b = F.ostart[i + 1];
  if (a === b) { $('orders').innerHTML = '<span style="color:var(--faint)">none</span>'; return; }
  const bb = F.bid_px[i * L], ba = F.ask_px[i * L];
  let h = '<table><tr style="color:var(--dim)"><td>order</td><td class="r">price</td><td class="r">size</td><td class="r">ahead</td><td class="r">age</td></tr>';
  for (let q = a; q < b; q++) { const o = F.o_oid[q], s = F.o_side[q];
    h += `<tr><td style="color:${s > 0 ? C.buy : C.sell}">#${o} ${life[o] ? life[o].op : ''} ${s > 0 ? 'BUY' : 'SELL'}</td><td class="r">${pxs(F.o_px[q] / PXS)}</td>` +
      `<td class="r">${btc(F.o_rem[q] / SZS)}</td><td class="r">${(F.o_qa[q] / SZS).toFixed(3)}</td><td class="r">${life[o] ? ((now - life[o].t0) / 1000).toFixed(0) + 's' : ''}</td></tr>`; }
  $('orders').innerHTML = h + '</table>';
}
let logRows = [];
function buildLog() {
  let h = '<table>';
  for (let j = 0; j < E.t_ms.length; j++) {
    const k = E.kind[j], s = E.side[j] > 0 ? 'BUY' : E.side[j] < 0 ? 'SELL' : '';
    const col = k === 'fill' || k === 'liquidation' ? (E.side[j] > 0 ? C.buy : C.sell) : k === 'reject' ? C.ask : C.dim;
    let det = '';
    if (k === 'fill') det = `${btc(E.sz[j])} @ ${pxs(E.px[j])} · ${['taker', 'queue', 'trade-through', 'snapshot cross', 'liquidation'][E.fill_kind[j]]}`;
    else if (k === 'place') det = `${{3: 'GTC', 4: 'ALO', 5: 'IOC'}[E.fill_kind[j]]} ${btc(E.sz[j])} @ ${pxs(E.px[j])}`;
    else if (k === 'reject') det = E.reason[j];
    else if (k === 'ioc_expire' && E.code[j] === 3) det = `data limit: ${btc(E.sz[j])} not executable from the data`;
    else if (k === 'cancel' || k === 'ioc_expire') det = `${btc(E.sz[j])} @ ${pxs(E.px[j])}`;
    else if (k === 'funding') det = `${usd(E.fee[j], 4)}`;
    else if (k === 'liquidation') det = `${btc(E.sz[j])} @ ${pxs(E.px[j])}`;
    h += `<tr data-j="${j}" class="${k === 'fill' || k === 'liquidation' ? 'fill' : ''}"><td style="color:var(--dim)">${fmtT(E.t_ms[j])}</td>` +
      `<td style="color:${col};font-weight:600">${k.replace('_', ' ')} ${s.toLowerCase()}</td><td style="color:var(--dim)">${E.oid[j] >= 0 ? '#' + E.oid[j] : ''}</td><td>${det}</td></tr>`;
  }
  $('log').innerHTML = h + '</table>';
  logRows = [...$('log').querySelectorAll('tr')];
  $('log').onclick = e => { const tr = e.target.closest('tr.fill'); if (!tr) return; const j = +tr.dataset.j;
    const fi = P.fills.event_idx.indexOf(E.idx[j]); if (fi >= 0) showFill(fi); };
}
let lastLog = -2;
function drawLog() {
  const ei = bsearch(E.t_ms, now); if (ei === lastLog) return; lastLog = ei;
  logRows.forEach((r, j) => { r.classList.toggle('future', j > ei); r.classList.toggle('cur', j === ei); });
  $('log').scrollTop = $('log').scrollHeight;   // newest event at the bottom, later events hidden
}
function queueBefore(j) {     // the order's queue position in the last engine state before the fill time
  const f = P.fills; let r = bsearch(F.t, f.t_ms[j]); while (r >= 0 && F.t[r] >= f.t_ms[j]) r--;
  if (r < 0) return '—';
  for (let q = F.ostart[r]; q < F.ostart[r + 1]; q++) if (F.o_oid[q] === f.oid[j]) return btc(F.o_qa[q] / SZS) + ' BTC';
  return '—';
}
function showFill(j) {
  const f = P.fills;
  $('mT').innerHTML = `<span style="color:${f.side[j] > 0 ? C.buy : C.sell}">${f.side[j] > 0 ? 'BUY' : 'SELL'}</span> fill · ${f.fill_kind[j].replace(/_/g, ' ')}`;
  const rows = [['engine event id', '#' + f.event_idx[j]], ['time (UTC)', new Date(f.t_ms[j]).toISOString().replace('T', ' ').replace('Z', '')],
    ['price', pxs(f.px[j])], ['size', btc(f.sz[j]) + ' BTC'], ['notional', usd(f.px[j] * f.sz[j])], ['fee', usd(f.fee[j], 4)],
    ['queue ahead before this trade', f.fill_kind[j] === 'maker_queue' ? queueBefore(j) : 'n/a (' + f.fill_kind[j].replace(/_/g, ' ') + ')'],
    ['queue ahead at the fill', f.fill_kind[j] === 'maker_queue' ? btc(f.queue_ahead[j]) + ' BTC' : 'n/a'],
    ['order', f.oid[j] >= 0 ? '#' + f.oid[j] + ' ' + (opOf[f.oid[j]] || '') : '—'],
    ['historical trade id', f.hist_tid[j] >= 0 ? f.hist_tid[j] : '—'], ['decision', '#' + f.step[j]]];
  $('mKV').innerHTML = rows.map(([a, b]) => `<span>${a}</span><b>${b}</b>`).join('');
  $('modal').style.display = 'flex'; setPlay(false); seek(f.t_ms[j]);
}

// ------------------------------------------------------------------ Plotly history
function buildHist() {
  const step = Math.max(1, Math.floor(F.n / 3000)), tx = [], eq = [], ps = [];
  for (let r = 0; r < F.n; r += step) { tx.push(new Date(F.t[r]).toISOString().slice(0, 23)); eq.push(F.equity[r]); ps.push(F.pos[r] / SZS); }
  const dx = D.map((d, k) => new Date(S.t_after_ms[k]).toISOString().slice(0, 23));
  const pal = ['#c792ea', '#f6d55c', '#4da3ff', '#2ecc71'];
  const tr = [
    {x: tx, y: eq, name: 'equity', type: 'scatter', mode: 'lines', line: {color: '#e6edf3', width: 1.5}, xaxis: 'x', yaxis: 'y'},
    {x: tx, y: ps, name: 'position BTC', type: 'scatter', mode: 'lines', line: {color: '#4da3ff', width: 1.3, shape: 'hv'},
     fill: 'tozeroy', fillcolor: 'rgba(77,163,255,0.12)', xaxis: 'x', yaxis: 'y2'}];
  Object.entries(P.rewards).forEach(([n, v], q) => tr.push({x: dx, y: v, name: 'reward ' + n, type: 'bar', marker: {color: pal[q % pal.length]},
    xaxis: 'x', yaxis: 'y3', hovertemplate: '%{y:.6f}<extra>' + n + '</extra>'}));
  const ax = {gridcolor: '#1e2733', zerolinecolor: '#2a3646', color: '#7d8a9c', tickfont: {size: 10}};
  const lay = {paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: {color: '#d7dee8', size: 11}, barmode: 'group',
    margin: {l: 64, r: 14, t: 4, b: 22}, showlegend: true, legend: {orientation: 'h', x: 1, xanchor: 'right', y: 1.08, font: {size: 10}},
    hovermode: 'x unified', hoverlabel: {bgcolor: '#121821', bordercolor: '#3a4a60'},
    xaxis: {...ax, anchor: 'y3', type: 'date', tickformat: '%H:%M', range: [new Date(P.t0_ms).toISOString(), new Date(P.t1_ms).toISOString()], fixedrange: true},
    yaxis: {...ax, domain: [0.68, 1], title: {text: 'equity $', font: {size: 10}}},
    yaxis2: {...ax, domain: [0.36, 0.64], title: {text: 'pos BTC', font: {size: 10}}},
    yaxis3: {...ax, domain: [0, 0.32], title: {text: 'reward', font: {size: 10}}},
    shapes: [{type: 'rect', xref: 'x', yref: 'paper', x0: 0, x1: 0, y0: 0, y1: 1, fillcolor: '#121821', line: {width: 0}, layer: 'above'},
             {type: 'line', xref: 'x', yref: 'paper', x0: 0, x1: 0, y0: 0, y1: 1, line: {color: '#ffffff', width: 1}, layer: 'above'}]};
  Plotly.newPlot('histPlot', tr, lay, {displayModeBar: false, responsive: true});
  $('histPlot').on('plotly_click', ev => { const x = ev.points[0].x; setPlay(false); seek(Date.parse(x + 'Z')); });
}
function throttleHist() {
  const t = performance.now(); if (playing && t - histTimer < 250) return; histTimer = t;
  const x = new Date(now).toISOString().slice(0, 23), e = new Date(P.t1_ms + 1000).toISOString().slice(0, 23);
  Plotly.relayout('histPlot', {'shapes[0].x0': x, 'shapes[0].x1': e, 'shapes[1].x0': x, 'shapes[1].x1': x});
}
init().catch(err => { document.body.innerHTML = '<pre style="color:#ff5c5c;padding:20px">' + err.stack + '</pre>'; });
</script></body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.render")
    ap.add_argument("--run", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--recomputed", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    p = render(Path(a.run), a.trace, Path(a.out), a.recomputed)
    print(json.dumps({"out": a.out, "engine_states": p["frames"]["n"], "trades": p["tape"]["n"],
                      "fills": len(p["fills"]["t_ms"]), "decisions": len(p["decisions"]),
                      "reward_versions": list(p["rewards"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
