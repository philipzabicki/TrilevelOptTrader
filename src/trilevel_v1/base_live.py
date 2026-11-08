"""BASE live adapter: bounded public Hyperliquid feed recording (no orders, no account), a deterministic engine that
turns received messages into committed minutes + BASE features, replay of the recording, checkpoint/restart and the
history/live comparisons (docs/base_features_contract.md, section live).

Canonical live candle = aggregation of the public `trades` stream (deduplicated by (coin, tid, time), trades with
the liquidator vault as a party excluded), i.e. the same trade set as the historical market bars (book trades incl.
on-book liquidations). The `candle` channel is recorded for comparison only: its OHLC excludes liquidation fills
(measured on the API window, docs/sources.md), so it is not the canonical OHLC.

Commit rule (technical source setting, not optimised): minute m is committed at the first engine step with local
time >= bar_end(m) + commit_delay_s. It is complete only if the trades subscription was active since before the
minute started (no reconnect in between); otherwise it is committed as a missing minute. A complete minute without
trades is a confirmed no-trade minute. Trades of an already committed minute are never applied: an identical key is
a duplicate (ignored), a new key is logged as a late correction. The engine is driven only by recorded messages and
recorded commit ticks, so a replay of the recording reproduces the online output exactly."""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import orjson
import polars as pl

from hlhist.parsers import to_e8

from . import base_features as bf

log = logging.getLogger(__name__)
UTC = timezone.utc
MS = 1_000_000


def live_root(cfg: dict) -> Path:
    return bf.output_root(cfg).parent / "live"


# ------------------------------------------------------------------------------------------------ engine
class LiveEngine:
    def __init__(self, cfg: dict):
        lc = cfg["live"]
        self.cfg = cfg
        self.commit_delay_ns = int(round(lc["commit_delay_s"] * bf.NS_S))
        self.excluded = set(lc["excluded_parties"])
        self.retain = int(lc["committed_tid_retention_minutes"])
        self.funding_stale_ns = int(3 * lc["funding_poll_s"] * bf.NS_S)
        self.hourly_since_ns = int(bf.utc(cfg["funding"]["hourly_schedule_since"]).timestamp()) * bf.NS_S
        self.max_age_s = cfg["oracle_basis"]["max_age_s"]
        self.state = bf.BaseState(code_id=bf.code_id(), series_note="live cold start: the first committed minute "
                                  "starts a new observed series (no checkpoint context)")
        self.sub_since: int | None = None     # rt of the active trades subscription ack
        self.next_minute: int | None = None   # next minute (epoch minutes) to commit
        self.start_minute: int | None = None  # minute in progress at the first message (incomplete by definition)
        self.last_rt = 0
        self.pending: dict[int, dict] = {}     # minute -> {"keys": {key: (px, sz, side)}, "trades": [...]}
        self.committed_keys: dict[int, set] = {}
        self.funding: dict[int, list] = {}     # record time ms -> [rate_str, first_seen_rt]
        self.funding_ok_rt: int | None = None
        self.ctx: list | None = None           # [rt, oraclePx, markPx]
        self.ctx_hist: list = []               # (rt, oraclePx) for the basis probe
        self.predicted: list | None = None     # [rt, nextFundingTime ms]
        self.counters = {"trades_seen": 0, "duplicates": 0, "conflicts": 0, "late_corrections": 0,
                         "excluded_party_trades": 0, "commits": 0}
        self.out: list[dict] = []              # committed rows (online output)
        self.events: list[dict] = []           # corrections / conflicts / checks

    # -- messages
    def feed(self, rec: dict) -> None:
        rt = int(rec["rt"])
        ch = rec["ch"]
        if self.next_minute is None:
            self.next_minute = self.start_minute = rt // bf.NS_MIN
        self.advance(rt)
        if ch == "trades":
            for tr in rec["data"]:
                self._trade(tr, rt)
        elif ch == "sub_trades":
            self.sub_since = rt
        elif ch in ("close", "error"):
            self.sub_since = None
        elif ch == "activeAssetCtx":
            if self.ctx is None or rt >= self.ctx[0]:
                c = rec["data"]["ctx"]
                self.ctx = [rt, c.get("oraclePx"), c.get("markPx")]
                if not self.ctx_hist or rt > self.ctx_hist[-1][0]:
                    self.ctx_hist.append((rt, c.get("oraclePx")))
        elif ch == "rest_fundingHistory":
            for r in rec["data"]:
                t = int(r["time"])
                if t not in self.funding:
                    self.funding[t] = [r["fundingRate"], rt]
                elif self.funding[t][0] != r["fundingRate"]:
                    self.events.append({"kind": "funding_record_changed", "time": t, "rt": rt})
            self.funding_ok_rt = max(self.funding_ok_rt or 0, rt)
        elif ch == "rest_predictedFundings":
            for coin, venues in rec["data"]:
                if coin == "BTC":
                    for v, d in venues:
                        if v == "HlPerp" and (self.predicted is None or rt >= self.predicted[0]):
                            self.predicted = [rt, int(d["nextFundingTime"])]
        # candle / l2Book / tick: no state (candle and book are comparison inputs; ticks only advance the clock)

    def _trade(self, tr: dict, rt: int) -> None:
        self.counters["trades_seen"] += 1
        if tr.get("coin") != "BTC":
            return
        if tr.get("sys"):
            self.counters["excluded_party_trades"] += 1
            return
        t = int(tr["time"])
        m = t // 60_000
        key = (int(tr["tid"]), t)
        val = (tr["px"], tr["sz"], tr["side"])
        if m in self.committed_keys:
            if key in self.committed_keys[m]:
                self.counters["duplicates"] += 1
            else:
                self.counters["late_corrections"] += 1
                self.events.append({"kind": "late_trade_after_commit", "minute": m, "tid": key[0], "time": t,
                                    "rt": rt, "lag_after_bar_end_ms": (rt - (m + 1) * bf.NS_MIN) / MS})
            return
        if self.start_minute is not None and m < self.start_minute:   # before the session (e.g. a subscribe snapshot)
            self.counters["pre_start_trades"] = self.counters.get("pre_start_trades", 0) + 1
            return
        if self.next_minute is not None and m < self.next_minute:   # minute committed before any key was kept
            self.counters["late_corrections"] += 1
            self.events.append({"kind": "late_trade_after_commit", "minute": m, "tid": key[0], "time": t, "rt": rt,
                                "lag_after_bar_end_ms": (rt - (m + 1) * bf.NS_MIN) / MS})
            return
        p = self.pending.setdefault(m, {"keys": {}, "trades": []})
        if key in p["keys"]:
            if p["keys"][key] == val:
                self.counters["duplicates"] += 1
            else:
                self.counters["conflicts"] += 1
                self.events.append({"kind": "conflicting_duplicate", "minute": m, "tid": key[0], "rt": rt})
            return
        p["keys"][key] = val
        p["trades"].append([t, to_e8(tr["px"]), to_e8(tr["sz"]), tr["side"], rt])

    # -- commits
    def would_commit(self, rt: int) -> bool:
        rt = max(rt, self.last_rt)
        return self.next_minute is not None and (self.next_minute + 1) * bf.NS_MIN + self.commit_delay_ns <= rt

    def advance(self, rt: int) -> int:
        rt = max(rt, self.last_rt)
        self.last_rt = rt
        n = 0
        while self.next_minute is not None and (self.next_minute + 1) * bf.NS_MIN + self.commit_delay_ns <= rt:
            self._commit(self.next_minute, rt)
            self.next_minute += 1
            n += 1
        return n

    def _commit(self, m: int, rt: int) -> None:
        ms_ns = m * bf.NS_MIN
        complete = self.sub_since is not None and self.sub_since <= ms_ns
        p = self.pending.pop(m, {"keys": {}, "trades": []})
        tr = sorted(p["trades"], key=lambda x: (x[0], x[4]))   # exchange time, then arrival order (stable)
        row = {"minute_start_ns": ms_ns, "committed_at_ns": rt, "complete": complete, "trades": len(tr)}
        o = h = lo = c = v = np.nan
        has_minute = has_candle = False
        vol_e8 = tb_e8 = 0
        if complete and tr:
            px = [x[1] for x in tr]
            o, h, lo, c = (float(np.float64(q) / 1e8) for q in (px[0], max(px), min(px), px[-1]))
            vol_e8 = int(sum(x[2] for x in tr))
            tb_e8 = int(sum(x[2] for x in tr if x[3] == "B"))
            v = float(np.float64(vol_e8) / 1e8)
            has_minute = has_candle = True
            row["max_arrival_lag_ms"] = max((x[4] - x[0] * MS) / MS for x in tr)
        elif complete:
            v = 0.0
            has_minute = True
        feats = self.state.update_closed_candle(ms_ns, o, h, lo, c, v, has_minute, has_candle, committed_at_ns=rt)
        row.update(open=o if has_candle else None, high=h if has_candle else None, low=lo if has_candle else None,
                   close=c if has_candle else None, volume_btc=v if has_minute else None,
                   volume_btc_e8=vol_e8 if has_minute else None, taker_buy_volume_btc_e8=tb_e8 if has_minute else None,
                   trade_count=len(tr) if has_minute else None, has_minute=has_minute, has_candle=has_candle)
        row["features"] = {k: feats[k] for k in (*bf.CANDLE_FLOAT, "signed_candle_streak", "input_state")}
        row["view_at_commit"] = self.state.features_at(rt)
        row["view_at_bar_end"] = self.state.features_at(ms_ns + bf.NS_MIN)   # before the commit: not available
        row["ext"] = self._ext(rt, feats["input_state"], row, c)
        self.committed_keys[m] = set(p["keys"])
        for old in [k for k in self.committed_keys if k < m - self.retain]:
            del self.committed_keys[old]
        self.counters["commits"] += 1
        self.out.append(row)

    def _ext(self, d: int, input_state: str, row: dict, close: float) -> dict:
        code = {v: k for k, v in bf.INPUT_STATES.items()}[input_state]
        ltc, imb = bf.trade_extensions(np.array([code]), np.array([row["trade_count"] or 0]),
                                       np.array([row["volume_btc_e8"] or 0]), np.array([row["taker_buy_volume_btc_e8"] or 0]))
        ts = sorted(self.funding)
        avail = np.maximum.accumulate(np.array([self.funding[t][1] for t in ts], np.int64)) if ts else np.zeros(0, np.int64)
        known = (self.funding_ok_rt is not None and d - self.funding_ok_rt <= self.funding_stale_ns)
        fr = bf.last_known(np.array([d]), avail, np.array([float(self.funding[t][0]) for t in ts]),
                           None)[0] if ts and known else np.nan
        ttnf = bf.time_to_next_funding(np.array([d]), self.hourly_since_ns)[0]
        out = {"log_trade_count_1m": _f(ltc[0]), "taker_imbalance_1m": _f(imb[0]),
               "last_known_funding_rate": _f(fr), "time_to_next_funding_seconds": _f(ttnf)}
        if self.predicted is not None:
            out["predicted_next_funding_ms"] = self.predicted[1]
            out["rule_next_funding_ms"] = int((d // bf.NS_HOUR + 1) * bf.NS_HOUR // MS)
        if self.ctx_hist:
            sn = np.array([x[0] for x in self.ctx_hist], np.int64)
            px = np.array([float(x[1]) if x[1] else np.nan for x in self.ctx_hist])
            b, age = bf.oracle_basis(np.array([d]), np.array([close]), np.array([input_state == "candle"]), sn, px,
                                     self.max_age_s)
            out["probe_perp_oracle_log_basis"] = _f(b[0])
            out["probe_oracle_age_s"] = _f(age[0])
        return out

    # -- checkpoint
    def to_json(self) -> dict:
        return {"state": self.state.to_json(), "sub_since": self.sub_since, "next_minute": self.next_minute,
                "start_minute": self.start_minute,
                "last_rt": self.last_rt,
                "pending": {str(m): {"keys": [[list(k), list(v)] for k, v in p["keys"].items()], "trades": p["trades"]}
                            for m, p in self.pending.items()},
                "committed_keys": {str(m): [list(k) for k in ks] for m, ks in self.committed_keys.items()},
                "funding": {str(t): v for t, v in self.funding.items()}, "funding_ok_rt": self.funding_ok_rt,
                "ctx": self.ctx, "ctx_hist": self.ctx_hist, "predicted": self.predicted,
                "counters": self.counters, "code_id": bf.code_id()}

    @classmethod
    def from_json(cls, cfg: dict, d: dict) -> "LiveEngine":
        if d["code_id"] != bf.code_id():
            raise RuntimeError("checkpoint written by another BASE code version")
        d = copy.deepcopy(d)   # the engine must never share mutable state with the checkpoint object
        e = cls(cfg)
        e.state = bf.BaseState.from_json(d["state"])
        e.sub_since, e.next_minute, e.last_rt = d["sub_since"], d["next_minute"], d["last_rt"]
        e.start_minute = d["start_minute"]
        e.pending = {int(m): {"keys": {tuple(k): tuple(v) for k, v in p["keys"]}, "trades": p["trades"]}
                     for m, p in d["pending"].items()}
        e.committed_keys = {int(m): {tuple(k) for k in ks} for m, ks in d["committed_keys"].items()}
        e.funding = {int(t): v for t, v in d["funding"].items()}
        e.funding_ok_rt, e.ctx, e.predicted = d["funding_ok_rt"], d["ctx"], d["predicted"]
        e.ctx_hist = [tuple(x) for x in d["ctx_hist"]]
        e.counters = dict(d["counters"])
        return e


def _f(x) -> float | None:
    x = float(x)
    return None if np.isnan(x) else x


# ------------------------------------------------------------------------------------------------ recorder
def _strip_trades(data: list, excluded: set) -> list:
    """Keep only what the engine and the semantic checks need; user addresses are dropped (only a party flag)."""
    return [{"coin": t["coin"], "side": t["side"], "px": t["px"], "sz": t["sz"], "time": t["time"], "tid": t["tid"],
             "sys": bool(set(t.get("users") or ()) & excluded)} for t in data]


def _strip_book(data: dict) -> dict:
    bid, ask = data["bbo"]
    return {"time": data["time"], "bid": bid["px"] if bid else None, "ask": ask["px"] if ask else None}


async def record(cfg: dict, seconds: int, out_dir: Path) -> dict:
    """Bounded recording of the public feed (trades, candle, activeAssetCtx, l2Book top) + REST polls of
    fundingHistory / predictedFundings, with the online engine running on the same message sequence."""
    import requests
    import websockets
    lc = cfg["live"]
    seconds = min(int(seconds), int(lc["max_connect_s"]))
    excluded = set(lc["excluded_parties"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_f = open(out_dir / "recording.jsonl", "wb")
    q: asyncio.Queue = asyncio.Queue()
    tj = time.perf_counter()
    bf.BaseState().update_closed_candle(0, 1.0, 1.0, 1.0, 1.0, 1.0)   # JIT / cache load before connecting
    jit_s = time.perf_counter() - tj
    eng = LiveEngine(cfg)
    t_end = time.time() + seconds
    timing = []
    sess = requests.Session()

    def post(payload):
        sent = time.time_ns()
        r = sess.post(lc["info_url"], json=payload, timeout=20)
        return sent, time.time_ns(), r.headers.get("Date"), r.json()

    async def rest_loop():
        last_f = last_p = 0.0
        while time.time() < t_end:
            now = time.time()
            s_in_hour = now % 3600
            near = s_in_hour > 3590 or s_in_hour < 120    # dense polling around a settlement
            if now - last_f >= (3 if near else lc["funding_poll_s"]):
                last_f = now
                try:
                    sent, rt, date, data = await asyncio.to_thread(post, {
                        "type": "fundingHistory", "coin": "BTC", "startTime": int(now * 1000) - 3 * 3_600_000})
                    await q.put({"rt": rt, "ch": "rest_fundingHistory", "sent": sent, "http_date": date, "data": data})
                except Exception as ex:   # network: recorded, the value goes stale (null) by the staleness rule
                    await q.put({"rt": time.time_ns(), "ch": "rest_error", "what": "fundingHistory", "err": repr(ex)})
            if now - last_p >= lc["predicted_poll_s"]:
                last_p = now
                try:
                    sent, rt, date, data = await asyncio.to_thread(post, {"type": "predictedFundings"})
                    btc = [x for x in data if x[0] == "BTC"]
                    await q.put({"rt": rt, "ch": "rest_predictedFundings", "sent": sent, "http_date": date, "data": btc})
                except Exception as ex:
                    await q.put({"rt": time.time_ns(), "ch": "rest_error", "what": "predictedFundings", "err": repr(ex)})
            await asyncio.sleep(0.5)

    async def ws_loop():
        while time.time() < t_end:
            try:
                async with websockets.connect(lc["ws_url"], max_size=2 ** 24, open_timeout=20) as ws:
                    await q.put({"rt": time.time_ns(), "ch": "open"})
                    for sub in ({"type": "trades", "coin": "BTC"}, {"type": "candle", "coin": "BTC", "interval": "1m"},
                                {"type": "activeAssetCtx", "coin": "BTC"}, {"type": "bbo", "coin": "BTC"}):
                        await ws.send(json.dumps({"method": "subscribe", "subscription": sub}))
                    async def pinger():
                        while True:
                            await asyncio.sleep(30)
                            await ws.send(json.dumps({"method": "ping"}))

                    async def stopper():
                        await asyncio.sleep(max(0.0, t_end - time.time()))
                        await ws.close()
                    tasks = [asyncio.create_task(pinger()), asyncio.create_task(stopper())]
                    try:
                        async for raw in ws:      # no recv() cancellation: messages are never dropped
                            rt = time.time_ns()
                            msg = orjson.loads(raw)
                            ch = msg.get("channel")
                            if ch == "subscriptionResponse":
                                st = msg["data"]["subscription"]["type"]
                                await q.put({"rt": rt, "ch": f"sub_{st}"})
                            elif ch == "trades":
                                await q.put({"rt": rt, "ch": "trades", "data": _strip_trades(msg["data"], excluded)})
                            elif ch == "candle":
                                await q.put({"rt": rt, "ch": "candle", "data": msg["data"]})
                            elif ch == "activeAssetCtx":
                                await q.put({"rt": rt, "ch": "activeAssetCtx", "data": msg["data"]})
                            elif ch == "bbo":
                                await q.put({"rt": rt, "ch": "bbo", "data": _strip_book(msg["data"])})
                            elif ch != "pong":
                                await q.put({"rt": rt, "ch": "other", "data": str(raw)[:300]})
                    finally:
                        for t in tasks:
                            t.cancel()
                    await q.put({"rt": time.time_ns(), "ch": "close", "why": "budget"})
            except Exception as ex:
                if time.time() >= t_end - 0.05:   # our own budget stop closed the socket
                    await q.put({"rt": time.time_ns(), "ch": "close", "why": "budget"})
                    break
                await q.put({"rt": time.time_ns(), "ch": "error", "err": repr(ex)[:300]})
                await asyncio.sleep(1.0)

    async def tick_loop():
        while time.time() < t_end + 0.5:
            await q.put({"rt": time.time_ns(), "ch": "tick"})
            await asyncio.sleep(0.25)

    async def consumer():
        while True:
            rec = await q.get()
            if rec is None:
                break
            if rec["ch"] == "tick" and not eng.would_commit(rec["rt"]):
                continue   # a tick that would commit nothing is neither fed nor recorded (no state change)
            before = eng.counters["commits"]
            t0 = time.perf_counter_ns()
            eng.feed(rec)
            dt = time.perf_counter_ns() - t0
            rec_f.write(orjson.dumps(rec) + b"\n")
            if eng.counters["commits"] > before:
                timing.append({"ch": rec["ch"], "commits": eng.counters["commits"] - before, "engine_ns": dt})
    cons = asyncio.create_task(consumer())
    started = datetime.now(UTC).isoformat()
    await asyncio.gather(ws_loop(), rest_loop(), tick_loop())
    await q.put(None)
    await cons
    rec_f.close()
    # online output + checkpoint of the online engine
    (out_dir / "online.jsonl").write_bytes(b"".join(orjson.dumps(r) + b"\n" for r in eng.out))
    (out_dir / "online_events.json").write_bytes(orjson.dumps(eng.events))
    (out_dir / "online_checkpoint.json").write_bytes(orjson.dumps(eng.to_json()))
    summary = {"started_at": started, "ended_at": datetime.now(UTC).isoformat(), "budget_s": seconds,
               "jit_warmup_s": round(jit_s, 4),
               "commits": eng.counters["commits"], "counters": eng.counters, "commit_timing": timing,
               "committed": [{"minute": datetime.fromtimestamp(r["minute_start_ns"] / 1e9, UTC).isoformat(),
                              "state": r["features"]["input_state"], "trades": r["trades"]} for r in eng.out]}
    # later snapshot of the same minutes (comparison only, never fed to the engine)
    await asyncio.sleep(5)
    if eng.out:
        t0 = eng.out[0]["minute_start_ns"] // MS
        t1 = eng.out[-1]["minute_start_ns"] // MS + 60_000
        sent, rt, date, snap = post({"type": "candleSnapshot", "req": {"coin": "BTC", "interval": "1m",
                                                                         "startTime": t0, "endTime": t1}})
        (out_dir / "snapshot_after.json").write_bytes(orjson.dumps({"rt": rt, "http_date": date, "data": snap}))
    (out_dir / "summary.json").write_bytes(orjson.dumps(summary, option=orjson.OPT_INDENT_2))
    return summary


# ------------------------------------------------------------------------------------------------ replay / compare
def read_recording(path: Path) -> list[dict]:
    return [orjson.loads(x) for x in path.read_bytes().splitlines() if x]


def replay(cfg: dict, recs: list[dict], engine: LiveEngine | None = None) -> LiveEngine:
    e = engine or LiveEngine(cfg)
    for r in recs:
        e.feed(r)
    return e


def _rows_equal(a: list[dict], b: list[dict]) -> bool:
    return orjson.dumps(a) == orjson.dumps(b)


def compare(cfg: dict, d: Path) -> dict:
    recs = read_recording(d / "recording.jsonl")
    online = [orjson.loads(x) for x in (d / "online.jsonl").read_bytes().splitlines() if x]
    out: dict = {"session": d.name, "messages": len(recs), "online_commits": len(online)}
    # 1. replay of the received messages reproduces the online output exactly
    t = time.perf_counter()
    rep = replay(cfg, recs)
    out["replay_s"] = round(time.perf_counter() - t, 4)
    out["replay_equals_online"] = _rows_equal(rep.out, online)
    # 2. batch BASE over the same committed inputs (kernel batch path + calendar + extension functions)
    if online:
        b = pl.DataFrame({
            "minute_start": pl.Series([r["minute_start_ns"] for r in online]).cast(pl.Datetime("ns", "UTC")).cast(bf.TS),
            **{k: pl.Series([r[k] for r in online], dtype=pl.Float64) for k in ("open", "high", "low", "close", "volume_btc")},
            "status": pl.Series(["trades" if r["has_candle"] else "no_trades_confirmed" if r["has_minute"] else "source_gap"
                                 for r in online]),
            "quality": pl.Series(["valid" if r["has_candle"] else "no_trades_confirmed" if r["has_minute"] else "source_gap"
                                  for r in online])})
        st = bf.BaseState()
        inp = bf.bar_inputs(b)
        res = bf.run_kernel(inp, st)
        dec = np.array([r["committed_at_ns"] for r in online], np.int64)
        core = bf.core_frame(inp, res, dec)
        diffs = {}
        for k in (*bf.CANDLE_FLOAT, "signed_candle_streak", "input_state"):
            diffs[k] = core[k].to_list() == [r["features"][k] for r in online]
        for k in bf.CALENDAR:
            diffs[k] = core[k].to_list() == [r["view_at_commit"][k] for r in online]
        ltc, imb = bf.trade_extensions(res["state"], np.array([r["trade_count"] or 0 for r in online]),
                                       np.array([r["volume_btc_e8"] or 0 for r in online]),
                                       np.array([r["taker_buy_volume_btc_e8"] or 0 for r in online]))
        diffs["log_trade_count_1m"] = [_f(x) for x in ltc] == [r["ext"]["log_trade_count_1m"] for r in online]
        diffs["taker_imbalance_1m"] = [_f(x) for x in imb] == [r["ext"]["taker_imbalance_1m"] for r in online]
        ttnf = bf.time_to_next_funding(dec, int(bf.utc(cfg["funding"]["hourly_schedule_since"]).timestamp()) * bf.NS_S)
        diffs["time_to_next_funding_seconds"] = [_f(x) for x in ttnf] == [r["ext"]["time_to_next_funding_seconds"]
                                                                          for r in online]
        out["batch_equals_online"] = diffs
        out["batch_equals_online_all"] = all(diffs.values())
    # 3. restart from a checkpoint in the middle of the recording (+ overlapping re-feed = idempotency)
    # checkpoint right after the message that produced the middle commit (ticks or data messages both commit)
    probe, commit_idx = LiveEngine(cfg), []
    for i, r in enumerate(recs):
        n0 = len(probe.out)
        probe.feed(r)
        if len(probe.out) > n0:
            commit_idx.append(i)
    if len(commit_idx) >= 2:
        k = commit_idx[(len(commit_idx) - 1) // 2] + 1
        a = replay(cfg, recs[:k])
        ck = json.loads(json.dumps(a.to_json()))
        b2 = replay(cfg, recs[k:], LiveEngine.from_json(cfg, ck))
        c2 = replay(cfg, recs[max(0, k - 300):], LiveEngine.from_json(cfg, ck))
        out["restart"] = {"checkpoint_after_message": k, "commits_before": len(a.out),
                          "restart_equals_full": _rows_equal(a.out + b2.out, rep.out),
                          "overlap_refeed_300_equals_full": _rows_equal(a.out + c2.out, rep.out),
                          "overlap_duplicates_ignored": c2.counters["duplicates"] - b2.counters["duplicates"],
                          "end_state_equal": b2.state.state_key() == rep.state.state_key()}
    # 4. committed canonical candles vs the WS candle channel and vs the later REST snapshot (finality/definition)
    last_ws = {}
    for r in recs:
        if r["ch"] == "candle":
            last_ws[int(r["data"]["t"])] = (r["rt"], r["data"])
    snap = {}
    if (d / "snapshot_after.json").exists():
        s = orjson.loads((d / "snapshot_after.json").read_bytes())
        snap = {int(c["t"]): c for c in s["data"]}
    rows = []
    for r in online:
        if not r["has_candle"]:
            continue
        t0 = r["minute_start_ns"] // MS
        w = last_ws.get(t0)
        sn = snap.get(t0)
        row = {"minute": datetime.fromtimestamp(t0 / 1000, UTC).strftime("%H:%M"), "own_o": r["open"], "own_h": r["high"],
               "own_l": r["low"], "own_c": r["close"], "own_v": r["volume_btc"], "own_n": r["trade_count"]}
        for tag, c in (("ws", w[1] if w else None), ("snap", sn)):
            if c:
                row.update({f"{tag}_o": float(c["o"]), f"{tag}_h": float(c["h"]), f"{tag}_l": float(c["l"]),
                            f"{tag}_c": float(c["c"]), f"{tag}_v": float(c["v"]), f"{tag}_n": int(c["n"])})
        if w:
            row["ws_last_update_after_bar_end_ms"] = (w[0] - (t0 + 60_000) * MS) / MS
            row["ws_T"] = int(w[1]["T"])
        rows.append(row)
    out["candle_comparison"] = rows
    out["snapshot_vs_own"] = {k: sum(1 for x in rows if f"snap_{k}" in x and x[f"snap_{k}"] != x[f"own_{k}"])
                              for k in ("o", "h", "l", "c", "v", "n")}
    out["snapshot_vs_ws_last"] = {k: sum(1 for x in rows if f"snap_{k}" in x and f"ws_{k}" in x
                                         and x[f"snap_{k}"] != x[f"ws_{k}"]) for k in ("o", "h", "l", "c", "v", "n")}
    out["semantics"] = semantics(recs, rep)
    atomic = d / "compare.json"
    atomic.write_bytes(orjson.dumps(out, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY | orjson.OPT_NON_STR_KEYS))
    return out


def semantics(recs: list[dict], eng: LiveEngine) -> dict:
    """Aggressor side of the public trades vs the last book top published before the trade (exchange time);
    arrival lag; funding publication timing; next funding time rule vs predictedFundings; clock bounds."""
    books = sorted((int(r["data"]["time"]), r["data"]["bid"], r["data"]["ask"]) for r in recs if r["ch"] == "bbo"
                   and r["data"]["bid"] and r["data"]["ask"])
    bt = np.array([b[0] for b in books], np.int64)
    agree = disagree = inside = 0
    lags = []
    seen = set()
    subs = [r["rt"] for r in recs if r["ch"] == "sub_trades"]
    sub0 = subs[0] if subs else 0
    for r in recs:
        if r["ch"] != "trades":
            continue
        for t in r["data"]:
            k = (t["tid"], t["time"])
            if k in seen:
                continue
            seen.add(k)
            if int(t["time"]) * MS >= sub0:   # the subscribe snapshot of older trades is not an arrival lag
                lags.append((r["rt"] - int(t["time"]) * MS) / MS)
            i = int(np.searchsorted(bt, int(t["time"]), side="left")) - 1   # bbo strictly before the trade time
            if i < 0:
                continue
            bid, ask = float(books[i][1]), float(books[i][2])
            px = float(t["px"])
            if t["side"] == "B":
                ok, bad = px >= ask, px <= bid
            else:
                ok, bad = px <= bid, px >= ask
            agree += ok
            disagree += bad and not ok
            inside += not ok and not bad
    lag = np.array(lags) if lags else np.zeros(1)
    f_first = {}
    for r in recs:
        if r["ch"] == "rest_fundingHistory":
            for x in r["data"]:
                f_first.setdefault(int(x["time"]), (r["rt"], r["sent"]))
    start_rt = recs[0]["rt"] if recs else 0
    new_records = {t: {"record_time": datetime.fromtimestamp(t / 1000, UTC).isoformat(),
                       "first_seen_after_record_s": (v[0] - t * MS) / bf.NS_S,
                       "request_sent_after_record_s": (v[1] - t * MS) / bf.NS_S}
                   for t, v in f_first.items() if t * MS > start_rt}
    # the poll before the first sighting: proves the record was not yet published then
    prior = {}
    for t in new_records:
        miss = [r["sent"] for r in recs if r["ch"] == "rest_fundingHistory" and r["sent"] < f_first[t][1]
                and r["sent"] >= t * MS and all(int(x["time"]) != t for x in r["data"])]
        prior[t] = (max(miss) - t * MS) / bf.NS_S if miss else None
    for t in new_records:
        new_records[t]["last_poll_without_it_sent_after_record_s"] = prior[t]
    rule = [(r["ext"].get("predicted_next_funding_ms"), r["ext"].get("rule_next_funding_ms")) for r in eng.out
            if r["ext"].get("predicted_next_funding_ms") is not None]
    dates = [r.get("http_date") for r in recs if r.get("http_date")]
    return {"trades_unique": len(seen),
            "side_vs_book": {"aggressor_consistent": int(agree), "opposite": int(disagree), "inside_spread": int(inside),
                             "consistent_share": agree / max(1, agree + disagree + inside),
                             "bbo_updates": len(books),
                             "rule": "B: px >= previous best ask, A: px <= previous best bid (bbo time < trade time)"},
            "arrival_lag_ms_quantiles": {q: float(np.quantile(lag, q)) for q in (0.0, 0.5, 0.9, 0.99, 1.0)},
            "funding_new_records": new_records,
            "next_funding_rule_vs_predicted": {"checks": len(rule), "mismatch": sum(1 for a, b in rule if a != b)},
            "http_date_samples": dates[:2] + dates[-1:]}


def newest_session(cfg: dict) -> Path:
    ds = sorted(p for p in live_root(cfg).glob("*") if (p / "recording.jsonl").exists())
    if not ds:
        raise FileNotFoundError("no live recording yet")
    return ds[-1]


def run(stage: str = "all", seconds: int | None = None, session: str | None = None) -> int:
    cfg = bf.load_config()
    if stage in ("record", "all"):
        sid = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        d = live_root(cfg) / sid
        s = asyncio.run(record(cfg, seconds or cfg["live"]["max_connect_s"], d))
        print(json.dumps({k: v for k, v in s.items() if k != "commit_timing"}, indent=1, default=str))
        session = sid
    if stage in ("replay", "compare", "all"):
        d = live_root(cfg) / session if session else newest_session(cfg)
        r = compare(cfg, d)
        print(json.dumps({k: v for k, v in r.items() if k != "candle_comparison"}, indent=1, default=str))
        ok = r["replay_equals_online"] and r.get("batch_equals_online_all", False) and r.get("restart", {}).get(
            "restart_equals_full", False)
        return 0 if ok else 1
    return 0
