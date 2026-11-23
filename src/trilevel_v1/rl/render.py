"""Interactive replay of one recorded episode (Plotly + Datashader), built only from the engine trace.

    python -m trilevel_v1.rl.render --run <rollout dir> --trace trace_0_1 [--recomputed] --out episode.html

Panels (shared time axis): depth map of the simulated book (Datashader raster of every recorded book state,
net of the agent's depletion) with best bid/ask, agent orders and fills; spread; position; equity; reward
components per decision (stored reward and, with --recomputed, every reward version from recompute.py).
Controls: play/pause, slider and "go to decision". Clicking a fill shows its engine event id, time, price,
size, fill kind, the volume ahead of the agent in the queue (resting fills) and the historical trade id.
The payload embedded in the HTML is returned by build_payload() and is checked against the engine log in tests.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

from hlhist.io import atomic_write_text

KIND = {0: "place", 1: "reject", 2: "cancel", 3: "fill", 4: "funding", 5: "liquidation", 6: "ioc_expire"}
FILL_KIND = {0: "taker", 1: "maker_queue", 2: "maker_trade_through", 3: "maker_snapshot_cross", 4: "liquidation"}
OPS = {0: "NOOP", 1: "CANCEL_ALL", 2: "CLOSE", 3: "GTC", 4: "ALO", 5: "IOC"}
PX, SZ = 10.0, 100_000.0


def iso(ms):
    """UTC timestamps as naive ISO strings: Plotly shows them as written (numbers would be shown in the
    browser time zone)."""
    a = np.asarray(ms, dtype=np.float64).astype(np.int64).astype("datetime64[ms]")
    return np.datetime_as_string(a, unit="ms").tolist()


def _catalog(run_info: dict) -> dict:
    import hlsim
    from . import env as E
    market, _ = E.make_market(run_info["fragment"])
    return {k: np.asarray(v).tolist() for k, v in hlsim.HlEnv(market, run_info["config"]["env"], 1, 1, []).catalog().items()}


def build_payload(run: Path, trace: str, recomputed: bool = False) -> dict:
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    d = run / trace
    ev = pl.read_parquet(d / "events.parquet")
    book = pl.read_parquet(d / "book.parquet")
    dec = pl.read_parquet(d / "decisions.parquet")
    env_id, ep_id = (int(x) for x in trace.split("_")[1:3])
    tr = (pl.read_parquet(run / "transitions.parquet")
          .filter((pl.col("env") == env_id) & (pl.col("episode") == ep_id)).sort("step"))
    cat = _catalog(info)
    L = sum(1 for c in book.columns if c.startswith("bid_px_"))
    bb = book["bid_px_0"].to_numpy() / PX
    ba = book["ask_px_0"].to_numpy() / PX
    t_ms = (book["t"].to_numpy() // 1_000_000).tolist()
    valid = (bb > 0) & (ba > 0)
    spread_bps = np.where(valid, (ba - bb) / ((ba + bb) / 2) * 1e4, np.nan)
    fills = ev.with_row_index("idx").filter(pl.col("kind").is_in([3, 5]))
    orders = ev.filter(pl.col("kind").is_in([0, 1, 2, 6]))
    rewards = {"stored": tr["reward"].to_list()}
    comps = {c[3:]: tr[c].to_list() for c in tr.columns if c.startswith("rc_")}
    if recomputed and (run / "recomputed_rewards.parquet").exists():
        rr = (pl.read_parquet(run / "recomputed_rewards.parquet")
              .filter((pl.col("env") == env_id) & (pl.col("episode") == ep_id)).sort("spec_idx", "step"))
        for (idx, name), g in rr.group_by(["spec_idx", "spec"], maintain_order=True):
            rewards[f"v{idx}:{name}"] = g["reward"].to_list()
    def describe(a: int) -> str:
        desc = OPS[cat["op"][a]]
        if cat["op"][a] >= 3:
            desc += (f" {'BUY' if cat['side'][a] > 0 else 'SELL'} step={cat['step'][a]} "
                     f"size={cat['size_frac'][a]} lev={cat['lev'][a]}x")
        return desc
    acts = dec["action"].to_list()
    labels = {a: describe(int(a)) for a in set(acts)}   # one label per distinct catalogue entry
    decisions = [{"i": i, "t_ms": t, "obs_t_ms": ot, "action": int(a), "desc": labels[a]}
                 for i, (t, ot, a) in enumerate(zip((dec["t"] // 1_000_000).to_list(),
                                                    (dec["obs_t"] // 1_000_000).to_list(), acts))]
    return {
        "run": str(run), "trace": trace, "env": env_id, "episode": ep_id, "levels": L,
        "config_sha256": info["config_sha256"], "reward_source_sha256": info["reward_source_sha256"],
        "book": {"t_ms": t_ms, "best_bid": [float(x) if x > 0 else None for x in bb],
                 "best_ask": [float(x) if x > 0 else None for x in ba],
                 "empty_side_states": int((~valid).sum()),
                 "spread_bps": [None if not np.isfinite(x) else float(x) for x in spread_bps],
                 "is_decision": book["is_decision"].to_list()},
        "fills": {"event_idx": fills["idx"].cast(pl.Int64).to_list(),
                  "t_ms": (fills["t"] // 1_000_000).to_list(), "kind": fills["kind"].to_list(),
                  "oid": fills["oid"].to_list(), "side": fills["side"].to_list(),
                  "px": (fills["px"] / PX).to_list(), "sz": (fills["sz"] / SZ).to_list(),
                  "queue_ahead": (fills["queue_ahead"] / SZ).to_list(), "fee": fills["fee"].to_list(),
                  "fill_kind": [FILL_KIND.get(int(k), str(k)) for k in fills["fill_kind"].to_list()],
                  "hist_tid": fills["hist_tid"].to_list(), "step": fills["step"].to_list()},
        "orders": {"t_ms": (orders["t"] // 1_000_000).to_list(),
                   "kind": [KIND[int(k)] for k in orders["kind"].to_list()], "oid": orders["oid"].to_list(),
                   "side": orders["side"].to_list(), "px": (orders["px"] / PX).to_list(),
                   "sz": (orders["sz"] / SZ).to_list(), "code": orders["code"].to_list()},
        "steps": {"t_after_ms": (tr["t_after"] // 1_000_000).to_list(),
                  "t_before_ms": (tr["t_before"] // 1_000_000).to_list(),
                  "equity": tr["equity_after"].to_list(), "equity_before": tr["equity_before"].to_list(),
                  "pos_btc": (tr["pos_after"] / SZ).to_list(), "fees": tr["fees"].to_list(),
                  "funding": tr["funding"].to_list()},
        "rewards": rewards, "components": comps, "decisions": decisions,
    }


def depth_image(run: Path, trace: str, width: int = 1400, height: int = 500) -> tuple[str, list]:
    import datashader as ds
    import datashader.transfer_functions as tf
    book = pl.read_parquet(run / trace / "book.parquet")
    L = sum(1 for c in book.columns if c.startswith("bid_px_"))
    parts = []
    for side in ("bid", "ask"):
        for j in range(L):
            parts.append(book.select((pl.col("t") // 1_000_000).alias("t"),
                                     (pl.col(f"{side}_px_{j}") / PX).alias("px"),
                                     (pl.col(f"{side}_sz_{j}") / SZ).alias("sz")))
    pts = pl.concat(parts).filter(pl.col("px") > 0)
    x0, x1 = float(pts["t"].min()), float(pts["t"].max())
    y0, y1 = float(pts["px"].min()), float(pts["px"].max())
    cvs = ds.Canvas(plot_width=width, plot_height=height, x_range=(x0, x1), y_range=(y0, y1))
    agg = cvs.points(pts.to_pandas(), "t", "px", ds.sum("sz"))  # datashader adapter (performance_exceptions.md)
    img = tf.shade(agg, cmap=["#f7fbff", "#6baed6", "#08306b"], how="log")
    buf = io.BytesIO()
    img.to_pil().save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), [x0, x1, y0, y1]


def render(run: Path, trace: str, out: Path, recomputed: bool = False) -> dict:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    p = build_payload(run, trace, recomputed)
    img, (x0, x1, y0, y1) = depth_image(run, trace)
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.42, 0.1, 0.14, 0.17, 0.17],
                        subplot_titles=("simulated book depth, orders and fills", "spread (bps)",
                                        "position (BTC)", "equity (USD)", "reward per decision"))
    b = p["book"]
    fig.add_trace(go.Scatter(x=iso(b["t_ms"]), y=b["best_bid"], mode="lines", name="best bid",
                             line=dict(color="#2ca02c", width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=iso(b["t_ms"]), y=b["best_ask"], mode="lines", name="best ask",
                             line=dict(color="#d62728", width=1)), 1, 1)
    o = p["orders"]
    sym = {"place": "line-ew-open", "cancel": "x-thin-open", "reject": "x", "ioc_expire": "circle-open"}
    for k in ("place", "cancel", "reject", "ioc_expire"):
        idx = [i for i, kk in enumerate(o["kind"]) if kk == k and o["px"][i] > 0]
        if idx:
            fig.add_trace(go.Scatter(x=iso([o["t_ms"][i] for i in idx]), y=[o["px"][i] for i in idx], mode="markers",
                                     name=f"order {k}", marker=dict(symbol=sym[k], size=9, color="#555"),
                                     text=[f"oid {o['oid'][i]} side {o['side'][i]} sz {o['sz'][i]} code {o['code'][i]}"
                                           for i in idx], hoverinfo="text+x+y"), 1, 1)
    f = p["fills"]
    cd = [[f["event_idx"][i], f["oid"][i], f["sz"][i], f["queue_ahead"][i], f["fill_kind"][i], f["hist_tid"][i],
           f["fee"][i], f["step"][i]] for i in range(len(f["t_ms"]))]
    fig.add_trace(go.Scatter(x=iso(f["t_ms"]), y=f["px"], mode="markers", name="fills",
                             marker=dict(symbol=["triangle-up" if s > 0 else "triangle-down" for s in f["side"]],
                                         size=11, color=["#1f77b4" if s > 0 else "#ff7f0e" for s in f["side"]],
                                         line=dict(width=1, color="black")),
                             customdata=cd, hovertemplate="fill %{customdata[4]}<br>px %{y}<br>size %{customdata[2]} BTC"
                             "<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=iso(b["t_ms"]), y=b["spread_bps"], mode="lines", name="spread", line=dict(width=1)), 2, 1)
    s = p["steps"]
    fig.add_trace(go.Scatter(x=iso(s["t_after_ms"]), y=s["pos_btc"], mode="lines", line_shape="hv", name="position"), 3, 1)
    fig.add_trace(go.Scatter(x=iso([s["t_before_ms"][0]] + s["t_after_ms"]), y=[s["equity_before"][0]] + s["equity"],
                             mode="lines", name="equity"), 4, 1)
    for name, r in p["rewards"].items():
        fig.add_trace(go.Scatter(x=iso(s["t_after_ms"]), y=r, mode="lines+markers", name=f"reward {name}",
                                 marker=dict(size=4)), 5, 1)
    fig.add_layout_image(dict(source=img, xref="x", yref="y", x=iso([x0])[0], y=y1, sizex=x1 - x0, sizey=y1 - y0,
                              sizing="stretch", layer="below", opacity=0.9))
    t0 = p["decisions"][0]["t_ms"] if p["decisions"] else x0
    fig.add_shape(type="line", x0=iso([t0])[0], x1=iso([t0])[0], y0=0, y1=1, xref="x", yref="paper", line=dict(color="black", dash="dot"))
    for r in range(1, 6):
        fig.update_xaxes(type="date", row=r, col=1, title_text="UTC" if r == 5 else None)
    fig.update_yaxes(range=[y0, y1], row=1, col=1)
    fig.update_layout(height=1150, margin=dict(l=60, r=20, t=90, b=30), hovermode="closest",
                      legend=dict(orientation="h", y=1.09))
    div = fig.to_html(full_html=False, include_plotlyjs="cdn", div_id="replay")
    payload = json.dumps(p)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>hlsim replay {trace}</title>
<style>body{{font-family:system-ui,sans-serif;margin:12px}} #bar{{display:flex;gap:10px;align-items:center}}
#info,#fill{{font-family:monospace;white-space:pre;background:#f4f4f4;padding:6px;margin-top:6px}}</style></head><body>
<div id="bar"><button id="play">play</button><button id="pause">pause</button>
<input id="slider" type="range" min="0" max="{max(len(p['decisions']) - 1, 0)}" value="0" style="width:40%">
<label>decision <input id="goto" type="number" min="0" max="{max(len(p['decisions']) - 1, 0)}" value="0" style="width:5em"></label>
<button id="go">go</button></div><div id="info"></div><div id="fill">click a fill marker for details</div>
{div}
<script id="payload" type="application/json">{payload}</script>
<script>
const P = JSON.parse(document.getElementById('payload').textContent);
let cur = 0, timer = null;
function show(i) {{
  if (!P.decisions.length) return;
  cur = Math.max(0, Math.min(P.decisions.length - 1, i));
  const d = P.decisions[cur], s = P.steps;
  const x = new Date(d.t_ms).toISOString().slice(0, 23);
  Plotly.relayout('replay', {{'shapes[0].x0': x, 'shapes[0].x1': x}});
  document.getElementById('slider').value = cur; document.getElementById('goto').value = cur;
  let r = Object.entries(P.rewards).map(([k, v]) => k + '=' + (v[cur] ?? NaN).toFixed(6)).join('  ');
  document.getElementById('info').textContent =
    `decision ${{cur}}  t=${{new Date(d.t_ms).toISOString()}}  obs_t=${{new Date(d.obs_t_ms).toISOString()}}\\n` +
    `action ${{d.action}}: ${{d.desc}}\\nequity after ${{s.equity[cur].toFixed(2)}} USD  position ${{s.pos_btc[cur].toFixed(5)}} BTC  ` +
    `fees ${{s.fees[cur].toFixed(4)}}  funding ${{s.funding[cur].toFixed(4)}}\\n${{r}}`;
}}
document.getElementById('slider').oninput = e => show(+e.target.value);
document.getElementById('go').onclick = () => show(+document.getElementById('goto').value);
document.getElementById('play').onclick = () => {{ if (!timer) timer = setInterval(() => {{
  if (cur >= P.decisions.length - 1) {{ clearInterval(timer); timer = null; return; }} show(cur + 1); }}, 400); }};
document.getElementById('pause').onclick = () => {{ clearInterval(timer); timer = null; }};
document.getElementById('replay').on('plotly_click', ev => {{
  const pt = ev.points[0]; if (!pt.customdata || pt.data.name !== 'fills') return;
  const c = pt.customdata;
  document.getElementById('fill').textContent =
    `fill  engine event #${{c[0]}}  order ${{c[1]}}  kind ${{c[4]}}\\n` +
    `time ${{pt.x}} UTC  price ${{pt.y}}  size ${{c[2]}} BTC  fee ${{(+c[6]).toFixed(4)}} USD\\n` +
    `queue ahead at fill ${{c[4].startsWith('maker_queue') ? c[3] + ' BTC' : 'n/a'}}  historical trade id ${{c[5]}}  decision ${{c[7]}}`;
  show(c[7]);
}});
show(0);
</script></body></html>"""
    atomic_write_text(html, out)
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m trilevel_v1.rl.render")
    ap.add_argument("--run", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--recomputed", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    p = render(Path(a.run), a.trace, Path(a.out), a.recomputed)
    print(json.dumps({"out": a.out, "fills": len(p["fills"]["t_ms"]), "decisions": len(p["decisions"]),
                      "reward_versions": list(p["rewards"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
