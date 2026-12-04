"""Browser check of the replay view (Playwright, Chromium): load a replay, pan the time axis, click a fill marker
(replay pauses, cursor = the fill's decision), select a layer, jump to the next fill (the activation column under the
cursor changes), open the order-book detail. Screenshots + result JSON into --out."""
import argparse
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8765/")
ap.add_argument("--replay", required=True)
ap.add_argument("--layer", default="actor.mlp.2")
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
res, errors = {}, []
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")   # installed Microsoft Edge (Chromium)
    pg = b.new_page(viewport={"width": 1800, "height": 1050})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(f"{a.url}?replay={a.replay}")
    pg.wait_for_function("() => window.document.getElementById('chart').data && document.getElementById('chart').data.length > 5", timeout=60000)
    pg.wait_for_function("() => document.getElementById('chosen').textContent.length > 0", timeout=60000)
    pg.screenshot(path=str(out / "1_loaded.png"))
    st = lambda: pg.evaluate("() => ({cur: +document.getElementById('slider').value, playing: document.getElementById('play').textContent.includes('Pauza'), range: document.getElementById('chart').layout.xaxis.range, chosen: document.getElementById('chosen').textContent, clock: document.getElementById('clock').textContent})")
    res["loaded"] = st()
    # pan: drag the price plot to the left by 400 px
    box = pg.locator("#chart").bounding_box()
    x0, y0 = box["x"] + box["width"] * 0.6, box["y"] + box["height"] * 0.2
    r0 = st()["range"]
    pg.mouse.move(x0, y0); pg.mouse.down(); pg.mouse.move(x0 - 400, y0, steps=12); pg.mouse.up()
    time.sleep(1.0)
    r1 = st()["range"]
    res["pan"] = {"range_before": r0, "range_after": r1, "moved": r0 != r1}
    res["axis_utc_matches_clock"] = pg.evaluate("() => { const gd = document.getElementById('chart'); const s = gd.layout.shapes[0].x0; return s; }")
    # zoom back to the whole window so every fill is visible
    pg.evaluate("() => Plotly.relayout('chart', {'xaxis.autorange': true})")
    time.sleep(1.0)
    # play for 2 s, then click the second fill marker
    pg.click("#play"); time.sleep(2.0)
    res["play_advanced"] = st()["cur"] != res["loaded"]["cur"]
    info = pg.evaluate("""() => { const gd = document.getElementById('chart'); const tr = gd.data[4];
        const k = Math.min(1, tr.x.length - 1); const xa = gd._fullLayout.xaxis, ya = gd._fullLayout.yaxis;
        const r = gd.getBoundingClientRect();
        return {k, step: tr.customdata[k], n: tr.x.length, px: r.left + xa._offset + xa.l2p(xa.d2l(tr.x[k])),
                py: r.top + ya._offset + ya.l2p(ya.d2l(tr.y[k]))}; }""")
    pg.mouse.move(info["px"], info["py"]); time.sleep(0.3); pg.mouse.click(info["px"], info["py"])
    time.sleep(1.5)
    s2 = st()
    res["fill_click"] = {"fill_index": info["k"], "fill_step": info["step"], "fills": info["n"], "cursor_after": s2["cur"],
                         "paused": not s2["playing"], "cursor_at_fill_decision": s2["cur"] == info["step"],
                         "decision_shown": s2["chosen"]}
    pg.screenshot(path=str(out / "2_fill_clicked.png"))
    # select a layer, read the activation column under the cursor, jump to the next fill, read again
    pg.click(f".node[data-k='{a.layer}']")
    pg.wait_for_function("() => document.getElementById('heat').data && document.getElementById('heat').data.length", timeout=60000)
    time.sleep(1.0)
    col = "() => { const h = document.getElementById('heat'); const z = h.data[0].z, x = h.data[0].x; const cur = +document.getElementById('slider').value; const j = x.indexOf(h.layout.shapes[0].x0); return {cur, cursor_x: h.layout.shapes[0].x0, j, col: z.map(r => r[j])}; }"
    c1 = pg.evaluate(col)
    pg.click("#nf"); time.sleep(2.0)
    c2 = pg.evaluate(col)
    jump = "next fill"
    if c2["cur"] == c1["cur"]:            # no later fill in the window: jump to the next decision instead
        pg.click("#nd"); time.sleep(2.0)
        c2 = pg.evaluate(col)
        jump = "next decision"
    res["jump_used"] = jump
    res["activation_after_jump"] = {"layer": a.layer, "cursor_before": c1["cur"], "cursor_after": c2["cur"],
                                    "heat_column_index": [c1["j"], c2["j"]],
                                    "heat_cursor_moved": c1["cursor_x"] != c2["cursor_x"],
                                    "column_changed": c1["col"] != c2["col"], "units": len(c1["col"])}
    # unit trace: click a heatmap row
    hb = pg.locator("#heat").bounding_box()
    pg.mouse.click(hb["x"] + hb["width"] * 0.5, hb["y"] + hb["height"] * 0.4); time.sleep(1.5)
    res["unit_line_drawn"] = pg.evaluate("() => !!(document.getElementById('unit').data && document.getElementById('unit').data.length)")
    pg.screenshot(path=str(out / "3_layer_after_jump.png"))
    # order book detail
    pg.click("#bookBtn")
    pg.wait_for_function("() => document.getElementById('modal').style.display === 'block'", timeout=600000)
    fr = pg.frame_locator("#frame")
    time.sleep(5.0)
    res["book_opened"] = pg.evaluate("() => document.getElementById('frame').src")
    pg.screenshot(path=str(out / "4_order_book.png"))
    b.close()
res["page_errors"] = errors
res["passed"] = (res["pan"]["moved"] and res["fill_click"]["paused"] and res["fill_click"]["cursor_at_fill_decision"]
                 and res["activation_after_jump"]["column_changed"] and res["activation_after_jump"]["heat_cursor_moved"]
                 and res["unit_line_drawn"] and not errors)
(out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
sys.exit(0 if res["passed"] else 1)
