"""Browser check of the live mode: choose a model in the list, click a moment on the data timeline (or type it), start
live inference, play (decisions computed on the server while playing), pause (computation stops), open the order book.
Screenshots + result JSON into --out."""
import argparse
import json
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8765/")
ap.add_argument("--t0", default="2025-09-15T08:00")
ap.add_argument("--model", default="t136_ppo_cont_v1/runs/B/jul_s37/ckpt_0098.pt")
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
res, errors = {}, []
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    pg = b.new_page(viewport={"width": 1800, "height": 1050})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(a.url)
    pg.wait_for_function("() => document.getElementById('model').options.length > 0", timeout=60000)
    res["models_listed"] = pg.evaluate("() => document.getElementById('model').options.length")
    res["model_label"] = pg.evaluate("() => document.getElementById('model').selectedOptions[0].textContent")
    res["model_info"] = pg.evaluate("() => document.getElementById('modelInfo').textContent")
    # click on the timeline (middle) -> t0 changes; then type the wanted moment
    tb = pg.locator("#tl").bounding_box()
    before = pg.evaluate("() => document.getElementById('t0').value")
    pg.mouse.click(tb["x"] + tb["width"] * 0.3, tb["y"] + tb["height"] * 0.5)
    res["timeline_click_sets_t0"] = [before, pg.evaluate("() => document.getElementById('t0').value")]
    pg.evaluate(f"() => {{ const e = document.getElementById('t0'); e.value = '{a.t0}'; e.onchange(); }}")
    pg.select_option("#model", a.model)
    pg.screenshot(path=str(out / "1_choose.png"))
    t_start = time.time()
    pg.click("#liveBtn")
    pg.wait_for_function("() => document.getElementById('status').textContent.startsWith('NA ŻYWO')", timeout=900000)
    res["prepare_s"] = round(time.time() - t_start, 1)
    time.sleep(6)
    n1 = pg.evaluate("() => +document.getElementById('slider').max + 1")
    pg.click("#play"); time.sleep(1.0)                   # pause
    n2 = pg.evaluate("() => +document.getElementById('slider').max + 1")
    time.sleep(3)
    n3 = pg.evaluate("() => +document.getElementById('slider').max + 1")
    res["computed_while_playing"] = n1
    res["stops_when_paused"] = n3 == n2
    res["status"] = pg.evaluate("() => document.getElementById('status').textContent")
    res["clock"] = pg.evaluate("() => document.getElementById('clock').textContent")
    res["decision"] = pg.evaluate("() => document.getElementById('chosen').textContent")
    time.sleep(1.0)
    res["net_blocks"] = pg.evaluate("() => NET.layout ? NET.layout.blocks.map(b => b.key) : []")
    v1 = pg.evaluate("() => (NET.vals['t136.block4'] || NET.vals['actor.mlp.2'] || []).slice(0, 5)")
    pg.click("#pd"); time.sleep(1.0)
    pg.keyboard.press("ArrowLeft"); pg.keyboard.press("ArrowLeft"); time.sleep(1.0)
    v2 = pg.evaluate("() => (NET.vals['t136.block4'] || NET.vals['actor.mlp.2'] || []).slice(0, 5)")
    res["net_values_change_with_cursor"] = v1 != v2
    res["t136_signals_vs_agent_input"] = pg.evaluate("() => document.getElementById('netInfo').textContent")
    res["heat_drawn"] = len(res["net_blocks"]) > 0 and res["net_values_change_with_cursor"]
    pg.screenshot(path=str(out / "2_live.png"))
    pg.click("#bookBtn")
    pg.wait_for_function("() => document.getElementById('modal').style.display === 'block'", timeout=300000)
    time.sleep(4)
    pg.screenshot(path=str(out / "3_book.png"))
    b.close()
res["page_errors"] = errors
res["passed"] = res["computed_while_playing"] > 30 and res["stops_when_paused"] and res["heat_drawn"] and not errors \
    and res["clock"].startswith(a.t0[:10])
(out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
sys.exit(0 if res["passed"] else 1)
