"""Headless browser checks of reports/rl_feature_audit_v1_html (python -m trilevel_v1.rl.feature_audit_html --verify).

Opens index.html from disk in the locally installed Chrome (Playwright, channel "chrome") with the browser context
offline and every non-file request aborted and recorded. Checks:
  * every one of the 354 features: all month chunks load, rows / first-minute timestamps match the index, the 240-row
    overview equals min / max / NaN count recomputed from the minute data, raw float64 values and the model input
    recomputed in the page equal the expected values of prep.apply (check/vectors.js);
  * every feature opens in the explorer (charts drawn, no error), with the switch time;
  * four cases (ordinary BASE25 minute, structural RP gap, VP eps floor, ADX extreme of 2025-05-04): zoom in, hover
    the minute, compare the tooltip text with features.npz and prep.apply; screenshots in check/.
Writes check/verification.json and check/verification.js (shown in the Methodology tab).
"""
from __future__ import annotations

import datetime as dt
import json
import time

from trilevel_v1.rl.feature_audit_html import OUTH
from trilevel_v1.rl import feature_audit as FA

JS_CHUNKS = r"""
async (j) => {
  const V = FX.vectors, out = {j, ok: true, errors: [], rows_checked: 0, months: IX.months.length};
  const full = new Float64Array(IX.n);
  for (let mi = 0; mi < IX.months.length; mi++) {
    const m = IX.months[mi];
    if (m.first_minute_ns / 1e6 !== IX.t0_ms + m.r0 * 60000) { out.ok = false; out.errors.push("timestamp " + m.key); }
    const v = await getMonth(j, mi);
    if (v.length !== m.r1 - m.r0) { out.ok = false; out.errors.push("length " + m.key); }
    full.set(v, m.r0);
    ready.delete(j + "/" + m.key); cache.delete(j + "/" + m.key);
  }
  const f = F[j];
  for (let i = 0; i < V.rows.length; i++) {
    const r = V.rows[i], x = full[r], kind = V.raw_kind[i][j];
    if (V.minute_ms[i] !== rowMs(r)) { out.ok = false; out.errors.push("row time " + r); }
    const okRaw = kind === "nan" ? Number.isNaN(x) : kind === "pinf" ? x === Infinity : kind === "ninf" ? x === -Infinity
      : (x === Number(V.raw[i][j]) && Object.is(x, Number(V.raw[i][j])));
    const z = zOf(f, x), okZ = Object.is(z, Number(V.z[i][j]));
    if (!okRaw) { out.ok = false; out.errors.push("raw row " + r + ": " + x + " vs " + V.raw[i][j]); }
    if (!okZ) { out.ok = false; out.errors.push("z row " + r + ": " + z + " vs " + V.z[i][j]); }
    if (SYN[r] !== V.syn[i]) { out.ok = false; out.errors.push("synthetic row " + r); }
    out.rows_checked++;
    if (out.errors.length > 10) break;
  }
  const ov = await getOverview(j); let bad = 0;
  for (let b = 0; b < ov.nb; b++) {
    let mn = Infinity, mx = -Infinity, nn = 0;
    for (let r = b * ov.bucket; r < Math.min(IX.n, (b + 1) * ov.bucket); r++) { const x = full[r]; if (!Number.isFinite(x)) { nn++; continue; } if (x < mn) mn = x; if (x > mx) mx = x; }
    const omn = ov.min[b], omx = ov.max[b];
    const same = (Number.isFinite(mn) ? (mn === omn && mx === omx) : (Number.isNaN(omn) && Number.isNaN(omx))) && nn === ov.nan[b];
    if (!same) bad++;
  }
  if (bad) { out.ok = false; out.errors.push("overview buckets differ: " + bad); }
  let nan = 0; for (let r = 0; r < IX.n; r++) if (!Number.isFinite(full[r])) nan++;
  out.nan_rows = nan;
  return out;
}
"""

JS_OPEN = r"""
async (j) => {
  window.__lastError = null;
  const t = performance.now();
  await selectFeature(j);
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const drawn = charts.length > 0 && charts.every(c => c.A && c.A.pw > 0);
  return {j, ms: performance.now() - t, drawn, charts: charts.length, error: window.__lastError,
          name_ok: document.querySelector("#details h2").textContent === F[j].name};
}
"""


def main() -> None:
    from playwright.sync_api import sync_playwright
    vec = json.loads((OUTH / "check" / "vectors.js").read_text(encoding="ascii")[len("FX.vectors="):-2])
    items, net = [], []
    url = (OUTH / "index.html").resolve().as_uri()
    shots = OUTH / "check"
    res = {"when": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "url": url}

    def add(name, ok, detail):
        items.append({"name": name, "ok": bool(ok), "detail": detail})
        FA.log(f"{'OK ' if ok else 'FAIL'} {name}: {detail}")

    (OUTH / "check" / "verification.js").write_text(
        "window.FX=window.FX||{};FX.verification={when:\"w toku\",ok:false,items:[]};\n", encoding="utf-8")
    with sync_playwright() as p:
        br = p.chromium.launch(channel="chrome", headless=True)
        ctx = br.new_context(viewport={"width": 1680, "height": 1050}, device_scale_factor=1)
        ctx.set_offline(True)

        def route(rt):
            u = rt.request.url
            if u.startswith("file:"):
                rt.continue_()
            else:
                net.append(u)
                rt.abort()
        ctx.route("**/*", route)
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("request", lambda r: net.append(r.url) if not r.url.startswith(("file:", "data:", "blob:")) else None)
        t0 = time.perf_counter()
        page.goto(url)
        page.wait_for_function("window.__perf && window.__perf.ready === true", timeout=120000)
        open_wall = time.perf_counter() - t0
        perf = page.evaluate("({open_ms: __perf.open_ms, switch_ms: __perf.lastSwitch_ms})")
        res["open"] = {"wall_s": open_wall, **perf}
        add("otwarcie index.html z dysku offline", True, f"gotowe po {open_wall:.2f} s (w stronie {perf['open_ms']:.0f} ms)")
        page.screenshot(path=str(shots / "overview_full.png"), full_page=False)
        page.evaluate("FX.vectors = null")
        page.add_script_tag(path=str(OUTH / "check" / "vectors.js"))

        # ---------------------------------------------------------------- all features: chunks, timestamps, values
        t1 = time.perf_counter()
        bad, nrows, nan_rows = [], 0, {}
        for j in range(354):
            r = page.evaluate(JS_CHUNKS, j)
            nrows += r["rows_checked"]
            nan_rows[j] = r["nan_rows"]
            if not r["ok"]:
                bad.append(r)
        add("354 cechy: wszystkie pliki miesięczne, timestampy, przegląd 4 h, wartości surowe i z",
            not bad, f"{354 - len(bad)} / 354 zgodne; {nrows} porównań (wiersz × cecha) z prep.apply; "
                     f"{len(vec['rows'])} wierszy kontrolnych na cechę; {time.perf_counter() - t1:.0f} s"
                     + (f"; błędy: {json.dumps(bad[:3])[:600]}" if bad else ""))
        # ---------------------------------------------------------------- every feature opens
        t2 = time.perf_counter()
        opened = [page.evaluate(JS_OPEN, j) for j in range(354)]
        fail = [o for o in opened if not (o["drawn"] and o["name_ok"] and not o["error"])]
        ms = sorted(o["ms"] for o in opened)
        res["switch_ms"] = {"median": ms[len(ms) // 2], "p90": ms[int(len(ms) * 0.9)], "max": ms[-1]}
        add("354 cechy otwierają się w eksploratorze (pełny zakres)", not fail,
            f"przełączenie: mediana {ms[len(ms) // 2]:.0f} ms, p90 {ms[int(len(ms) * 0.9)]:.0f} ms, maks {ms[-1]:.0f} ms; "
            f"{time.perf_counter() - t2:.0f} s" + (f"; błędy {fail[:3]}" if fail else ""))

        # ---------------------------------------------------------------- four cases: zoom, hover, tooltip
        names = {"base25": "zwykła cecha BASE25", "rp_gap": "brak strukturalny RP", "vp_floor": "podłoga VP",
                 "adx_peak": "ekstremum ADX 2025-05-04"}
        for key, c in vec["cases"].items():
            j, r = c["j"], c["r"]
            t3 = time.perf_counter()
            page.evaluate(f"selectFeature({j})")
            page.wait_for_function("charts.length > 0 && charts[0].A")
            # month view first (minute data), then the minute neighbourhood
            page.evaluate(f"(() => {{ const m = IX.months[monthIndex({r})]; setRange(m.r0, m.r1); }})()")
            page.wait_for_function(f"ready.has('{j}/' + IX.months[monthIndex({r})].key)", timeout=60000)
            page.wait_for_timeout(150)
            month_ms = (time.perf_counter() - t3) * 1000
            page.screenshot(path=str(shots / f"case_{key}_month.png"))
            page.evaluate(f"(() => {{ S.focus = {r}; setRange({r} - 45, {r} + 45); }})()")
            page.wait_for_timeout(250)
            box = page.evaluate("(() => { const b = charts[0].cv.getBoundingClientRect(); return {x: b.x, y: b.y, h: b.height}; })()")
            x = page.evaluate(f"charts[0].xOf({r})")
            page.mouse.move(box["x"] + x, box["y"] + box["h"] / 2)
            page.wait_for_timeout(250)
            tip = page.inner_text("#tip")
            src = page.evaluate("charts.map(c => c.A && c.A.source)")
            page.screenshot(path=str(shots / f"case_{key}_minutes.png"))
            exp_raw = "NaN" if c["raw"] is None else str(float(c["raw_repr"]))
            js_raw = page.evaluate(f"String(rawAt({j}, {r}))")
            ok = (c["utc"] + " UTC") in tip and c["name"] in tip and src[0] == "points"
            ok = ok and (("NaN" in tip and js_raw == "NaN") if c["raw"] is None
                         else float(js_raw) == float(c["raw_repr"]) and js_raw in tip)
            zt = page.evaluate(f"String(zOf(F[{j}], rawAt({j}, {r})))")
            ok = ok and float(zt) == float(c["z_repr"]) and zt in tip
            if c["raw"] is None:
                ok = ok and "imputacja" in tip
            add(f"przypadek: {names[key]}", ok,
                f"{c['name']} @ {c['utc']} (wiersz {r}): oczekiwane surowe {exp_raw}, z {c['z_repr']}; "
                f"tooltip: {tip.replace(chr(10), ' | ')[:420]}; widok miesiąca wczytany w {month_ms:.0f} ms")
            res.setdefault("cases", {})[key] = {"tooltip": tip, "expected": c, "month_load_ms": month_ms}

        # ---------------------------------------------------------------- other tabs
        for tab in ("table", "months", "corr", "method"):
            page.evaluate(f"showTab('{tab}')")
            page.wait_for_timeout(700 if tab == "corr" else 300)
            page.screenshot(path=str(shots / f"tab_{tab}.png"))
        nrows_tab = page.evaluate("showTab('table'), document.querySelectorAll('#ftab tbody tr').length")
        add("tabela cech: 354 wiersze", nrows_tab == 354, f"{nrows_tab} wierszy")
        # compare view from a correlation pair
        page.evaluate("showTab('explorer'); openPair(0, 1); setRange(300000, 300600)")
        page.wait_for_timeout(1500)
        page.screenshot(path=str(shots / "compare_pair.png"), full_page=False)
        nch = page.evaluate("charts.length")
        add("zestawienie dwóch cech (zsynchronizowane wykresy)", nch == 4, f"{nch} wykresy")
        add("brak żądań sieciowych i błędów strony", not net and not errors,
            f"żądania poza file://: {len(net)} {net[:3]}; błędy: {errors[:3]}")
        br.close()
    size = sum(p.stat().st_size for p in OUTH.rglob("*") if p.is_file())
    files = sum(1 for p in OUTH.rglob("*") if p.is_file())
    res.update({"ok": all(i["ok"] for i in items), "items": items, "bytes": size, "files": files,
                "nan_rows_after_check": {str(k): v for k, v in nan_rows.items() if v}})
    (OUTH / "check" / "verification.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUTH / "check" / "verification.js").write_text("window.FX=window.FX||{};FX.verification=" + json.dumps(
        {"when": res["when"], "ok": res["ok"], "items": items}, ensure_ascii=False) + ";\n", encoding="utf-8")
    FA.log(f"verification {'OK' if res['ok'] else 'FAILED'}; {files} files, {size / 2 ** 30:.2f} GiB")


if __name__ == "__main__":
    main()
