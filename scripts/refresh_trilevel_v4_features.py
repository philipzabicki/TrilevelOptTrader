"""Refresh the existing offline v4 feature viewer from the saved trial artefacts."""
import argparse
import base64
import gzip
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_text
from trilevel_v1.extopt import common as C, features as F, next_study as N, run as R
from trilevel_v1.extopt.next_status import LOCAL_ZONE
from trilevel_v1.extopt.student_objective import objective_value
from trilevel_v1.featgen import indicators as ind


META = re.compile(r'(<script type="application/json" id="meta">)(.*?)(</script>)', re.S)
TRIAL_DATA = re.compile(r'<script type="application/octet-stream" id="data-t\d+-[^"]+">[^<]*</script>')
HORIZONS = ("short", "medium", "long", "all")
CONTEXT = {"MA": ("m",), "BB": ("m", "sd"), "KC": ("m", "atr"),
           "ADX": ("atr", "pdm", "ndm"), "STOCH": ("d",)}
MINUTE_NS = 60_000_000_000


def capture(stage, name, outputs):
    def call(*args):
        values = stage(*args)
        outputs[name] = (args[0], values)
        return values
    return call


def indicator_context(family, params, market, valid, replay, archived):
    if family == "MACD":
        return {"signal": archived[:, 1] - archived[:, 0]}
    if family not in CONTEXT:
        return {}

    indicator = ind.make(family, params)
    stages = {}
    for name in CONTEXT[family]:
        setattr(indicator, name, capture(getattr(indicator, name), name, stages))
    rebuilt = indicator.run(market)[replay]
    if not np.array_equal(rebuilt, archived, equal_nan=True):
        raise ValueError(f"Context for {family} does not reproduce the saved feature values")

    def expand(values):
        result = np.full(len(valid), np.nan)
        result[valid] = values
        return result[replay]

    if family == "MA":
        return {"average": expand(stages["m"][1])}
    if family == "BB":
        var = stages["sd"][1]
        return {"center": expand(stages["m"][1]), "band": expand(np.sqrt(np.where(var >= 0, var, np.nan)))}
    if family == "KC":
        return {"center": expand(stages["m"][1]), "band": expand(stages["atr"][1])}
    if family == "STOCH":
        slow_k, slow_d = stages["d"]
        return {"slow_k": expand(slow_k), "slow_d": expand(slow_d)}
    atr = stages["atr"][1]
    di = {}
    for name, field in (("plus_di", "pdm"), ("minus_di", "ndm")):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.maximum(stages[field][1], 0.0) / atr
        di[name] = expand(np.where(np.abs(atr) > 1e-12, ratio, np.where(np.isnan(atr), np.nan, 0.0)) * 100.0)
    return di


def encode_chart(chart_id, values):
    # The viewer expects little-endian float32, grouped by column and then by byte position.
    periods = [values[14::15], *np.split(values, 30)]
    for day, array in enumerate(periods):
        floats = np.ascontiguousarray(array.T, dtype="<f4")
        raw = floats.view(np.uint8).reshape(floats.shape[0], len(array), 4).transpose(0, 2, 1).tobytes()
        encoded = base64.b64encode(gzip.compress(raw, compresslevel=4, mtime=0)).decode("ascii")
        yield f'<script type="application/octet-stream" id="data-{chart_id}-{day}">{encoded}</script>'


def build_model(directory, trial, role, meta, market, valid, replay, data):
    folder = directory / "teachers" / trial["teacher_id"]
    selected = C.jread(folder / "fold0/features/selected_features.json")
    refit = C.jread(folder / "final_refit.json")
    result = C.jread(folder / "result.json")
    if not selected["complete"] or not result["complete"]:
        raise ValueError(f"Missing completed artefacts for {trial['name']}")
    if [datetime.fromisoformat(t) for t in refit["calendar"]["valid_utc"]] != [
        datetime.fromisoformat(meta["start"]), datetime.fromisoformat(meta["stop"])
    ]:
        raise ValueError("Replay period differs from the template")
    if selected["final_columns"] != [*meta["base"], *(c for block in selected["accepted"] for c in block["columns"])]:
        raise ValueError(f"Selected columns differ from the manifest for {trial['name']}")

    charts, payload = [], []
    for (block, full, source), files in zip(F.memory_blocks(selected, data, len(valid)), refit["feature_sources"],
                                           strict=True):
        family, key, generation = block["family"], block["key"], block["generation"]
        columns = block["columns"]
        if "training_file" in files and (files["training_file"] != block.get("store_file")
                                        or files["training_sha256"] != block.get("store_sha256")):
            raise ValueError(f"Refit source differs from selection for {key}")
        if files["rows"] != source["rows"]:
            raise ValueError(f"Training columns or row count mismatch for {key}")
        if "evaluation_values_sha256" in files and source["evaluation_values_sha256"] != files["evaluation_values_sha256"]:
            raise ValueError(f"Regenerated evaluation columns differ from the refit record for {key}")
        values = full[replay]
        prefix = f"{family.lower()}_{key}_"
        if any(not c.startswith(prefix) for c in columns):
            raise ValueError(f"Unexpected column names for {key}")
        names = [c.removeprefix(prefix) for c in columns]
        horizons = HORIZONS if family in {"RP", "VP"} else (None,)
        context = indicator_context(family, block["params"], market, valid, replay, values)
        for horizon in horizons:
            indices = [i for i, name in enumerate(names) if horizon is None or name.startswith(horizon + "_")]
            if not indices:
                raise ValueError(f"No columns for {key}/{horizon}")
            series = [names[i].removeprefix(horizon + "_") if horizon else names[i] for i in indices]
            chart_id = f"{trial['name']}-{family.lower()}-{generation}" + (f"-{horizon}" if horizon else "")
            charts.append({"id": chart_id, "label": f"{family} · przejście {generation}", "family": family,
                           "model": trial["name"], "horizon": horizon, "generation": generation,
                           "params": block["params"], "names": series + list(context),
                           "columns": [columns[i] for i in indices], "key": key, "selectionScore": block["score"]})
            payload.extend(encode_chart(chart_id, np.column_stack([values[:, indices], *context.values()])))

    p = trial["params"]
    reference = result["oracle"]["reference"]
    row = {"name": trial["name"], "features": selected["n_columns"], "mode": p["f_mode"], "f": p["f"],
           "h": p["h_min"], "tau": p["tau"], "w": p["W"], "k": reference["requested_K"],
           "studentReturn": math.expm1(trial["Y"]), "oracleReturn": math.expm1(trial["X"]),
           "objective": objective_value(trial), "teacher": trial["teacher_id"]}
    print(f"{trial['name']}: {role}, {len(charts)} wykresów, {row['features']} cech", flush=True)
    return {"row": row, "role": role, "key": selected["unit_key"], "charts": charts}, payload


OLD_MODEL_LOOP = """for (const [i,m] of meta.models.entries()) {
  option(modelSelect,m.row.name,`${m.row.name} · ${i===0?"najwyższy Y":"lider TPE"} · ${m.row.features} cech`);
}"""
MODEL_LOOP = """for (const m of meta.models) {
  option(modelSelect,m.row.name,`${m.row.name} · ${m.role} · ${m.row.features} cech`);
}
const percent = new Intl.NumberFormat("pl-PL", {style:"percent", minimumFractionDigits:2, maximumFractionDigits:2});
const oracleNumber = new Intl.NumberFormat("pl-PL", {maximumSignificantDigits:8});
function showModelSummary() {
  const {row:r,role} = meta.models.find(m=>m.row.name===modelSelect.value);
  const f = r.mode==="unlimited" ? "bez limitu" : oracleNumber.format(r.f);
  const k = r.k===null ? "" : ` · K=${r.k}`;
  $("model-summary").textContent = `${r.name} · ${role} · Student po kosztach ${percent.format(r.studentReturn)} · `
    + `Oracle ${percent.format(r.oracleReturn)} · wynik TPE ${oracleNumber.format(r.objective)}`;
  $("oracle-summary").textContent = `f=${f} · h_min=${r.h} min · τ=${oracleNumber.format(r.tau)} · W=${r.w} min${k}`
    + ` · stan po ${meta.complete} ocenach`;
}
modelSelect.addEventListener("change",showModelSummary);
showModelSummary();"""


def refresh(path):
    cfg = N.config()
    directory = N.directory(cfg)
    html = path.read_text(encoding="utf-8")
    match = META.search(html)
    if match is None or not all(k in html for k in ('id="model"', 'id="data-base25-0"', 'id="data-market-0"')):
        raise ValueError("Expected the offline v4 feature viewer")
    meta = json.loads(match[2])
    ledger = C.jread(directory / "trials.json")
    ranking = N.ranked(ledger)
    leader = ranking[0]
    best_y = min(ranking, key=lambda t: (-t["Y"], t["number"]))
    roles = [(leader, "lider TPE")]
    if best_y["name"] != leader["name"]:
        roles.append((best_y, "najwyższy zwrot Studenta"))

    data = F.ExtDev(cfg)
    times = data.ohlcv["minute_start_ns"]
    start, stop = (N.ns(meta[k]) for k in ("start", "stop"))
    first, last = map(int, np.searchsorted(times, [start, stop]))
    if last - first != 43200 or not np.array_equal(times[first:last], np.arange(start, stop, MINUTE_NS)):
        raise ValueError("Unexpected replay grid")
    replay = slice(first, last)
    market = data.cols
    valid = np.logical_and.reduce([np.isfinite(values) for values in market.values()])
    models, payload = [], []
    for trial, role in roles:
        model, blocks = build_model(directory, trial, role, meta, market, valid, replay, data)
        models.append(model)
        payload.extend(blocks)
    meta.update(models=models, complete=R.n_evaluated(ledger))
    encoded = json.dumps(meta, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    html = html[:match.start(2)] + encoded + html[match.end(2):]
    first_block = TRIAL_DATA.search(html)
    if first_block is None:
        raise ValueError("No trial chart data in template")
    html = html[:first_block.start()] + "\n".join(payload) + TRIAL_DATA.sub("", html[first_block.start():])
    if 'id="model-summary"' not in html:
        html = html.replace('<div class="controls">', '<p id="model-summary"></p>\n'
                            '  <p class="context" id="oracle-summary"></p>\n  <div class="controls">', 1)
        if OLD_MODEL_LOOP not in html:
            raise ValueError("Could not locate the original selector")
        html = html.replace(OLD_MODEL_LOOP, MODEL_LOOP, 1)
        html = html.replace('href="trilevel-v4-wyniki.html">Wyniki i wykres</a>',
                            'href="trilevel-v4-wyniki.html">Wyniki i wykres (20.11)</a>', 1)
    atomic_write_text(html, path)
    print(f"Zapisano {path} · {meta['complete']} ocen · {len(payload)} bloków danych", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path, help="existing trilevel-v4-cechy.html")
    refresh(parser.parse_args().html)
