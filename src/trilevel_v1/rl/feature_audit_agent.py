"""Agent-readable export of the features2 HTML audit (reports/rl_feature_audit_v1_html).

Reads only the built HTML package: data/index.js for the per-feature statistics and data/f/<j>/<YYYY-MM>.js for
minute values, so every number equals what the HTML shows. Writes plain CSV / JSONL / Markdown to
reports/rl_feature_audit_v1_agent/ and offers a query command for minute windows (raw value and model input z).

  python -m trilevel_v1.rl.feature_audit_agent export
  python -m trilevel_v1.rl.feature_audit_agent query <name or fragment> --around "2025-05-04 22:36" --pm 10
  python -m trilevel_v1.rl.feature_audit_agent query <name> --from "2026-08-01 00:00" --to "2026-08-01 06:00"
  python -m trilevel_v1.rl.feature_audit_agent find <fragment>
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import re
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HTML = ROOT / "reports" / "rl_feature_audit_v1_html"
OUT = ROOT / "reports" / "rl_feature_audit_v1_agent"
MS_MIN = 60_000


def _load_js(path: Path, prefix: str) -> dict:
    s = path.read_text(encoding="utf-8")
    i = s.index(prefix) + len(prefix)
    return json.loads(s[i:].rstrip().rstrip(";"))


_IDX: dict | None = None


def index() -> dict:
    global _IDX
    if _IDX is None:
        _IDX = _load_js(HTML / "data" / "index.js", "FX.index=")
    return _IDX


def utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


def row_utc(r: int) -> str:
    return utc(index()["t0_ms"] + r * MS_MIN)


def utc_row(s: str) -> int:
    s = s.strip().replace("T", " ").rstrip("Z")
    dt = datetime.strptime(s[:16], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
    return (int(dt.timestamp() * 1000) - index()["t0_ms"]) // MS_MIN


def period_of(r: int) -> str:
    for p in index()["periods"]:
        if p["r0"] <= r < p["r1"]:
            return p["id"]
    return "outside"


# ---------------------------------------------------------------- minute data (decoder of the HTML chunks)
_PUT = re.compile(r'FX\.put\("([^"]+)",(\{.*?\}),"([^"]*)"\);')


def _dec_f64(enc: int, b64: str, n: int) -> np.ndarray:
    b = zlib.decompress(base64.b64decode(b64), -15)
    a = np.frombuffer(b, np.uint8)
    if enc == 0:
        u = a.view(np.uint64).copy()
    else:
        u = a.reshape(8, n).T.copy().view(np.uint64).reshape(n)
        if enc == 2:
            u = np.bitwise_xor.accumulate(u)
        elif enc == 3:
            u = np.cumsum(u, dtype=np.uint64)
    return u.view(np.float64)


def _chunk(j: int, key: str) -> tuple[int, np.ndarray]:
    s = (HTML / "data" / "f" / f"{j:03d}" / f"{key}.js").read_text(encoding="ascii")
    m = _PUT.search(s)
    meta = json.loads(m.group(2))
    return meta["r0"], _dec_f64(meta["enc"], m.group(3), meta["n"])


def minutes(j: int, r0: int, r1: int) -> np.ndarray:
    """Raw float64 values of feature j for rows [r0, r1), lossless."""
    out = np.empty(r1 - r0, np.float64)
    for m in index()["months"]:
        a, b = m["r0"], m["r1"]
        lo, hi = max(a, r0), min(b, r1)
        if lo < hi:
            c0, x = _chunk(j, m["key"])
            out[lo - r0:hi - r0] = x[lo - c0:hi - c0]
    return out


def model_input(j: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """prep.apply for one column: non-finite -> training median, z = float32((x - mean) / scale)."""
    f = index()["features"][j]
    fin = np.isfinite(x)
    xi = np.where(fin, x, f["median"])
    return ((xi - f["mean"]) / f["scale"]).astype(np.float32), ~fin


def resolve(q: str) -> list[int]:
    feats = index()["features"]
    if q.isdigit() and int(q) < len(feats):
        return [int(q)]
    exact = [f["j"] for f in feats if f["name"] == q]
    return exact or [f["j"] for f in feats if q.lower() in f["name"].lower()]


# ---------------------------------------------------------------- export
def _num(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)
    return v


def export() -> None:
    d = index()
    OUT.mkdir(parents=True, exist_ok=True)
    F, S, SF = d["features"], d["stats"], d["stat_fields"]
    pid = [p for p in d["stat_periods"]]
    key_p = ["train", "july", "replay"]
    key_f = ["share_nan", "share_zero", "n_unique", "top_value_share", "min", "max", "p50", "iqr", "change_share",
             "longest_missing_run", "z_share_imputed", "z_min", "z_max", "z_n_abs_gt5", "z_n_abs_gt10"]
    syn = set(d["syn"])

    # features.csv: one row per feature
    with open(OUT / "features.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        head = ["j", "feature", "family", "generator", "key", "trials", "unit", "lookback", "definition", "source",
                "flags", "first_finite_utc", "lead_missing_rows", "missing_after_lead_dev", "scaler_median",
                "scaler_mean", "scaler_scale", "ks_july", "july_median_shift_iqr", "july_iqr_ratio"]
        head += [f"{p}_{k}" for p in key_p for k in key_f] + ["notes", "params_json"]
        w.writerow(head)
        for f in F:
            st = S[f["j"]]
            row = [f["j"], f["name"], f["family"], f["generator"], f["key"],
                   ";".join(f"{t['trial']}#{t['position']}" for t in f["trials"]), f["unit"], f["lookback"],
                   f["definition"], f["source"], ";".join(x.removeprefix("flag_") for x in f["flags"]),
                   f["first_finite_utc"], f["lead_missing"], f["missing_after_lead"], f["median"], f["mean"],
                   f["scale"], f["ks_july"], f["july_median_shift_iqr"], f["july_iqr_ratio"]]
            for p in key_p:
                v = st.get(p)
                row += [(v[SF.index(k)] if v else None) for k in key_f]
            row += [" | ".join(f["notes"]), json.dumps(f["params"], sort_keys=True)]
            w.writerow([_num(x) for x in row])

    # period_stats.csv: long, every stat for every period
    with open(OUT / "period_stats.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["j", "feature", "period", "period_rows", *SF, "longest_missing_run_start_utc",
                    "z_argmax_abs_utc"])
        for f in F:
            for p in pid:
                v = S[f["j"]].get(p)
                if not v:
                    continue
                pm = d["period_meta"][p]["rows"]
                a = v[SF.index("longest_missing_run_start")]
                b = v[SF.index("z_argmax_abs")]
                w.writerow([_num(x) for x in [f["j"], f["name"], p, f"{pm[0]}-{pm[1]}", *v,
                                              row_utc(int(a)) if a is not None else None,
                                              row_utc(int(b)) if b is not None else None]])

    # monthly.csv: calendar months of the full range
    M, ref = d["mon"], d["mon_train_ref"]
    with open(OUT / "monthly.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["j", "feature", "month", "periods", "n", "share_nan", "median", "drift_median_iqr_vs_train",
                    "share_abs_z_gt5", "share_abs_z_gt10", "median_z"])
        for f in F:
            j = f["j"]
            for k, m in enumerate(d["months"]):
                med, iqr = M["median"][j][k], ref["iqr"][j]
                dr = (med - ref["median"][j]) / iqr if med is not None and iqr else None
                kind = "+".join(p["id"] for p in d["periods"] if p["r0"] < m["r1"] and m["r0"] < p["r1"])
                w.writerow([_num(x) for x in [j, f["name"], m["key"], kind, M["n"][j][k], M["share_nan"][j][k], med,
                                              dr, M["share_gt5"][j][k], M["share_gt10"][j][k], M["median_z"][j][k]]])

    # anomalies.csv and nan_runs.csv
    with open(OUT / "anomalies.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["j", "feature", "rank", "row", "utc", "period", "raw", "z", "imputed", "synthetic"])
        for f in F:
            for k, a in enumerate(d["anom"][f["j"]]):
                w.writerow([_num(x) for x in [f["j"], f["name"], k + 1, a["r"], row_utc(a["r"]), period_of(a["r"]),
                                              a["raw"], a["z"], int(a["imp"]), int(a["syn"])]])
    with open(OUT / "nan_runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["j", "feature", "rank", "start_row", "start_utc", "last_utc", "minutes", "synthetic_minutes",
                    "period"])
        for f in F:
            for k, a in enumerate(d["nanruns"][f["j"]]):
                w.writerow([f["j"], f["name"], k + 1, a["r0"], row_utc(a["r0"]), row_utc(a["r0"] + a["len"] - 1),
                            a["len"], a["syn"], period_of(a["r0"])])

    # features.jsonl: everything about one feature on one line
    with open(OUT / "features.jsonl", "w", encoding="utf-8") as fh:
        for f in F:
            j = f["j"]
            o = dict(f)
            o["stats"] = {p: (dict(zip(SF, S[j][p])) if S[j].get(p) else None) for p in pid}
            o["anomalies_after_warmup_top15"] = [dict(a, utc=row_utc(a["r"]), period=period_of(a["r"]))
                                                 for a in d["anom"][j]]
            o["nan_runs_top8"] = [dict(a, utc=row_utc(a["r0"]), period=period_of(a["r0"])) for a in d["nanruns"][j]]
            o["monthly"] = {m["key"]: {k: M[k][j][i] for k in M} for i, m in enumerate(d["months"])}
            fh.write(json.dumps(o, ensure_ascii=False) + "\n")

    prov = {k: d[k] for k in ("built_utc", "source", "checks", "thresholds", "warm", "n", "ndev", "t0_ms", "periods",
                              "replay_months", "period_meta", "stat_fields", "corr_meta")}
    prov["months"] = [dict(m, first_utc=row_utc(m["r0"]), last_utc=row_utc(m["r1"] - 1)) for m in d["months"]]
    prov["synthetic_rows"] = [{"row": r, "utc": row_utc(r), "period": period_of(r)} for r in sorted(syn)]
    (OUT / "provenance.json").write_text(json.dumps(prov, ensure_ascii=False, indent=1), encoding="utf-8")

    _self_check()
    _readme(d)
    size = sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
    print(f"written {OUT} ({size / 2 ** 20:.1f} MiB)")


def _self_check() -> None:
    """Minute decoder + model input against check/vectors.js (raw from features.npz, z from prep.apply)."""
    V = _load_js(HTML / "check" / "vectors.js", "FX.vectors=")
    rows = np.array(V["rows"])
    n = 0
    for j in range(len(index()["features"])):
        x = np.empty(len(rows))
        for m in index()["months"]:
            sel = (rows >= m["r0"]) & (rows < m["r1"])
            if sel.any():
                c0, c = _chunk(j, m["key"])
                x[sel] = c[rows[sel] - c0]
        if j == 0:  # the window reader on one span as well
            assert np.array_equal(minutes(0, int(rows[0]), int(rows[-1]) + 1)[rows - rows[0]], x, equal_nan=True)
        z, imp = model_input(j, x)
        for i in range(len(rows)):
            e = V["raw"][i][j]
            ok_raw = (np.isnan(x[i]) and V["raw_kind"][i][j] == "nan") if e is None else (x[i] == float(e))
            if not ok_raw or float(z[i]) != float(V["z"][i][j]):
                raise AssertionError(f"mismatch j={j} row={rows[i]}: raw {x[i]!r} vs {e}, z {z[i]!r} vs {V['z'][i][j]}")
            n += 1
    print(f"self-check: {n} raw + z values equal to features.npz / prep.apply")
    (OUT / "self_check.json").write_text(json.dumps({"compared": n, "rows": len(rows), "equal": True,
                                                     "reference": "reports/rl_feature_audit_v1_html/check/vectors.js"}),
                                         encoding="utf-8")


def _readme(d: dict) -> None:
    ck = d["checks"]
    per = "\n".join(f"| `{p['id']}` | {p['kind']} | {p['r0']}–{p['r1'] - 1} | {row_utc(p['r0'])} → "
                    f"{row_utc(p['r1'] - 1)} | {p['label']} |" for p in d["periods"])
    th = "\n".join(f"| `{k}` | {v} |" for k, v in d["thresholds"].items())
    fam = {}
    for f in d["features"]:
        fam.setdefault(f["family"], [0, {}])
        fam[f["family"]][0] += 1
        for fl in f["flags"]:
            fam[f["family"]][1][fl] = fam[f["family"]][1].get(fl, 0) + 1
    fams = "\n".join(f"| {k} | {v[0]} | " + ", ".join(f"{a.removeprefix('flag_')} {b}" for a, b in sorted(v[1].items()))
                     + " |" for k, v in fam.items())
    txt = f"""# features2 audit — agent export

Machine-readable copy of `reports/rl_feature_audit_v1_html/` (built {d['built_utc']}). Same numbers as the HTML;
narrative causes and conclusions are in `reports/rl_feature_audit_v1.md`, train/July tables of the audit in
`reports/rl_feature_audit_v1/` (correlated pairs: `corr_pairs_strong.csv`, co-missing groups: `co_missing_groups.json`).

## Source
- features2 `rl-features-2.0`: `{d['source']['features_npz']}`, file SHA-256 `{ck['features_npz_sha256']}`,
  X SHA-256 `{ck['x_sha256']}`, {d['n']} rows × 354 columns, 60 s grid {ck['first_minute_utc']} → {ck['last_minute_utc']} UTC.
- Scaler `train_before_july.json` (SHA-256 `{ck['scaler_file_sha256']['mlp_oracle_v6']}`, identical in MLP v6 and
  TCN v2, prep sha `{ck['scaler_sha_stored']}`, fitted on the {ck['scaler_n_rows']} training rows). Replay rows are
  described only: they fit no scaler, threshold or flag.
- Model input = `prep.apply`: non-finite raw → training median, `z = float32((x − mean) / scale)`.

## Time
- Row `r` ↔ feature timestamp `t` (UTC minute start) = `{row_utc(0)} + r minutes`; information available at
  `t + 60 s`. Split by the launcher's target `t+1`. All times in UTC, `YYYY-MM-DD HH:MM`.

| period id | kind | rows | UTC | meaning |
|---|---|---|---|---|
{per}

Statistic periods in `period_stats.csv`: `warmup`, `train`, `july`, `train_YYYY-MM` (training rows of one month),
`replay_YYYY-MM`, `replay` (three replay months together). Monthly drift is against the training median / IQR.

## Files
| file | content |
|---|---|
| `features.csv` | one row per feature: metadata, audit flags, scaler, key stats for train / july / replay, notes, generator params |
| `features.jsonl` | one JSON line per feature with everything below (grep by name) |
| `period_stats.csv` | long table: feature × period × {len(d['stat_fields'])} statistics (raw and z) |
| `monthly.csv` | feature × calendar month (whole range incl. warm-up and replays): NaN share, median, drift, \\|z\\|>5 / >10 |
| `anomalies.csv` | top 15 \\|z\\| per feature after warm-up, ≥ 60 rows apart, with UTC, period, raw, z, imputed, synthetic |
| `nan_runs.csv` | the 8 longest NaN runs per feature (whole range, warm-up included) |
| `provenance.json` | hashes and checks, thresholds, periods, months, the {len(d['syn'])} synthetic (repaired) minutes |
| `self_check.json` | decoder check of this export against features.npz / prep.apply |

Stat fields: `{', '.join(d['stat_fields'])}`. `share_*` are fractions of the period's rows; `n_unique` /
`top_value_share` over finite values; `z_*` are the model input (imputed values included, `z_share_imputed` = share
of rows imputed); `longest_*_run_start` / `z_argmax_abs` are rows (UTC columns added in the CSV).
Empty cell = not defined (e.g. z in warm-up, which the network never sees).

## Families and flags
| family | features | flags |
|---|---|---|
{fams}

Flag thresholds (from the audit, fitted on train / July only):

| threshold | value |
|---|---|
{th}

## Minute values
Exact float64 raw values and model input for any window, read from the HTML package (no full-table load):

```
$env:PYTHONPATH = "src"
.venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.feature_audit_agent find adx_9adb
.venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.feature_audit_agent query adx_9adb17f5e72c56e1_d_plus_di --around "2025-05-04 22:36" --pm 5
.venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.feature_audit_agent query log_return_1m --from "2026-08-01 00:00" --to "2026-08-01 02:00" --csv out.csv
```
Columns: `row, utc, period, raw, z, imputed, synthetic`; `raw` is `nan` for a missing value, `imputed=1` means the
model saw the training median. `--max-rows` (default 2000) guards the terminal.

Regenerate: `.venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.feature_audit_agent export` (after the HTML build).
"""
    (OUT / "README.md").write_text(txt, encoding="utf-8")


# ---------------------------------------------------------------- CLI
def cmd_query(a) -> None:
    js = resolve(a.feature)
    if len(js) != 1:
        names = [index()["features"][j]["name"] for j in js]
        sys.exit(f"{len(js)} features match {a.feature!r}" + (": " + ", ".join(names[:30]) if names else ""))
    j = js[0]
    n = index()["n"]
    if a.around:
        c = utc_row(a.around)
        r0, r1 = c - a.pm, c + a.pm + 1
    else:
        r0, r1 = utc_row(a.from_), utc_row(a.to) + 1
    r0, r1 = max(r0, 0), min(r1, n)
    if r1 <= r0:
        sys.exit("empty window (range is " + row_utc(0) + " → " + row_utc(n - 1) + ")")
    if r1 - r0 > a.max_rows and not a.csv:
        sys.exit(f"{r1 - r0} rows > --max-rows {a.max_rows}; narrow the window or use --csv")
    x = minutes(j, r0, r1)
    z, imp = model_input(j, x)
    syn = set(index()["syn"])
    out = open(a.csv, "w", newline="", encoding="utf-8") if a.csv else sys.stdout
    w = csv.writer(out, lineterminator="\n")
    if not a.csv:
        print(f"# {index()['features'][j]['name']} (j={j}), rows {r0}-{r1 - 1}", file=out)
    w.writerow(["row", "utc", "period", "raw", "z", "imputed", "synthetic"])
    for i in range(r1 - r0):
        r = r0 + i
        w.writerow([r, row_utc(r), period_of(r), repr(float(x[i])), repr(float(z[i])), int(imp[i]), int(r in syn)])
    if a.csv:
        out.close()
        print(f"{r1 - r0} rows -> {a.csv}")


def cmd_find(a) -> None:
    for j in resolve(a.fragment):
        f = index()["features"][j]
        print(f"{j}\t{f['name']}\t{f['family']}\t{f['generator']}\t{','.join(x.removeprefix('flag_') for x in f['flags'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("export")
    q = sp.add_parser("query")
    q.add_argument("feature", help="exact name, fragment (must match one feature) or column index")
    q.add_argument("--around")
    q.add_argument("--pm", type=int, default=30, help="minutes on each side of --around")
    q.add_argument("--from", dest="from_")
    q.add_argument("--to")
    q.add_argument("--csv")
    q.add_argument("--max-rows", type=int, default=2000)
    f = sp.add_parser("find")
    f.add_argument("fragment")
    a = ap.parse_args()
    if a.cmd == "export":
        export()
    elif a.cmd == "query":
        if not a.around and not (a.from_ and a.to):
            ap.error("give --around or --from and --to")
        cmd_query(a)
    else:
        cmd_find(a)


if __name__ == "__main__":
    main()
