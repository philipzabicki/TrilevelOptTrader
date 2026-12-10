"""Interactive offline HTML explorer of the 354 features2 predictors (MLP v6 / TCN v2), built on the audit
reports/rl_feature_audit_v1.md.

    python -m trilevel_v1.rl.feature_audit_html            # build reports/rl_feature_audit_v1_html/
    python -m trilevel_v1.rl.feature_audit_html --verify   # + headless browser checks (Playwright, local Chrome)

Read-only: the features2 archive, its meta, the stored training scaler of the studies and the audit tables. Nothing
here changes a generator, the feature set, the scaler or a model, and nothing is trained.

Every row of features2 is exported (2025-03-22 10:48 .. 2026-11-02 23:59 UTC), including the warm-up and the replay
months August..October 2026. The replay rows are only described: the scaler, the audit thresholds and the training
statistics come from the rows before July exactly as in the audit.

Raw values keep their float64 bits: per feature and calendar month the column is stored losslessly (deflate of the
plain / byte-shuffled / xor-delta / integer-delta bytes, whichever is smallest) as base64 in a small .js file that the
page loads on demand with a <script> tag (works from file:// without a server). The model input is recomputed in the
browser with the production formula of students.market_only.prep.apply (float64 arithmetic, rounded to float32), and
--verify compares it with prep.apply on the same rows.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import shutil
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from trilevel_v1.rl import feature_audit as FA

OUTH = FA.WT / "reports" / "rl_feature_audit_v1_html"
ASSETS = Path(__file__).resolve().parent / "feature_audit_html_assets"
BUCKET = 240                    # rows per overview bucket (4 h): min / max / missing count per bucket
TOP_ANOM = 15                   # largest |z| events per feature over the whole table
ANOM_SEP = 60                   # minimum distance in rows between two listed events
HIST_BINS = 80
STAT_FIELDS = ("n", "n_finite", "share_nan", "share_zero", "n_unique", "top_value_share", "min", "max", "mean",
               "std", "p0.1", "p1", "p50", "p99", "p99.9", "iqr", "change_share", "longest_const_run",
               "longest_missing_run", "longest_missing_run_start", "z_share_imputed", "z_min", "z_max", "z_p0.1",
               "z_p50", "z_p99.9", "z_n_abs_gt5", "z_n_abs_gt10", "z_share_abs_gt5", "z_share_abs_gt10",
               "z_argmax_abs")
SUMMARY_FLAGS = ("flag_missing", "flag_any_missing_after_warmup", "flag_near_constant", "flag_extreme_z",
                 "flag_spike_sd", "flag_drift_july")

# causes verified in the audit (reports/rl_feature_audit_v1.md, sections 2-4); matched on the feature name
NOTES = [
    ("rp_", "_center_dist", "Brak strukturalny: odległość od środka poziomów nie istnieje, gdy w oknie nie ma żadnego "
     "wsparcia / oporu (sb == 0). Po warm-upie to jedyne NaN w zbiorze; 0 nakładania z minutami syntetycznymi. "
     "Skaler wstawia medianę treningu (typowa odległość), sieć nie dostaje flagi braku. Audyt §2."),
    ("rp_", "_all_", "Horyzont `all` nie ma zaniku: wartości narastają od 2025-03-22, stąd drift lipca i replayów "
     "względem treningu. Audyt §4."),
    ("vp_", "log_density_ratio", "Podłoga eps = 1e-6: pusty sąsiedni koszyk cenowy daje log(1e-6 / gęstość) ok. -14..-21, "
     "rozkład dwumodalny, |z| do ~220. Wzór w featgen/profiles.py. Audyt §3."),
    ("adx_", "_di", "+DI / -DI mogą przekroczyć 0..100: licznik (+DM / -DM) i mianownik (TR) mają różne wygładzanie "
     "(np. KAMA vs NW_COS). Ekstremum 2025-05-04 22:36 (z = 248) na obserwowanej świecy. Audyt §3."),
    ("chaikin_", "", "Skoki przy małym wolumenie w mianowniku (np. 2026-01-01 20:43, 205,3); przyczyna sprawdzona "
     "tylko na poziomie wzoru. Audyt §3."),
    ("last_known_funding_rate", "", "W lipcu 77% minut na stopie bazowej 1,25e-5 (sprawdzone w surowych rekordach "
     "fundingu); opóźnienie publikacji 60 s to założenie konfiguracji. Audyt §3-4."),
    ("candle_range_relative", "", "Prawdziwy krach 2025-10-10 21:15-21:21: |z| do 95,5. Audyt §3."),
]


def _f(v):
    if v is None:
        return None
    v = float(v)
    return v if np.isfinite(v) else None


def enc_f64(x: np.ndarray) -> tuple[int, str]:
    """Lossless float64 -> (encoding id, base64 of raw deflate). 0 plain, 1 shuffle, 2 xor-delta + shuffle,
    3 integer delta (mod 2^64) + shuffle; the smallest wins."""
    u = np.ascontiguousarray(x, np.float64).view(np.uint64)
    sh = lambda a: a.view(np.uint8).reshape(-1, 8).T.copy().tobytes()
    xd = u.copy()
    xd[1:] = u[1:] ^ u[:-1]
    dd = u.copy()
    dd[1:] = u[1:] - u[:-1]
    cands = [u.tobytes(), sh(u), sh(xd), sh(dd)]
    best = None
    for k, b in enumerate(cands):
        co = zlib.compressobj(6, zlib.DEFLATED, -15)
        c = co.compress(b) + co.flush()
        if best is None or len(c) < len(best[1]):
            best = (k, c)
    return best[0], base64.b64encode(best[1]).decode("ascii")


def enc_u8(x: np.ndarray) -> str:
    co = zlib.compressobj(6, zlib.DEFLATED, -15)
    return base64.b64encode(co.compress(np.ascontiguousarray(x, np.uint8).tobytes()) + co.flush()).decode("ascii")


def runs(mask: np.ndarray):
    m = np.r_[False, mask, False].astype(np.int8)
    d = np.diff(m)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


class Build:
    def __init__(self, log=FA.log):
        from trilevel_v1.students.market_only import prep
        self.log = log
        t0 = time.perf_counter()
        self.meta = FA._j(FA.FEAT / "meta.json")
        self.names = list(self.meta["columns"])
        log("hashing features.npz")
        self.npz_sha = FA.sha_file(FA.FEAT / "features.npz")
        with np.load(FA.FEAT / "features.npz") as z:
            self.minute = np.array(z["minute_start_ns"])
            self.avail = np.array(z["avail_ns"])
            self.syn = np.array(z["synthetic"]).astype(bool)
            X = z["X"]
            import hashlib
            self.x_sha = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
            self.Xf = np.asfortranarray(X)
            del X
        self.n = len(self.minute)
        log(f"loaded {self.n} x {self.Xf.shape[1]} in {time.perf_counter() - t0:.1f} s")
        # scaler of both studies
        sc = {}
        for k in ("tcn_oracle_v2", "mlp_oracle_v6"):
            p = FA.RUNS[k] / "scalers" / "train_before_july.json"
            sc[k] = {"path": str(p), "sha256": FA.sha_file(p), "json": FA._j(p)}
        s = sc["tcn_oracle_v2"]["json"]
        self.med, self.mu, self.sc = (np.asarray(s[k], np.float64) for k in ("median", "mean", "scale"))
        self.pp = {"median": self.med, "mean": self.mu, "scale": self.sc}
        self.prep = prep
        dcs = {k: FA._j(FA.RUNS[k] / "data_counts.json") for k in ("tcn_oracle_v2", "mlp_oracle_v6")}
        self.dc = dcs["tcn_oracle_v2"]
        ndev = int(self.meta["dev_rows"])
        ms = int(np.searchsorted(self.minute, FA.ns(FA.JULY)))
        t = np.arange(self.n)
        elig = (t >= FA.WARM) & (t <= ndev - 2)
        train = np.flatnonzero(elig & (t + 1 < ms))
        july = np.flatnonzero(elig & (t + 1 >= ms) & (t + 1 < ndev))
        self.ndev, self.ms = ndev, ms
        self.train_r = (int(train[0]), int(train[-1]) + 1)
        self.july_r = (int(july[0]), int(july[-1]) + 1)
        self.months_replay = {k: (v["feature_rows"][0], v["feature_rows"][1] + 1) for k, v in self.dc["months"].items()}
        aud = FA._j(FA.OUT / "provenance_split.json")
        g = np.diff(self.minute)
        self.checks = {
            "features_npz_sha256": self.npz_sha, "meta_sha256": self.meta["sha256"],
            "features_npz_sha256_equal_meta": self.npz_sha == self.meta["sha256"],
            "x_sha256": self.x_sha, "x_sha256_equal_meta": self.x_sha == self.meta["x_sha256"],
            "meta_json_sha256": FA.sha_file(FA.FEAT / "meta.json"),
            "rows": self.n, "rows_equal_meta": self.n == int(self.meta["rows"]),
            "columns_354": len(self.names) == 354,
            "plan_features_sha256_equal": {k: FA._j(FA.RUNS[k] / "plan.json").get("features_sha256") == self.npz_sha
                                           for k in ("tcn_oracle_v2", "mlp_oracle_v6")},
            "data_counts_feature_sha256_equal": {k: (d.get("feature_meta") or {}).get("sha256") == self.npz_sha
                                                 for k, d in dcs.items()},
            "scaler_file_sha256": {k: v["sha256"] for k, v in sc.items()},
            "scaler_files_identical": sc["tcn_oracle_v2"]["sha256"] == sc["mlp_oracle_v6"]["sha256"],
            "scaler_columns_equal_meta_order": {k: list(v["json"]["columns"]) == self.names for k, v in sc.items()},
            "scaler_sha_stored": s["sha"], "scaler_sha_recomputed": prep.sha(self.pp),
            "scaler_n_rows": s["n_rows"],
            "scaler_refit_equal_audit": aud["split"]["scaler_refit"],
            "grid_step_60s_all_rows": bool((g == FA.NS_MIN).all()),
            "avail_equals_minute_plus_60s": bool((self.avail - self.minute == FA.NS_MIN).all()),
            "first_minute_utc": FA.utc(self.minute[0]), "last_minute_utc": FA.utc(self.minute[-1]),
            "range_equal_meta": [FA.utc(self.minute[0]), FA.utc(self.minute[-1])]
                                == [r[:16] for r in self.meta["range_utc"]],
            "split_train_rows": [self.train_r[0], self.train_r[1] - 1, len(train)],
            "split_july_rows": [self.july_r[0], self.july_r[1] - 1, len(july)],
            "split_equal_launcher": all(len(train) == d["training_rows"] and [self.train_r[0], self.train_r[1] - 1]
                                        == d["training_rows_range"] and len(july) == d["valid_rows"]
                                        and [self.july_r[0], self.july_r[1] - 1] == d["valid_rows_range"]
                                        for d in dcs.values()),
            "replay_rows_equal_between_studies": dcs["tcn_oracle_v2"]["months"] == dcs["mlp_oracle_v6"]["months"],
            "synthetic_rows_total": int(self.syn.sum()), "synthetic_rows_dev": int(self.syn[:ndev].sum()),
            "synthetic_rows_replay_period": int(self.syn[ndev:].sum()),
        }
        # prep.apply on a block equals the per-column formula used in the browser
        blk = slice(self.train_r[0], self.train_r[0] + 2000)
        za = prep.apply(np.ascontiguousarray(self.Xf[blk]), self.pp)
        zb = np.column_stack([FA.z_col(self.Xf[blk, j], self.med[j], self.mu[j], self.sc[j]) for j in range(354)])
        self.checks["z_col_equals_prep_apply_block"] = bool(np.array_equal(za, zb))
        bad = [k for k, v in self.checks.items() if v is False or (isinstance(v, dict) and False in v.values())]
        if bad:
            raise RuntimeError(f"provenance checks failed: {bad}")
        log(f"checks ok: {json.dumps({k: v for k, v in self.checks.items() if isinstance(v, bool)})}")

    # ------------------------------------------------------------------------------------------------ periods
    def periods(self) -> list[dict]:
        n, W = self.n, FA.WARM
        P = [{"id": "warmup", "label": "Warm-up generatorów", "r0": 0, "r1": W, "kind": "warmup"},
             {"id": "train", "label": "Trening (cel t+1 < 2026-07-01)", "r0": self.train_r[0], "r1": self.train_r[1],
              "kind": "train"},
             {"id": "july", "label": "Walidacja: lipiec (cel t+1 w lipcu)", "r0": self.july_r[0],
              "r1": self.july_r[1], "kind": "july"},
             {"id": "gap_jul", "label": "Ostatnia minuta lipca (cel w sierpniu, poza podziałem)",
              "r0": self.july_r[1], "r1": self.ndev, "kind": "none"}]
        prev = self.ndev
        for k, (a, b) in self.months_replay.items():
            if a > prev:
                P.append({"id": f"gap_{k}", "label": "Ostatnia minuta miesiąca (bez decyzji w replayu)",
                          "r0": prev, "r1": a, "kind": "none"})
            P.append({"id": f"replay_{k}", "label": f"REPLAY {k} (decyzje replayu)", "r0": a, "r1": b,
                      "kind": "replay"})
            prev = b
        P.append({"id": "after", "label": "Po replayach (koniec października + 1-2 listopada)", "r0": prev, "r1": n,
                  "kind": "none"})
        return P

    def months(self) -> list[dict]:
        out = []
        cur = None
        keys = np.array([FA.utc(m)[:7] for m in self.minute[::60]])     # month changes only at full hours
        for k in sorted(set(keys)):
            a = int(np.searchsorted(self.minute, FA.ns(f"{k}-01T00:00:00Z")))
            y, mo = int(k[:4]), int(k[5:])
            b = int(np.searchsorted(self.minute, FA.ns(f"{y + (mo == 12)}-{(mo % 12) + 1:02d}-01T00:00:00Z")))
            out.append({"key": k, "r0": a, "r1": b, "first_minute_ns": int(self.minute[a])})
        if out[0]["r0"] != 0 or out[-1]["r1"] != self.n or any(x["r1"] != y["r0"] for x, y in zip(out, out[1:])):
            raise RuntimeError("month chunks do not tile the table")
        return out

    # ------------------------------------------------------------------------------------------------ per feature
    def feature(self, j: int, months: list[dict], P: dict, train_stats: dict) -> dict:
        x = np.ascontiguousarray(self.Xf[:, j])
        d = OUTH / "data" / "f" / f"{j:03d}"
        d.mkdir(parents=True, exist_ok=True)
        nbytes = 0
        for m in months:
            e, b64 = enc_f64(x[m["r0"]:m["r1"]])
            s = f'FX.put("{j}/{m["key"]}",{{"enc":{e},"n":{m["r1"] - m["r0"]},"r0":{m["r0"]}}},"{b64}");\n'
            (d / f"{m['key']}.js").write_text(s, encoding="ascii")
            nbytes += len(s)
        # overview: min / max of the finite values and the count of non-finite rows per 240-row bucket
        nb = -(-self.n // BUCKET)
        pad = np.full(nb * BUCKET, np.nan)
        pad[:self.n] = np.where(np.isfinite(x), x, np.nan)
        R = pad.reshape(nb, BUCKET)
        nan = np.isnan(R)
        nan[-1, self.n - (nb - 1) * BUCKET:] = False                     # padding is not missing
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mn, mx = np.nanmin(R, 1), np.nanmax(R, 1)
        e1, b1 = enc_f64(mn)
        e2, b2 = enc_f64(mx)
        s = (f'FX.put("{j}/ov",{{"nb":{nb},"bucket":{BUCKET},"enc_min":{e1},"enc_max":{e2}}},'
             f'["{b1}","{b2}","{enc_u8(nan.sum(1))}"]);\n')
        (d / "ov.js").write_text(s, encoding="ascii")
        nbytes += len(s)

        z = FA.z_col(x, self.med[j], self.mu[j], self.sc[j])
        fin = np.isfinite(x)
        # largest |z| events, at least ANOM_SEP rows apart
        a = np.abs(z.astype(np.float64))
        a[:FA.WARM] = -1.0                                          # warm-up rows never reach the network
        cand = np.argsort(-a, kind="stable")[:20000]
        picked = []
        for r in cand:
            if all(abs(int(r) - q) >= ANOM_SEP for q in picked):
                picked.append(int(r))
                if len(picked) >= TOP_ANOM:
                    break
        anom = [{"r": r, "raw": _f(x[r]), "z": float(z[r]), "imp": bool(not fin[r]), "syn": bool(self.syn[r])}
                for r in picked]
        # missing runs: leading warm-up run and the longest runs after it
        s0, e0 = runs(~fin)
        lead = int(e0[0]) if len(s0) and s0[0] == 0 else 0
        rr = [(int(a_), int(b_)) for a_, b_ in zip(s0, e0) if a_ > 0]
        rr.sort(key=lambda t: -(t[1] - t[0]))
        nanruns = [{"r0": a_, "len": b_ - a_, "syn": int(self.syn[a_:b_].sum())} for a_, b_ in rr[:8]]
        n_after = int((~fin[lead:]).sum())
        # histograms on the training range p0.1..p99.9 (raw)
        ts = train_stats
        lo, hi = ts.get("p0.1"), ts.get("p99.9")
        if lo is None or hi is None or not hi > lo:
            lo, hi = (ts.get("min") or 0.0), (ts.get("max") or 1.0)
            if not hi > lo:
                lo, hi = lo - 0.5, lo + 0.5
        edges = np.linspace(lo, hi, HIST_BINS + 1)
        hist = {}
        for pid, (r0, r1) in (("train", P["train"]), ("july", P["july"]), ("replay", (P["replay_2026-08"][0],
                                                                                      P["replay_2026-10"][1]))):
            if pid == "replay":
                v = np.concatenate([x[P[f"replay_{k}"][0]:P[f"replay_{k}"][1]] for k in self.months_replay])
            else:
                v = x[r0:r1]
            f_ = v[np.isfinite(v)]
            c, _ = np.histogram(np.clip(f_, lo, hi), edges)
            hist[pid] = {"c": c.tolist(), "below": int((f_ < lo).sum()), "above": int((f_ > hi).sum()),
                         "nan": int((~np.isfinite(v)).sum()), "n": int(len(v))}
        # calendar months by feature timestamp t: missing share, median, share |z| > 5 / 10, median z
        mon = {"share_nan": [], "median": [], "share_gt5": [], "share_gt10": [], "median_z": [], "n": []}
        for m in months:
            v, zz = x[m["r0"]:m["r1"]], z[m["r0"]:m["r1"]]
            f_ = v[np.isfinite(v)]
            mon["n"].append(int(len(v)))
            mon["share_nan"].append(float((~np.isfinite(v)).mean()))
            mon["median"].append(_f(np.median(f_)) if len(f_) else None)
            az = np.abs(zz)
            mon["share_gt5"].append(float((az > 5).mean()))
            mon["share_gt10"].append(float((az > 10).mean()))
            mon["median_z"].append(float(np.median(zz)))
        # descriptive statistics of the replay decision rows (audit functions; nothing is fitted on them)
        rep = {}
        for k, (r0, r1) in self.months_replay.items():
            rep[f"replay_{k}"] = (r0, r1)
        recs = {}
        for pid, (r0, r1) in rep.items():
            recs[pid] = self._stats(x[r0:r1], j)
        allr = np.concatenate([x[r0:r1] for r0, r1 in rep.values()])
        recs["replay"] = self._stats(allr, j)
        # z_argmax relative to the concatenation -> absolute row
        if recs["replay"].get("z_argmax_abs") is not None:
            k_ = int(recs["replay"]["z_argmax_abs"])
            for r0, r1 in rep.values():
                if k_ < r1 - r0:
                    recs["replay"]["z_argmax_abs"] = r0 + k_
                    break
                k_ -= r1 - r0
            recs["replay"]["longest_missing_run_start"] = None      # not contiguous
        for pid, (r0, r1) in rep.items():
            if recs[pid].get("z_argmax_abs") is not None:
                recs[pid]["z_argmax_abs"] = r0 + int(recs[pid]["z_argmax_abs"])
            if (recs[pid].get("longest_missing_run_start") or -1) >= 0:
                recs[pid]["longest_missing_run_start"] = r0 + int(recs[pid]["longest_missing_run_start"])
        return {"j": j, "bytes": nbytes, "anom": anom, "nanruns": nanruns, "lead_missing": lead,
                "missing_after_lead": n_after, "hist": {"lo": float(lo), "hi": float(hi), "bins": HIST_BINS, **hist},
                "mon": mon, "replay_stats": recs}

    def _stats(self, v: np.ndarray, j: int) -> dict:
        r = FA.col_stats(v)
        r.update(FA.z_stats(v, FA.z_col(v, self.med[j], self.mu[j], self.sc[j])))
        return {k: _f(r.get(k)) if r.get(k) is not None else None for k in STAT_FIELDS}

    # ------------------------------------------------------------------------------------------------ run
    def run(self) -> dict:
        log = self.log
        if OUTH.exists():
            shutil.rmtree(OUTH)
        (OUTH / "data" / "f").mkdir(parents=True)
        Pl = self.periods()
        P = {p["id"]: (p["r0"], p["r1"]) for p in Pl}
        months = self.months()
        inv = pl.read_csv(FA.OUT / "inventory.csv", infer_schema_length=None)
        summ = pl.read_csv(FA.OUT / "feature_summary.csv", infer_schema_length=None)
        tab = pl.read_parquet(FA.OUT / "feature_period_stats.parquet")
        aud_periods = {k: tuple(v["rows"]) for k, v in FA._j(FA.OUT / "provenance_split.json")["split"]["periods"]
                       .items()}
        if aud_periods["train"] != P["train"] or aud_periods["july"] != P["july"] or aud_periods["warmup"] != P["warmup"]:
            raise RuntimeError("audit periods differ from the launcher split")
        if inv["feature"].to_list() != self.names or summ["feature"].to_list() != self.names:
            raise RuntimeError("audit tables are not in the column order")
        train_stats = {r["feature"]: r for r in tab.filter(pl.col("period") == "train").iter_rows(named=True)}
        log("exporting 354 features (month chunks, overview, statistics)")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(FA.THREADS) as ex:
            res = list(ex.map(lambda j: self.feature(j, months, P, train_stats[self.names[j]]), range(354)))
        log(f"  done in {time.perf_counter() - t0:.0f} s, {sum(r['bytes'] for r in res) / 2 ** 30:.2f} GiB of chunks")

        # period statistics: audit periods (dev) + replay periods (descriptive)
        per_ids = ["warmup", "train", "july"] + sorted(p for p in tab["period"].unique().to_list()
                                                      if p.startswith("train_"))
        rep_ids = [f"replay_{k}" for k in self.months_replay] + ["replay"]
        stats = {}
        rows_by = {(r["feature"], r["period"]): r for r in tab.iter_rows(named=True)}
        for j, nm in enumerate(self.names):
            out = {}
            for pid in per_ids:
                r = rows_by[(nm, pid)]
                vals = [_f(r.get(k)) for k in STAT_FIELDS]
                a0 = aud_periods[pid][0]
                ia, il = STAT_FIELDS.index("z_argmax_abs"), STAT_FIELDS.index("longest_missing_run_start")
                if vals[ia] is not None:
                    vals[ia] = a0 + int(vals[ia])
                if vals[il] is not None and vals[il] >= 0:
                    vals[il] = a0 + int(vals[il])
                else:
                    vals[il] = None
                out[pid] = vals
            for pid in rep_ids:
                rs = res[j]["replay_stats"][pid]
                out[pid] = [rs[k] for k in STAT_FIELDS]
            stats[j] = out
        period_meta = {pid: {"rows": list(aud_periods[pid]), "source": "audyt (feature_period_stats)"}
                       for pid in per_ids}
        for k, (a, b) in self.months_replay.items():
            period_meta[f"replay_{k}"] = {"rows": [a, b], "source": "opis replayu (te same funkcje audytu)"}
        period_meta["replay"] = {"rows": [self.months_replay["2026-08"][0], self.months_replay["2026-10"][1]],
                                 "source": "opis replayu: suma trzech miesięcy (bez ostatnich minut miesięcy)"}

        feats = []
        ks = {r["feature"]: r for r in pl.read_csv(FA.OUT / "ks_july.csv").iter_rows(named=True)}
        for j, (ir, sr) in enumerate(zip(inv.iter_rows(named=True), summ.iter_rows(named=True))):
            nm = self.names[j]
            notes = [t for a, b, t in NOTES if nm.startswith(a) and b in nm]
            if not notes:
                notes = [t for a, b, t in NOTES if a in nm and b in nm]
            trials = json.loads(ir["trials"]) if ir["trials"] else []
            feats.append({
                "j": j, "name": nm, "family": ir["family"], "generator": ir["generator"], "key": ir["key"] or "",
                "trials": trials, "source": ir["source"], "definition": ir["definition"], "unit": ir["unit"],
                "lookback": ir["interval_lookback"] or "", "params": json.loads(ir["params"]) if ir["params"] else {},
                "median": float(self.med[j]), "mean": float(self.mu[j]), "scale": float(self.sc[j]),
                "flags": [f for f in SUMMARY_FLAGS if sr[f]],
                "ks_july": _f(ks[nm]["ks_july_vs_train"]),
                "july_median_shift_iqr": _f(sr["july_median_shift_iqr"]),
                "july_iqr_ratio": _f(sr["july_iqr_ratio"]),
                "first_finite_utc": sr["first_finite_utc"],
                "lead_missing": res[j]["lead_missing"], "missing_after_lead": res[j]["missing_after_lead"],
                "notes": notes,
            })
        corrz = np.load(FA.OUT / "corr_train_sample.npz")
        if list(corrz["names"]) != self.names:
            raise RuntimeError("correlation order differs")
        index = {
            "built_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "source": {"features_npz": str(FA.FEAT / "features.npz"), "meta": str(FA.FEAT / "meta.json"),
                       "scaler": {k: str(FA.RUNS[k] / "scalers" / "train_before_july.json")
                                  for k in ("tcn_oracle_v2", "mlp_oracle_v6")},
                       "audit": "reports/rl_feature_audit_v1.md", "audit_tables": "reports/rl_feature_audit_v1/"},
            "checks": self.checks, "thresholds": FA.TH, "warm": FA.WARM, "n": self.n, "ndev": self.ndev,
            "t0_ms": int(self.minute[0] // 10 ** 6), "bucket": BUCKET, "months": months, "periods": Pl,
            "replay_months": {k: list(v) for k, v in self.months_replay.items()},
            "syn": np.flatnonzero(self.syn).tolist(), "stat_fields": list(STAT_FIELDS), "period_meta": period_meta,
            "stat_periods": per_ids + rep_ids, "features": feats, "stats": [stats[j] for j in range(354)],
            "hist": [r["hist"] for r in res], "anom": [r["anom"] for r in res],
            "nanruns": [r["nanruns"] for r in res],
            "mon": {k: [r["mon"][k] for r in res] for k in res[0]["mon"]},
            "mon_train_ref": {"median": [_f(train_stats[nm]["median"]) for nm in self.names],
                              "iqr": [_f(train_stats[nm]["iqr"]) for nm in self.names]},
            "corr_meta": {"rows": int(len(corrz["sample_rows"])), "seed": FA.SEED,
                          "min_common": FA.TH["corr_min_common"],
                          "period": "losowa próba 200 000 wierszy treningu (cel t+1 < 2026-07-01), seed 37"},
        }
        (OUTH / "data" / "index.js").write_text("window.FX=window.FX||{};FX.index=" + json.dumps(index, separators=(",", ":"),
                                                                         allow_nan=False) + ";\n", encoding="utf-8")
        cz = {k: np.round(np.nan_to_num(corrz[k], nan=-9.0), 4).astype(np.float64).ravel().tolist()
              for k in ("pearson_raw", "spearman_raw", "pearson_after_scaler")}
        cz["n_common"] = corrz["n_common"].astype(np.int64).ravel().tolist()
        (OUTH / "data" / "corr.js").write_text("FX.corr=" + json.dumps(cz, separators=(",", ":")) + ";\n",
                                               encoding="ascii")
        self.write_vectors(Pl)
        for p in ASSETS.iterdir():
            dst = OUTH / ("index.html" if p.name == "index.html" else f"assets/{p.name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
        (OUTH / "README.md").write_text(README.format(**self.checks), encoding="utf-8")
        size = sum(p.stat().st_size for p in OUTH.rglob("*") if p.is_file())
        files = sum(1 for p in OUTH.rglob("*") if p.is_file())
        log(f"report: {files} files, {size / 2 ** 30:.2f} GiB")
        return {"files": files, "bytes": size}

    def write_vectors(self, Pl) -> None:
        """Expected values for the browser check: rows of every feature (first / last row, NaN rows, synthetic
        rows, random rows, the four named cases), raw float64 and prep.apply on the full row."""
        rng = np.random.default_rng(FA.SEED)
        rows = set([0, self.n - 1, FA.WARM, self.train_r[1] - 1, self.july_r[0], self.ndev - 1, self.ndev])
        rows |= set(rng.integers(0, self.n, 40).tolist())
        rows |= set(np.flatnonzero(self.syn)[::40].tolist())
        cases = {}
        nm = {n: j for j, n in enumerate(self.names)}
        # the four browser cases
        j = nm["log_return_1m"]
        cases["base25"] = {"j": j, "r": int(np.searchsorted(self.minute, FA.ns("2026-03-10T14:37:00Z")))}
        j = nm["rp_c39589c79ba53959_short_resistance_center_dist"]
        xs = self.Xf[:, j]
        r = int(np.searchsorted(self.minute, FA.ns("2025-05-08T08:03:00Z")))
        if np.isfinite(xs[r]):
            raise RuntimeError("expected the structural RP gap at 2025-05-08 08:03")
        cases["rp_gap"] = {"j": j, "r": r}
        j = nm["vp_16f07dd6b28f7446_short_log_density_ratio_to_current_bin_minus_1"]
        xv = self.Xf[:, j]
        cand = np.flatnonzero((xv < -12) & (np.arange(self.n) >= self.train_r[0]) & (np.arange(self.n) < self.train_r[1]))
        cases["vp_floor"] = {"j": j, "r": int(cand[len(cand) // 2])}
        j = nm["adx_9adb17f5e72c56e1_d_plus_di"]
        cases["adx_peak"] = {"j": j, "r": int(np.searchsorted(self.minute, FA.ns("2025-05-04T22:36:00Z")))}
        for c in cases.values():
            rows |= set(range(c["r"] - 2, c["r"] + 3))
        # NaN rows of a few features
        for j in range(25, 354, 7):
            nn = np.flatnonzero(~np.isfinite(self.Xf[FA.WARM:, j]))
            if len(nn):
                rows.add(int(FA.WARM + nn[0]))
        rows = np.array(sorted(r for r in rows if 0 <= r < self.n))
        Z = self.prep.apply(np.ascontiguousarray(self.Xf[rows]), self.pp)
        R = np.ascontiguousarray(self.Xf[rows])
        vec = {"rows": rows.tolist(), "minute_ms": (self.minute[rows] // 10 ** 6).tolist(),
               "raw": [[(None if not np.isfinite(v) else repr(float(v))) for v in R[i]] for i in range(len(rows))],
               "raw_kind": [["nan" if np.isnan(v) else ("pinf" if v == np.inf else ("ninf" if v == -np.inf else "f"))
                             for v in R[i]] for i in range(len(rows))],
               "z": [[repr(float(v)) for v in Z[i]] for i in range(len(rows))],
               "syn": self.syn[rows].astype(int).tolist(), "cases": cases}
        for c in cases.values():
            c["utc"] = FA.utc(self.minute[c["r"]])
            c["raw"] = _f(self.Xf[c["r"], c["j"]])
            c["raw_repr"] = repr(float(self.Xf[c["r"], c["j"]]))
            c["z_repr"] = repr(float(self.prep.apply(self.Xf[c["r"]:c["r"] + 1], self.pp)[0, c["j"]]))
            c["name"] = self.names[c["j"]]
        (OUTH / "check").mkdir(exist_ok=True)
        (OUTH / "check" / "vectors.js").write_text("FX.vectors=" + json.dumps(vec, separators=(",", ":")) + ";\n",
                                                   encoding="ascii")


README = """# Eksplorator cech features2 (MLP v6 / TCN v2)

Otwórz `index.html` (podwójne kliknięcie; działa z dysku, bez serwera i bez sieci).

- Dane: `data/rl/features2/features.npz` (SHA-256 {features_npz_sha256}), {rows} wierszy x 354 cechy,
  {first_minute_utc} .. {last_minute_utc} UTC, w tym warm-up i replaye sierpień-październik.
- Skaler: `train_before_july.json` z `tcn_oracle_v2` i `mlp_oracle_v6` (identyczne pliki), prep sha {scaler_sha_stored},
  {scaler_n_rows} wierszy treningu.
- Odtworzenie (worktree TrilevelOptTrader-rl):

      $env:PYTHONPATH = "src"
      .venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.feature_audit_html            # budowa (~kilka min)
      .venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.feature_audit_html --verify   # + kontrole w przeglądarce

  Budowa czyta tabele audytu `reports/rl_feature_audit_v1/` (polecenie `python -m trilevel_v1.rl.feature_audit stats`
  i `corr` je odtwarza). Kontrole zapisują `check/verification.json` i zrzuty ekranu w `check/`.
"""


def main() -> None:
    from trilevel_v1.featgen.campaign4 import high_qos
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="run the headless browser checks after the build")
    ap.add_argument("--verify-only", action="store_true", help="only the browser checks on an existing build")
    a = ap.parse_args()
    high_qos()
    if not a.verify_only:
        Build().run()
    if a.verify or a.verify_only:
        from trilevel_v1.rl import feature_audit_html_verify as V
        V.main()


if __name__ == "__main__":
    main()
