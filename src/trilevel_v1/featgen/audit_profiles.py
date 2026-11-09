"""VP / RP audit against the source on the real minute grid (contract §5), all source horizons incl. long and `all`.

For every source default horizon (VP short 1440 / medium 10080 / long 43200 / all; RP short 60 / medium 3600 /
long 20000 / all) and both profiles, from the common anchor (first minute of the frozen range):
  full      the source batch builder (features/volume_profile_fixed_range.py, reaction_profile_fixed_grid.py, commit
            of configs/feature_generators.json source, imported read-only from a temporary copy) and our generator
            on the same rows: outputs on valid candles, and the final profile STATE (raw profile / scale of that
            horizon) compared exactly;
  chunks    our generator over random chunks with the state saved to disk and loaded between chunks (featgen/
            state.py) == uninterrupted run (bit-identical outputs and state);
  restart   point reading after a save/load at minute T: the outputs at T+1.. of the loaded state == uninterrupted;
            the source save_state / load_state round trip continues identically too (its state at T vs ours);
  cold      restart WITHOUT state from a shorter history (start at T - L for several L): error at T+1.. vs the
            anchored state (what a cold live start would get; 'all' never converges — that is why the state is kept).
Row rules: rows are minutes of the grid; a missing candle is a NaN row for both programs. Outputs at missing
candles are NaN in ours (contract), the source writes values from an undefined bin there — excluded from the
comparison and counted. Results -> data/results/featgen/profiles_audit.json.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from . import data, profiles, registry, state

OUT = data.ROOT / "data/results/featgen"
VP_H = {"short": 1440, "medium": 10080, "long": 43200, "all": None}
RP_H = {"short": 60, "medium": 3600, "long": 20000, "all": None}
VP_DEFAULT = {"step": 5, "local_window": 2, "neighbor_bins": 2, "sigma_divisor": 4.0, "min_sigma": 2.5}
RP_DEFAULT = {"bin_size": 5, "local_window": 64, "neighbor_bins": 3.0}


def _import_copy(path: Path, name: str):
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(path, tmp / f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, tmp / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, tmp


def _cmp(a, b, rows):
    a, b = a[rows], b[rows]
    same_nan = np.array_equal(np.isnan(a), np.isnan(b))
    m = ~np.isnan(a) & ~np.isnan(b)
    d = np.abs(a[m] - b[m])
    rel = d / np.maximum(np.abs(b[m]), 1e-300)
    return {"rows": int(rows.sum()), "nan_pattern_equal": bool(same_nan), "bitwise_equal": bool(np.array_equal(a, b, equal_nan=True)),
            "max_abs": float(d.max()) if d.size else 0.0, "max_rel": float(rel.max()) if rel.size else 0.0}


def _ours(family, params, cols, cuts=None, tmpdir=None):
    gen = registry.make(family, params)
    if cuts is None:
        return gen.run(cols), gen
    parts = []
    n = cols["close"].shape[0]
    for i, (a, b) in enumerate(zip(np.r_[0, cuts], np.r_[cuts, n])):
        parts.append(gen.run({k: v[a:b] for k, v in cols.items()}))
        f = state.save(gen, family, params, Path(tmpdir) / f"s{i}.npz", {"rows_done": int(b)})
        gen, _ = state.load(f, family, params)
    return np.vstack(parts), gen


def run(source_dir: str, n_rows: int | None = None, seed: int = 37) -> dict:
    o = data.load_ohlcv()
    cols = {k: o[k] for k in ("open", "high", "low", "close", "volume")}
    if n_rows:
        cols = {k: v[:n_rows] for k, v in cols.items()}
    n = cols["close"].shape[0]
    valid = np.ones(n, bool)
    for k in cols:
        valid &= np.isfinite(cols[k])
    vp_src, t1 = _import_copy(Path(source_dir) / "features/volume_profile_fixed_range.py", "vp_src")
    rp_src, t2 = _import_copy(Path(source_dir) / "features/reaction_profile_fixed_grid.py", "rp_src")
    rng = np.random.default_rng(seed)
    res = {"rows": n, "valid_rows": int(valid.sum()), "missing_rows": int((~valid).sum()),
           "zero_volume_valid_rows": int((valid & (cols["volume"] == 0)).sum()), "anchor_row": 0,
           "source_versions": {"vp": vp_src.FEATURE_VERSION, "rp": rp_src.FEATURE_VERSION}, "VP": {}, "RP": {}}
    tmpd = Path(tempfile.mkdtemp())
    # ---- source batch, all 4 horizons at once (source config = defaults; price grids as the source)
    t0 = time.perf_counter()
    vp_feat, vp_state = vp_src.build_volume_profile_feature_matrix_from_arrays(cols["high"], cols["low"], cols["volume"])
    rp_feat, rp_state = rp_src.build_reaction_profile_feature_matrix_from_arrays(cols["open"], cols["high"], cols["low"], cols["close"], None)
    res["source_batch_s"] = time.perf_counter() - t0
    vcols = list(vp_state["feature_columns"])
    rcols = list(rp_state["feature_columns"])
    T = int(0.7 * n)
    cuts = np.sort(rng.choice(np.arange(1, n), 12, replace=False))
    for fam, H, defaults, feat, st_src, names in (("VP", VP_H, VP_DEFAULT, vp_feat, vp_state, vcols),
                                                  ("RP", RP_H, RP_DEFAULT, rp_feat, rp_state, rcols)):
        for hname, hl in H.items():
            p = dict(defaults, half_life=hl)
            t0 = time.perf_counter()
            ours, gen = _ours(fam, p, cols)
            t_full = time.perf_counter() - t0
            outs = registry.outputs(fam, p)
            k = len(outs)                      # source column blocks per horizon, same output order as ours
            hi = list(H).index(hname)
            sel = list(range(hi * k, hi * k + k))
            assert all(names[j].startswith(f"{fam.lower()}_{hname}_") for j in sel)
            r = {"params": p, "full_s": t_full, "state_bytes": state.nbytes(gen),
                 "outputs_vs_source": _cmp(ours, feat[:, sel], valid)}
            hs = st_src["horizons"][hname]
            if fam == "VP":
                src_prof = hs["raw_profile"] * hs["global_scale"]
                our_prof = gen.buf * gen.scale[0]
                r["state_vs_source"] = {"raw_bitwise": bool(np.array_equal(hs["raw_profile"], gen.buf)),
                                        "scale_equal": bool(hs["global_scale"] == gen.scale[0]),
                                        "profile_max_rel": float(np.max(np.abs(src_prof - our_prof)) / max(src_prof.max(), 1e-300))}
            else:
                k = len(gen.sup)
                ssup = hs["support_profile"][:k]
                sres = hs["resistance_profile"][:k]
                r["state_vs_source"] = {"raw_bitwise": bool(np.array_equal(ssup, gen.sup) and np.array_equal(sres, gen.res)),
                                        "source_bins_beyond_our_grid_all_zero": bool(
                                            not np.any(hs["support_profile"][k:]) and not np.any(hs["resistance_profile"][k:])),
                                        "scale_equal": bool(hs["global_scale"] == gen.scale[0])}
            # chunks with save / load on disk
            ch, gch = _ours(fam, p, cols, cuts, tmpd)
            r["chunks_save_load_bitwise"] = bool(np.array_equal(ch, ours, equal_nan=True))
            r["chunks_final_state_bitwise"] = all(np.array_equal(a, b) for a, b in
                                                  zip(state._arrays(gch).values(), state._arrays(gen).values()))
            # restart at T: point reading after save/load
            g1 = registry.make(fam, p)
            g1.run({k: v[:T] for k, v in cols.items()})
            f = state.save(g1, fam, p, tmpd / "restart.npz", {"rows_done": T})
            g2, _ = state.load(f, fam, p)
            after = g2.run({k: v[T:T + 2000] for k, v in cols.items()})
            r["restart_point_reading_bitwise"] = bool(np.array_equal(after, ours[T:T + 2000], equal_nan=True))
            # cold restart without state from shorter histories
            cold = {}
            for L in (1440, 10080, 43200, 129600, 259200):
                if T - L < 0:
                    continue
                g3 = registry.make(fam, p)
                g3.run({k: v[T - L:T] for k, v in cols.items()})
                c3 = g3.run({k: v[T:T + 1440] for k, v in cols.items()})
                ref = ours[T:T + 1440]
                m = np.isfinite(c3) & np.isfinite(ref)
                d = np.abs(c3[m] - ref[m])
                cold[str(L)] = {"max_abs": float(d.max()) if d.size else None,
                                "max_rel_to_ref_scale": float(d.max() / max(np.nanmax(np.abs(ref)), 1e-300)) if d.size else None,
                                "nan_mismatch": int(np.sum(np.isfinite(c3) != np.isfinite(ref)))}
            r["cold_restart_vs_anchor_next_1440"] = cold
            res[fam][hname] = r
    # source state round trip continues identically (source save_state / load_state)
    m = T
    vs = vp_src.build_volume_profile_feature_matrix_from_arrays(cols["high"][:m], cols["low"][:m], cols["volume"][:m],
                                                                keep_mask=np.zeros(m, bool))[1]
    vp_src.save_state(vs, tmpd / "vp_src_state")
    vl = vp_src.load_state(tmpd / "vp_src_state")
    ok = True
    for hname, hl in VP_H.items():
        g1 = registry.make("VP", dict(VP_DEFAULT, half_life=hl))
        g1.run({k: v[:m] for k, v in cols.items()})
        ok &= bool(np.array_equal(vl["horizons"][hname]["raw_profile"], g1.buf) and vl["horizons"][hname]["global_scale"] == g1.scale[0])
    res["source_state_roundtrip_equals_ours_at_T_VP"] = ok
    rs = rp_src.build_reaction_profile_feature_matrix_from_arrays(cols["open"][:m], cols["high"][:m], cols["low"][:m],
                                                                  cols["close"][:m], None, keep_mask=np.zeros(m, bool))[1]
    rp_src.save_state(rs, tmpd / "rp_src_state")
    rl = rp_src.load_state(tmpd / "rp_src_state")
    ok = True
    for hname, hl in RP_H.items():
        g1 = registry.make("RP", dict(RP_DEFAULT, half_life=hl))
        g1.run({k: v[:m] for k, v in cols.items()})
        k = len(g1.sup)
        ok &= bool(np.array_equal(rl["horizons"][hname]["support_profile"][:k], g1.sup)
                   and np.array_equal(rl["horizons"][hname]["resistance_profile"][:k], g1.res)
                   and rl["horizons"][hname]["global_scale"] == g1.scale[0])
    res["source_state_roundtrip_equals_ours_at_T_RP"] = ok
    res["restart_T_row"] = T
    for t in (t1, t2, tmpd):
        shutil.rmtree(t, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    from hlhist.io import atomic_write_json
    if not n_rows:
        atomic_write_json(res, OUT / "profiles_audit.json")
    return res


if __name__ == "__main__":
    import sys
    c = json.loads((data.ROOT / "configs/feature_generators.json").read_text(encoding="utf-8"))
    r = run(c["source"]["local_path"], int(sys.argv[1]) if len(sys.argv) > 1 else None)
    print(json.dumps(r, indent=1, default=str)[:20000])
