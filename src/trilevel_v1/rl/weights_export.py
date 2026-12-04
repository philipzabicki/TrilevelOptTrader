"""Agent-readable dump of the winning model of rl_tcn_oracle_v2 (trial t145, cfg 1a3a5b95584bd6f8, seeds 37/38/39).

Reads the stored checkpoints (read only), writes every tensor as a CSV with named axes plus a lossless NPZ, a
manifest and a README, then checks that a plain NumPy forward pass on the exported tensors reproduces the stored
replay predictions (logits and argmax side).

  python -m trilevel_v1.rl.weights_export            # reports/rl_tcn_oracle_v2_t145_weights/ (+ .zip)
"""
from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STUDY = Path(r"D:\Cloud\filips19\github\TrilevelOptTrader-mlp6\data\rl\runs\tcn_oracle_v2")
FEAT = ROOT / "data" / "rl" / "features2"
OUT = ROOT / "reports" / "rl_tcn_oracle_v2_t145_weights"
AGENT_FEATURES = ROOT / "reports" / "rl_feature_audit_v1_agent" / "features.csv"
CLASSES = ["FLAT", "LONG", "SHORT"]
SIDE = {"FLAT": 0, "LONG": 1, "SHORT": -1}
MONTHS = ["2026-08", "2026-09", "2026-10"]
CHECK_PER_MONTH = 400
TOL_LOGIT = 1e-3          # fixed before the check: float64 NumPy vs float32 CUDA logits


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def r32(v) -> str:
    """Shortest text that reads back to the same float32."""
    return np.format_float_positional(np.float32(v), unique=True, trim="-") if abs(v) >= 1e-4 or v == 0 else \
        np.format_float_scientific(np.float32(v), unique=True, trim="-")


def write_matrix(path: Path, M: np.ndarray, row_name: str, rows: list[str], cols: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow([row_name, *cols])
        for i, rn in enumerate(rows):
            w.writerow([rn, *(r32(v) for v in M[i])])


# ---------------------------------------------------------------- reference forward (NumPy, float64)
def forward(W: dict, p: dict, x: np.ndarray) -> np.ndarray:
    """x (B, window, 354) model input z, current minute last -> logits (B, 3) in order FLAT, LONG, SHORT."""
    act = {"relu": lambda a: np.maximum(a, 0.0), "silu": lambda a: a / (1.0 + np.exp(-a)),
           "gelu": None}
    h = x @ W["proj.weight"].T + W["proj.bias"]                     # (B, T, d)
    T = h.shape[1]
    for i, b in enumerate(p["blocks"]):
        K, dil = b["kernel"], b["dilation"]
        span = (K - 1) * dil
        hp = np.concatenate([np.zeros((h.shape[0], span, h.shape[2])), h], axis=1)
        dw = W[f"blocks.{i}.dw.weight"][:, 0, :]                     # (d, K)
        y = np.zeros_like(h)
        for k in range(K):                                           # tap k looks (K-1-k)*dil minutes back
            y += hp[:, k * dil:k * dil + T, :] * dw[:, k]
        y += W[f"blocks.{i}.dw.bias"]
        y = y @ W[f"blocks.{i}.pw.weight"][:, :, 0].T + W[f"blocks.{i}.pw.bias"]
        h = h + act[p["act"]](y)                                     # dropout is off at inference
    r = h[:, -1, :]
    for li in range(len(p["head_widths"])):
        r = act[p["head_act"]](r @ W[f"head.{3 * li}.weight"].T + W[f"head.{3 * li}.bias"])
    k = 3 * len(p["head_widths"])
    return r @ W[f"head.{k}.weight"].T + W[f"head.{k}.bias"]


def main() -> None:
    import polars as pl
    import torch
    from trilevel_v1.students.market_only import prep

    win = json.loads((STUDY / "winner.json").read_text(encoding="utf-8"))
    p = win["params"]
    if p["layer_norm"] or p["direct_skip"] or p["act"] not in ("relu", "silu") or p["head_act"] not in ("relu", "silu"):
        raise RuntimeError("this exporter covers the t145 architecture only")
    meta = json.loads((FEAT / "meta.json").read_text(encoding="utf-8"))
    names = list(meta["columns"])
    scaler_file = Path(win["scaler"])
    sj = json.loads(scaler_file.read_text(encoding="utf-8"))
    if list(sj["columns"]) != names or sj["sha"] != "917c7021bf5d06e9":
        raise RuntimeError("scaler columns / sha")
    pp = prep.from_json(sj)
    if prep.sha(pp) != sj["sha"]:
        raise RuntimeError("scaler sha recomputed")
    fam = {}
    with open(AGENT_FEATURES, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            fam[r["feature"]] = (r["family"], r["generator"])
    OUT.mkdir(parents=True, exist_ok=True)
    d, Wn = p["d_model"], p["window"]
    ch = [f"c{i:02d}" for i in range(d)]
    hid = [f"h{i:02d}" for i in range(p["head_widths"][0])] if p["head_widths"] else []

    print("loading features2 for the check")
    with np.load(FEAT / "features.npz") as z:
        X = np.array(z["X"])
        minute = np.array(z["minute_start_ns"])
    if X.shape[1] != len(names):
        raise RuntimeError("column count")

    manifest = {"study": win["study"], "trial": win["winner"], "cfg_id": win["cfg_id"], "params": p,
                "selection_rule": win["rule"], "objective_usdc": win["value"], "classes": CLASSES,
                "side_of_class": SIDE, "input": {"features": len(names), "window_minutes": Wn,
                                                 "features_meta_sha256": meta.get("features_npz_sha256"),
                                                 "scaler_file": str(scaler_file), "scaler_file_sha256": sha(scaler_file)},
                "seeds": {}}
    rng = np.random.default_rng(37)
    for seed, sdir in win["dirs"].items():
        sdir = Path(sdir)
        ck_path = sdir / "ckpt.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        tj = json.loads((sdir / "train.json").read_text(encoding="utf-8"))
        if ck["params"] != p or ck["arch"] != "tcn_oracle_v2" or ck["classes"] != CLASSES:
            raise RuntimeError(f"s{seed}: checkpoint does not match the winner")
        if sha(ck_path) != tj["weights_sha256"]:
            raise RuntimeError(f"s{seed}: checkpoint sha differs from train.json")
        W = {k: v.numpy().astype(np.float32) for k, v in ck["model"].items()}
        od = OUT / f"s{seed}"
        od.mkdir(exist_ok=True)
        np.savez_compressed(od / "weights.npz", **W)

        # named CSVs
        write_matrix(od / "proj_weight.csv", W["proj.weight"], "channel", ch, names)
        bias = {"proj_bias": W["proj.bias"]}
        for i, b in enumerate(p["blocks"]):
            K, dil = b["kernel"], b["dilation"]
            lags = [f"lag{(K - 1 - k) * dil}" for k in range(K)]
            write_matrix(od / f"block{i}_dw_weight.csv", W[f"blocks.{i}.dw.weight"][:, 0, :], "channel", ch, lags)
            write_matrix(od / f"block{i}_pw_weight.csv", W[f"blocks.{i}.pw.weight"][:, :, 0], "out_channel", ch, ch)
            bias[f"block{i}_dw_bias"] = W[f"blocks.{i}.dw.bias"]
            bias[f"block{i}_pw_bias"] = W[f"blocks.{i}.pw.bias"]
        with open(od / "channel_biases.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["channel", *bias])
            for c in range(d):
                w.writerow([ch[c], *(r32(v[c]) for v in bias.values())])
        write_matrix(od / "head0_weight.csv", W["head.0.weight"], "hidden_unit", hid, ch)
        write_matrix(od / "head0_bias.csv", W["head.0.bias"][:, None], "hidden_unit", hid, ["bias"])
        write_matrix(od / "head_out_weight.csv", W["head.3.weight"], "class", CLASSES, hid)
        write_matrix(od / "head_out_bias.csv", W["head.3.bias"][:, None], "class", CLASSES, ["bias"])

        # plain input-weight norms per feature (descriptive, not an importance measure)
        P = W["proj.weight"].astype(np.float64)
        nrm = np.sqrt((P ** 2).sum(0))
        order = np.argsort(-nrm)
        with open(od / "input_weight_norms.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["rank", "j", "feature", "family", "generator", "l2_norm_proj_column", "max_abs_proj_column"])
            for rk, j in enumerate(order):
                f_, g_ = fam.get(names[j], ("", ""))
                w.writerow([rk + 1, j, names[j], f_, g_, repr(float(nrm[j])), repr(float(np.abs(P[:, j]).max()))])

        # check: NumPy forward on exported tensors vs stored replay predictions
        Wl = {k: np.load(od / "weights.npz")[k].astype(np.float64) for k in W}
        chk = {"rows": 0, "max_abs_logit_diff": 0.0, "side_equal": True}
        for m in MONTHS:
            pr = pl.read_parquet(sdir / m / "prediction.parquet")
            sel = np.sort(rng.choice(pr.height, CHECK_PER_MONTH, replace=False))
            sel = np.unique(np.r_[0, sel, pr.height - 1])
            rows = pr["decision_row"].to_numpy()[sel]
            if not np.array_equal(minute[rows], pr["minute_ns"].to_numpy()[sel]):
                raise RuntimeError("decision row timestamps")
            idx = rows[:, None] + np.arange(-Wn + 1, 1)[None, :]
            Zw = prep.apply(np.ascontiguousarray(X[idx.reshape(-1)]), pp).reshape(len(rows), Wn, -1)
            lg = forward(Wl, p, Zw.astype(np.float64))
            ref = np.stack([pr[f"logit_{c.lower()}"].to_numpy()[sel] for c in CLASSES], 1).astype(np.float64)
            side = np.array([SIDE[CLASSES[k]] for k in lg.argmax(1)])
            chk["rows"] += len(rows)
            chk["max_abs_logit_diff"] = max(chk["max_abs_logit_diff"], float(np.abs(lg - ref).max()))
            chk["side_equal"] &= bool(np.array_equal(side, pr["side"].to_numpy()[sel]))
        chk["ok"] = chk["side_equal"] and chk["max_abs_logit_diff"] <= TOL_LOGIT
        chk["tolerance"] = TOL_LOGIT
        if not chk["ok"]:
            raise RuntimeError(f"s{seed}: forward check failed {chk}")
        res = {}
        for m in MONTHS:
            rj = json.loads((sdir / m / "result.json").read_text(encoding="utf-8"))
            res[m] = {"pnl_usdc": rj["replay"]["pnl_usdc"], "fees": rj["replay"]["fees"],
                      "openings": rj["replay"]["openings"], "closed_score_usdc": rj["closed_score"]["score_usdc"]}
        manifest["seeds"][seed] = {
            "checkpoint": str(ck_path), "checkpoint_sha256": tj["weights_sha256"], "best_epoch": ck["best_epoch"],
            "best_july_ce_5050": ck["best_ce"], "epochs_run": tj["epochs_run"], "n_params": tj["n_params"],
            "training_rows": tj["training_rows_range"], "replay": res, "forward_check": chk,
            "tensors": {k: list(v.shape) for k, v in W.items()}}
        print(f"s{seed}: {chk}")

    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "feature_order.csv").write_text(
        "j,feature,family,generator,scaler_median,scaler_mean,scaler_scale\n" + "".join(
            f"{j},{n},{fam.get(n, ('', ''))[0]},{fam.get(n, ('', ''))[1]},{repr(float(pp['median'][j]))},"
            f"{repr(float(pp['mean'][j]))},{repr(float(pp['scale'][j]))}\n" for j, n in enumerate(names)),
        encoding="utf-8")
    readme(manifest)
    zp = OUT.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(OUT.parent).as_posix())
    print(f"written {OUT} and {zp} ({zp.stat().st_size / 2 ** 20:.1f} MiB)")


def readme(m: dict) -> None:
    p = m["params"]
    blocks = "\n".join(f"| {i} | {b['kernel']} | {b['dilation']} | {(b['kernel'] - 1) * b['dilation']} | "
                       f"`block{i}_dw_weight.csv` columns `lag{(b['kernel'] - 1) * b['dilation']}` … `lag0` |"
                       for i, b in enumerate(p["blocks"]))
    seeds = "\n".join(
        f"| {s} | {v['best_epoch']} / {v['epochs_run']} | {v['best_july_ce_5050']:.6f} | "
        + " | ".join(f"{v['replay'][mm]['pnl_usdc']:,.0f}" for mm in MONTHS)
        + f" | {v['forward_check']['rows']} rows, max Δlogit {v['forward_check']['max_abs_logit_diff']:.1e}, sides equal |"
        for s, v in m["seeds"].items())
    txt = f"""# rl_tcn_oracle_v2 winner t145: weights for review

Trial **t{m['trial']}** (cfg `{m['cfg_id']}`) of study `{m['study']}`: the leader by the study rule
(`{m['selection_rule']}`), objective {m['objective_usdc']:,.2f} USDC. **No trial beat FLAT**; this is the
least-losing configuration, not a working strategy. One configuration, three independently trained models (seeds
37/38/39); they are not an ensemble, each was replayed on its own.

## What the model does
Input at decision minute `t` (feature timestamp, UTC): the model input `z` of the **{p['window']} minutes
t−{p['window'] - 1} … t** (current minute last) × **354 features2 columns** in the order of `feature_order.csv`.
`z = float32((x − mean) / scale)`, non-finite `x` replaced by the training median first (scaler
`train_before_july.json`, same file as the feature audit). Output: 3 logits **FLAT, LONG, SHORT**; the replay
takes the argmax as the target position (FLAT 0, LONG +1, SHORT −1). Training target: soft labels of Oracle `t68`,
early stopping on July soft CE.

```
h = z @ proj.weight.T + proj.bias                # (window, {p['d_model']}): same projection for every minute
for block i:                                     # causal residual block, zero left padding inside the window
    y[t, c] = dw.bias[c] + Σ_k dw.weight[c, k] · h[t − lag_k, c]     # depthwise: each channel only with itself
    y = y @ pw.weight.T + pw.bias                # pointwise: mixes channels (out_channel × in_channel)
    h = h + {p['act']}(y)                            # dropout {p['dropout']:.3f} only in training
r = h[last minute]                               # ({p['d_model']},)
u = {p['head_act']}(r @ head0.weight.T + head0.bias)       # ({p['head_widths'][0]},), dropout {p['head_dropout']:.3f} only in training
logits = u @ head_out.weight.T + head_out.bias   # (3,) FLAT, LONG, SHORT
```
A position earlier than the window start counts as zero in every block. Receptive field {p['receptive_field']}
minutes > window {p['window']}: the last {p['receptive_field'] - p['window']} lags reach only padding.

| block | kernel | dilation | span (min) | taps |
|---|---|---|---|---|
{blocks}

## Files (per seed folder `s37/`, `s38/`, `s39/`)
| file | shape | rows × columns |
|---|---|---|
| `proj_weight.csv` | {p['d_model']} × 354 | channel `c00…c{p['d_model'] - 1:02d}` × feature name |
| `blockN_dw_weight.csv` | {p['d_model']} × kernel | channel × `lagL` = weight on the minute L minutes before (lag0 = same minute) |
| `blockN_pw_weight.csv` | {p['d_model']} × {p['d_model']} | out_channel × in_channel |
| `channel_biases.csv` | {p['d_model']} rows | proj bias and dw / pw biases of every block, per channel |
| `head0_weight.csv`, `head0_bias.csv` | {p['head_widths'][0]} × {p['d_model']} | hidden unit `h00…` × channel |
| `head_out_weight.csv`, `head_out_bias.csv` | 3 × {p['head_widths'][0]} | class FLAT / LONG / SHORT × hidden unit |
| `input_weight_norms.csv` | 354 rows | L2 and max \\|w\\| of each feature's projection column, sorted. Descriptive only: not an importance measure (later layers and correlated inputs decide the effect) |
| `weights.npz` | all tensors | lossless float32, original PyTorch names and shapes (`blocks.i.dw.weight` is `(d, 1, K)`, `pw` `(d, d, 1)`) |

CSV values are the shortest decimal text that reads back to the same float32. Channels have no meaning of their own;
they are only indices shared across files (channel `cNN` of `proj` feeds `cNN` of block 0, and so on).

Top level: `manifest.json` (params, hashes, training and replay results per seed, check results),
`feature_order.csv` (input order with family, generator and scaler median / mean / scale).

## Seeds
| seed | best epoch / run | July CE 50/50 | PnL Aug | PnL Sep | PnL Oct | forward check |
|---|---|---|---|---|---|---|
{seeds}

The check runs the NumPy forward pass above on the exported tensors for {CHECK_PER_MONTH}+2 rows of every replay
month, with the window rebuilt from features2 and the scaler, against the logits stored in `prediction.parquet`
(tolerance {TOL_LOGIT} fixed in advance; argmax side must be equal).

Source: checkpoints under `{STUDY}` (worktree TrilevelOptTrader-mlp6, read only). Regenerate:
`$env:PYTHONPATH = "src"; .venv-rl\\Scripts\\python.exe -m trilevel_v1.rl.weights_export`.
Feature meanings and statistics: `reports/rl_feature_audit_v1_agent/`.
"""
    (OUT / "README.md").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
