"""Reference forward of t136 with the ORIGINAL training code of rl_tcn_oracle_v3 (worktree TrilevelOptTrader-mlp6).

Run with PYTHONPATH=<mlp6>/src so that `trilevel_v1` is the mlp6 package (tcn_oracle2.build_model, mlp_oracle.gather /
setup_torch, prep). A forward hook on the last TCN block records its output; the value of the newest position is the
87-D vector of the decision row. Used by trilevel_v1.rl.t136_ppo check (rl worktree) to compare with what PPO receives.

    python scripts/rl_t136_reference_forward.py --ckpt C --scaler S --features F --rows r1,r2 --eval-batch B --out O.npz
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import trilevel_v1
    from trilevel_v1.rl import mlp_oracle as V1
    from trilevel_v1.rl import tcn_oracle2 as T2
    from trilevel_v1.students.market_only import prep
    torch = V1.setup_torch()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    rows = np.asarray([int(x) for x in a.rows.split(",")], np.int64)
    with np.load(a.features) as z:
        X = z["X"]
        Xs = np.array(X[rows.min() - 1:rows.max() + 1])
    Xs[np.isinf(Xs)] = np.nan                                   # as mlp_oracle3.Data
    pp = prep.from_json(json.load(open(a.scaler, encoding="utf-8")))
    Z = torch.from_numpy(prep.apply(Xs, pp)).cuda()
    model = T2.build_model(Z.shape[1], ck["params"]).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    got = {}
    h = model.blocks[-1].register_forward_hook(lambda m, i, o: got.__setitem__("h", o.detach()))
    off = torch.arange(-T2.canon(ck["params"])["window"] + 1, 1, device="cuda", dtype=torch.int64)
    idx = torch.from_numpy(rows - (rows.min() - 1)).cuda()
    with torch.no_grad():
        lg = model(V1.gather(Z, idx, off))[0]
    h.remove()
    vec = got["h"][:, :, -1].float().cpu().numpy()
    np.savez_compressed(a.out, rows=rows, vec=vec, logits=lg.float().cpu().numpy(),
                        package=np.asarray(str(trilevel_v1.__file__)))
    print(json.dumps({"rows": rows.tolist(), "package": trilevel_v1.__file__, "vec_shape": list(vec.shape)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
