"""L = 1 controls of the neural campaign (docs/neural_students_contract.md §9): LightGBM-15 T1 / T2 on the common
support (raw BASE+ with native missing values + the 8 context columns) and the constant FLAT / LONG / SHORT requests."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json

from .. import v2common as V
from . import exec as EX


def lgbm_params(cc: dict, objective: str, num_class: int | None = None) -> dict:
    p = {"objective": objective, "num_leaves": cc["num_leaves"], "max_depth": cc["max_depth"],
         "learning_rate": cc["learning_rate"], "min_data_in_leaf": cc["min_data_in_leaf"],
         "lambda_l2": cc["lambda_l2"], "lambda_l1": cc["lambda_l1"], "max_bin": cc["max_bin"], "seed": cc["seed"],
         "deterministic": True, "force_row_wise": True, "num_threads": cc["num_threads"], "verbosity": -1,
         "bagging_fraction": 1.0, "feature_fraction": 1.0}
    if num_class:
        p["num_class"] = num_class
    return p


def fit_lgbm(target: str, X: np.ndarray, ts: dict, cc: dict, out: Path) -> dict:
    """T1: one multiclass booster (unit minute weights). T2: one regression booster per action on its legal rows,
    target A / s, weight 1 / (number of legal alternatives of the minute). Models saved as text."""
    import lightgbm as lgb
    out.mkdir(parents=True, exist_ok=True)
    x = np.column_stack([X[ts["grow"]], ts["ctx"]])
    t0 = time.perf_counter()
    info = {"target": target, "rows": int(len(x)), "columns": int(x.shape[1]), "params": None}
    if target == "T1_POSITION":
        prm = lgbm_params(cc, "multiclass", 3)
        bst = lgb.train(prm, lgb.Dataset(x, ts["y1"].astype(np.int64), free_raw_data=False),
                        num_boost_round=cc["num_iterations"])
        bst.save_model(str(out / "t1.txt"))
        info["files"] = ["t1.txt"]
    else:
        prm = lgbm_params(cc, "regression")
        k_alt = ts["legal"][:, 1:].sum(axis=1)
        files = []
        for h in range(3):
            r = ts["legal"][:, h + 1]
            y = ts["A"][r, h + 1] / ts["s"]
            bst = lgb.train(prm, lgb.Dataset(x[r], y, weight=1.0 / k_alt[r], free_raw_data=False),
                            num_boost_round=cc["num_iterations"])
            fn = f"t2_{('CLOSE', 'TO_LONG', 'TO_SHORT')[h]}.txt"
            bst.save_model(str(out / fn))
            files.append(fn)
            info[f"rows_head_{h}"] = int(r.sum())
        info["files"] = files
    info["params"] = prm
    info["seconds"] = time.perf_counter() - t0
    info["s"] = ts["s"]
    atomic_write_json(info, out / "fit.json")
    return info


def load_lgbm(target: str, out: Path):
    """(library model for the native check, compiled Flat for the replay)."""
    import lightgbm as lgb
    from ..models import compile_trees
    from ..soft import compile_multiclass
    info = json.loads((out / "fit.json").read_text())
    p = info["columns"]
    if target == "T1_POSITION":
        bst = lgb.Booster(model_file=str(out / info["files"][0]))
        return bst, compile_multiclass(bst, p, 3)
    bs = {h: lgb.Booster(model_file=str(out / f)) for h, f in enumerate(info["files"])}
    return bs, compile_trees(bs, p)


def constant_trades(inp, p: str, side: int, K: int, warm_keep: int):
    from .. import tp_exec as TE
    hz, g = inp.grids[p]
    req = np.full(g.n, side, np.int8)
    return TE.execute(g, req, K, inp.h_min, warm_keep=warm_keep)
