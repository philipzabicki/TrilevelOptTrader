"""LightGBM-15 position control (docs/student_market_only_contract.md §9): the same raw market BASE+ (NaN native),
the same support and labels, unit weights, multiclass FLAT / LONG / SHORT, no account column and no mask. One fit."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from hlhist.io import atomic_write_json


def params(cc: dict) -> dict:
    return {"objective": "multiclass", "num_class": 3, "num_leaves": cc["num_leaves"], "max_depth": cc["max_depth"],
            "learning_rate": cc["learning_rate"], "min_data_in_leaf": cc["min_data_in_leaf"],
            "lambda_l2": cc["lambda_l2"], "lambda_l1": cc["lambda_l1"], "max_bin": cc["max_bin"], "seed": cc["seed"],
            "deterministic": True, "force_row_wise": True, "num_threads": cc["num_threads"], "verbosity": -1,
            "bagging_fraction": 1.0, "feature_fraction": 1.0}


def fit(X: np.ndarray, rows: np.ndarray, y: np.ndarray, cc: dict, out: Path) -> dict:
    import lightgbm as lgb
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    prm = params(cc)
    bst = lgb.train(prm, lgb.Dataset(X[rows], np.asarray(y, np.int64), free_raw_data=False),
                    num_boost_round=cc["num_iterations"])
    bst.save_model(str(out / "model.txt"))
    info = {"rows": int(len(rows)), "columns": int(X.shape[1]), "params": prm, "num_iterations": cc["num_iterations"],
            "seconds": time.perf_counter() - t0, "lightgbm": lgb.__version__}
    atomic_write_json(info, out / "fit.json")
    return info


def predict(out: Path, X: np.ndarray, rows: np.ndarray, threads: int = 16) -> np.ndarray:
    import lightgbm as lgb
    bst = lgb.Booster(model_file=str(out / "model.txt"))
    info = json.loads((out / "fit.json").read_text())
    if bst.num_feature() != X.shape[1] or info["columns"] != X.shape[1]:
        raise RuntimeError("LightGBM columns")
    return np.asarray(bst.predict(X[rows], raw_score=True, num_threads=threads), np.float64).astype(np.float32)
