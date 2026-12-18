"""Experimental round update: add the winning correction to the previous logits.

No refit of the reference ensemble, no validation labels used in the tree fits.
The correction and its control share the existing hyperparameters. Recompute just
the winning trees, so we never retain candidate models for the whole pool.
"""
import copy
import time

import numpy as np

from . import gbdt5 as g, metric5


def _extend(f, codes, settings):
    train, block = codes
    if len(train) != len(f["train"]) or len(block) != f["n_val"]:
        raise ValueError("code rows do not match fold")
    x = f["Kx_tr"]
    trees, depth, nb = settings[:3]
    col, thr, ml, leaf, delta = g.full_fit(x, train, f["F0_tr"], f["qtr"], *settings)
    dv = np.empty_like(f["F0_v"])
    g.predict_from(f["Kx_v"], block, f["val_local"], 0, trees, depth, nb, col, thr, ml, leaf,
                   np.zeros_like(dv), dv)
    return dict(f, ctrl=None, F0_tr=f["F0_tr"] + delta, F0_v=f["F0_v"] + dv,
                Kx_tr=np.concatenate((x, train), axis=1),
                Kx_v=np.concatenate((f["Kx_v"], block[f["val_local"]]), axis=1))


def advance(previous, codes, columns, executor):
    """Advance exactly one accepted block. The caller sets fresh shifts before scoring."""
    start = time.perf_counter()
    if not codes or len(codes) != len(previous.folds):
        raise ValueError("expected one pair of code matrices per fold")
    if (columns.hashes[:previous.kx] != previous.x_hashes or
            columns.names[:previous.kx] != previous.names or
            any(previous.kx + a.shape[1] != len(columns.names) or a.shape[1] != b.shape[1] for a, b in codes)):
        raise ValueError("expected appended candidate columns")
    c = previous.cc
    settings = (int(c["trees"]), int(c["depth"]), int(c["bins"]) + 1, float(c["lambda"]),
                float(c["learning_rate"]), float(c["max_step"]), float(c["min_rows_leaf"]))
    st = copy.copy(previous)
    st.kx = len(columns.names)
    st.names, st.x_hashes = list(columns.names), list(columns.hashes)
    st.bp_hash = metric5.sha([st.names, st.x_hashes])
    st.f0_key = metric5.sha({"update": "add-winner-v1", "previous": previous.key, "bp": st.bp_hash})
    st.key = metric5.sha({"f0": st.f0_key, "correction": c})
    st.shifts = st.scope = st.shift_material = None
    st.folds = list(executor.map(lambda f, z: _extend(f, z, settings), previous.folds, codes))
    control_start = time.perf_counter()

    def control(f):
        ct = g.control_fit(f["Kx_tr"], f["F0_tr"], f["qtr"], f["Kx_v"], *settings)
        f["ctrl"] = ct
        f["L_control"] = float(g.ce_sum_off(f["F0_v"], ct[10][-1], f["qv"]))
        f["L_f0"] = float(g.ce_sum(f["F0_v"], f["qv"]))
        f["L_train_f0"] = float(g.ce_sum(f["F0_tr"], f["qtr"]))
        f["L_train_control"] = float(g.ce_sum_off(f["F0_tr"], ct[9][-1], f["qtr"]))
        f["control_splits"] = int((ct[0] >= 0).sum())

    list(executor.map(control, st.folds))
    st.L_control = float(sum(f["L_control"] for f in st.folds))
    end = time.perf_counter()
    st.timing = dict(f0_s=control_start-start, control_s=end-control_start, prepare_s=end-start,
                     binning_s=0.0, f0_cached=[])
    return st
