"""Prediction of the market-only Student (docs/student_market_only_contract.md §9).

    predict_scores(model, X, rows)   model + preprocessed market matrix (tensor on the model's device) + decision rows
                                     -> float32 scores [len(rows), 3] (FLAT, LONG, SHORT), eval mode, inference_mode,
                                     float32 with TF32 off, batches of explicit windows of exactly L rows
    target_sides(scores)             argmax, exact ties FLAT -> LONG -> SHORT (first maximum), side 0 / 1 / -1

The prediction does not depend on an account, an Oracle or any decision: it is computed for the whole series at once
and saved (with its sha256) before the executor runs."""
from __future__ import annotations

import hashlib

import numpy as np
import polars as pl
import torch

from .labels import CLASS_SIDE


@torch.inference_mode()
def predict_scores(model, X: torch.Tensor, rows: np.ndarray, *, batch: int = 4096) -> np.ndarray:
    model.eval()
    L = int(model.L)
    cuda = X.is_cuda
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        rows = np.asarray(rows, np.int64)
        if len(rows) and rows.min() < L - 1:
            raise ValueError("a window starts before the first row of the matrix")
        out = np.empty((len(rows), 3), np.float32)
        ar = torch.arange(-L + 1, 1, device=X.device)
        g_all = torch.as_tensor(rows, device=X.device)
        bs, k = int(batch), 0
        while k < len(rows):
            g = g_all[k:k + bs]
            try:
                xb = X[g][:, None, :] if L == 1 else X[g[:, None] + ar[None, :]]
                out[k:k + len(g)] = model(xb).float().cpu().numpy()
                k += len(g)
            except torch.OutOfMemoryError:
                if cuda:
                    torch.cuda.empty_cache()
                bs = max(1, bs // 2)
        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


def target_sides(scores: np.ndarray) -> np.ndarray:
    return CLASS_SIDE[np.argmax(np.asarray(scores), axis=1)]


def pred_sha(rows: np.ndarray, scores: np.ndarray, sides: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in (np.asarray(rows, np.int64), np.asarray(scores, np.float32), np.asarray(sides, np.int8)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def write(path, rows: np.ndarray, scores: np.ndarray, sides: np.ndarray, period: str) -> dict:
    """Atomic parquet of the prediction of decision rows `rows` of a period (+ its sha256)."""
    from hlhist.io import atomic_write_parquet
    df = pl.DataFrame({"decision_row": np.asarray(rows, np.int64), "score_flat": scores[:, 0],
                       "score_long": scores[:, 1], "score_short": scores[:, 2],
                       "target_side": np.asarray(sides, np.int8)})
    atomic_write_parquet(df, path)
    return {"file": str(path), "period": period, "rows": int(len(rows)), "sha256": pred_sha(rows, scores, sides),
            "first_row": int(rows[0]) if len(rows) else None, "last_row": int(rows[-1]) if len(rows) else None}


def read(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    df = pl.read_parquet(path)
    sc = np.column_stack([df[c].to_numpy() for c in ("score_flat", "score_long", "score_short")]).astype(np.float32)
    return df["decision_row"].to_numpy(), sc, df["target_side"].to_numpy().astype(np.int8)
