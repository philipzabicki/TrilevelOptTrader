"""Focused PyTorch/CUDA checks of execution changes, not additional market fits."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from trilevel_v1.extopt import common as C
from trilevel_v1.students.market_only.train import build


@pytest.mark.parametrize("n_features", [25, 155, 643])
def test_fixed_gru_initialisation_is_independent_of_cpu_thread_count(n_features):
    previous = torch.get_num_threads()
    recipe = {"family": "GRU", "L": 16, "width": 456}
    try:
        torch.set_num_threads(1)
        a = build(recipe, n_features, 37, "cpu")
        torch.set_num_threads(4)
        b = build(recipe, n_features, 37, "cpu")
        assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    finally:
        torch.set_num_threads(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="actual CUDA device required")
def test_durable_cuda_worker_exit_releases_its_os_lock(tmp_path):
    lock = tmp_path / "worker.lock"
    result = tmp_path / "complete.json"
    gpu_lock = C.run_dir(C.load_config()) / "gpu.lock"
    code = """
import sys
from pathlib import Path
import torch
from trilevel_v1.extopt import common as C
with C.file_lock(Path(sys.argv[3]), wait=True):
    with C.file_lock(Path(sys.argv[1])):
        x = torch.ones(128, device='cuda')
        value = float(x.sum().item())
        C.jwrite({'complete': True, 'value': value}, Path(sys.argv[2]))
        C.exit_worker(0)
"""
    env = dict(os.environ, PYTHONPATH=str(C.ROOT / "src"), OMP_NUM_THREADS="1", POLARS_MAX_THREADS="1")
    p = subprocess.run([sys.executable, "-c", code, str(lock), str(result), str(gpu_lock)], env=env,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, (p.stdout, p.stderr, p.returncode)
    assert json.loads(result.read_text()) == {"complete": True, "value": 128.0}
    with C.file_lock(lock):
        pass
