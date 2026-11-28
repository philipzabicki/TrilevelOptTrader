"""rl_mlp_oracle_v3: search space, warm-up schedule, eligibility without origin filter, budget constants."""
import json

import numpy as np
import optuna

from trilevel_v1.rl import mlp_oracle3 as M


def test_budget_and_months():
    assert (M.N_RANDOM, M.N_TPE, M.N_FINALISTS, M.EXTRA_SEEDS, M.SEED0) == (25, 75, 5, (38, 39), 37)
    assert M.MONTHS == ("2026-05", "2026-06", "2026-07")
    assert M.HEAD == "t68"
    c = json.load(open(M.CFG, encoding="utf-8"))
    assert list(c["technical"]["blocks"]) == list(M.MONTHS)
    assert c["technical"]["holdout_utc"] == ["2026-08-01T00:00:00Z", "2026-11-03T00:00:00Z"]


def test_search_space_bounds():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    s = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen = set()
    for _ in range(400):
        t = s.ask()
        p = M.suggest(t)
        s.tell(t, 0.0)
        assert 1 <= p["n_layers"] <= 7 and 16 <= p["width"] <= 1024 and 1 <= p["history"] <= 120
        assert 0.0 <= p["dropout"] <= 0.30 and 1e-4 <= p["lr"] <= 3e-3 and 1e-6 <= p["weight_decay"] <= 1e-2
        acts = [k for k in p if k.startswith("act_")]
        assert sorted(acts) == [f"act_{i}" for i in range(p["n_layers"])]
        assert all(p[a] in ("relu", "gelu", "silu") for a in acts)
        seen.add(p["n_layers"])
    assert seen == set(range(1, 8))
    d = s.trials[0].distributions
    assert d["lr"].log and d["weight_decay"].log and not d["dropout"].log


def test_warmup_schedule():
    class R(M.Run):
        def __init__(self, spe, lr):                       # schedule only, no model
            self.p, self.spe = {"lr": lr}, spe
            self.warm = int(np.ceil(0.05 * spe))
    r = R(2109, 3e-4)
    assert r.warm == 106
    assert np.isclose(r.lr(0), 3e-4 / 106) and np.isclose(r.lr(105), 3e-4) and r.lr(106) == 3e-4
    assert r.lr(2108) == 3e-4


def test_no_origin_filter_in_module():
    src = open(M.__file__, encoding="utf-8").read()
    elig = [ln for ln in src.splitlines() if "self.elig =" in ln]
    assert elig == ["        self.elig = (t >= WARM) & (t <= n - 2)"]
    assert "synthetic" not in src.split("self.elig =")[1].split("def weights")[0].replace(
        "diagnostics only", "")


def test_single_head_model_shape():
    import torch
    p = {"n_layers": 2, "width": 16, "dropout": 0.1, "history": 3, "lr": 1e-3, "weight_decay": 1e-4,
         "act_0": "gelu", "act_1": "silu"}
    m = M.V2.build_model(5, p, (M.HEAD,))
    out = m(torch.zeros(4, 15))
    assert len(out) == 1 and tuple(out[0].shape) == (4, 3)
    acts = [type(x).__name__ for x in m.body]
    assert acts == ["Linear", "GELU", "Dropout", "Linear", "SiLU", "Dropout"]
