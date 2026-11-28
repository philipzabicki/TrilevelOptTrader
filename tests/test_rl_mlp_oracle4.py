"""rl_mlp_oracle_v4: per-layer search space, network construction, canonical form, v3 compatibility, budget."""
import json

import numpy as np
import optuna
import pytest

from trilevel_v1.rl import mlp_oracle4 as M


def test_budget_and_period():
    assert (M.N_RANDOM, M.N_TPE, M.SEEDS, M.SEED0, M.REF_TRIAL) == (25, 75, (37, 38, 39), 37, 82)
    assert M.HEAD == "t68"
    c = json.load(open(M.CFG, encoding="utf-8"))
    assert c["technical"]["replay_utc"] == ["2026-08-01T00:00:00Z", "2026-11-03T00:00:00Z"]


def test_search_space_per_layer():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    s = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    seen_n, mixed, widths_differ = set(), 0, 0
    for _ in range(600):
        t = s.ask()
        p = M.suggest(t)
        s.tell(t, 0.0)
        c = M.canon(p)
        n = c["n_layers"]
        assert 1 <= n <= 7 and len(c["layers"]) == n and 1 <= c["history"] <= 120
        assert 1e-4 <= c["lr"] <= 3e-3 and 1e-6 <= c["weight_decay"] <= 1e-2
        for i, x in enumerate(c["layers"]):
            assert 16 <= x["width"] <= 1024 and x["act"] in ("relu", "gelu", "silu")
            if x["dropout"]:
                assert 0.0 <= x["p"] <= 0.30 and p[f"dropout_p_{i}"] == x["p"]
            else:
                assert x["p"] == 0.0 and f"dropout_p_{i}" not in p
        assert not any(k.startswith(("width_", "act_", "dropout_")) and int(k.rsplit("_", 1)[1]) >= n for k in p)
        seen_n.add(n)
        on = {x["dropout"] for x in c["layers"]}
        mixed += on == {True, False}
        widths_differ += len({x["width"] for x in c["layers"]}) > 1
    assert seen_n == set(range(1, 8)) and mixed > 0 and widths_differ > 0
    d = s.trials[0].distributions
    assert d["lr"].log and d["weight_decay"].log
    assert d["width_0"].low == 16 and d["width_0"].high == 1024 and d["width_0"].step == 1


def test_build_mixed_widths_and_dropout():
    import torch
    p = {"n_layers": 3, "history": 2, "lr": 1e-3, "weight_decay": 1e-4,
         "width_0": 40, "act_0": "gelu", "dropout_0": "on", "dropout_p_0": 0.25,
         "width_1": 17, "act_1": "relu", "dropout_1": "off",
         "width_2": 1024, "act_2": "silu", "dropout_2": "on", "dropout_p_2": 0.05}
    m = M.build_model(5, p)
    kinds = [type(x).__name__ for x in m.body]
    assert kinds == ["Linear", "GELU", "Dropout", "Linear", "ReLU", "Linear", "SiLU", "Dropout"]
    lin = [x for x in m.body if type(x).__name__ == "Linear"]
    assert [(x.in_features, x.out_features) for x in lin] == [(10, 40), (40, 17), (17, 1024)]
    drops = [x.p for x in m.body if type(x).__name__ == "Dropout"]
    assert drops == [0.25, 0.05]
    assert (m.heads["t68"].in_features, m.heads["t68"].out_features) == (1024, 3)
    out = m(torch.zeros(4, 10))
    assert len(out) == 1 and tuple(out[0].shape) == (4, 3)
    c = M.canon(p)
    assert c["layers"][1] == {"width": 17, "act": "relu", "dropout": False, "p": 0.0}


def test_v3_form_matches_v3_model():
    """Trial 82 of v3 (shared width / p) builds the same module layout and initial weights as the v3 builder."""
    import torch
    from trilevel_v1.rl import mlp_oracle2 as V2
    p3 = {"n_layers": 6, "width": 33, "dropout": 0.2788468612703266, "history": 4, "lr": 0.0021610869788134274,
          "weight_decay": 0.0030181573452949216, "act_0": "relu", "act_1": "gelu", "act_2": "relu", "act_3": "gelu",
          "act_4": "silu", "act_5": "relu"}
    c = M.canon(p3)
    assert all(x == {"width": 33, "act": p3[f"act_{i}"], "dropout": True, "p": p3["dropout"]}
               for i, x in enumerate(c["layers"]))
    torch.manual_seed(37)
    a = M.build_model(354, p3).state_dict()
    torch.manual_seed(37)
    b = V2.build_model(354, p3, ("t68",)).state_dict()
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    assert M.canon(c) == c and M.cfg_id(c) == M.cfg_id(p3)


def test_canon_rejects_outside_space():
    base = {"n_layers": 1, "history": 1, "lr": 1e-3, "weight_decay": 1e-4, "act_0": "relu", "dropout_0": "off"}
    with pytest.raises(ValueError):
        M.canon(dict(base, width_0=15))
    with pytest.raises(ValueError):
        M.canon(dict(base, width_0=16, dropout_0="on", dropout_p_0=0.31))
    assert M.canon(dict(base, width_0=16))["layers"][0]["p"] == 0.0
