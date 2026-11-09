"""Three optimizers of one generator study on the SAME score_v4 (docs/feature_generators_contract.md §22):

  random_refine  the v2/v3 random search with local perturbations (featgen/tpe3.py _rand_raw / _mutate_raw,
                 settings of the v3 comparison): phase 0 = `n_random` random configurations (the first 32 = the shared
                 start population), then repeated rounds: the `top` best (score desc, key) perturbed `per_top` times
                 each (log-normal sigma for log parameters, Gaussian for linear, categorical resampling with p_cat);
                 a round that produces nothing new is filled with random configurations. One phase = one batch.
  tpe            Optuna 5.0.0 TPESampler(multivariate, group, constant_liar, n_ei_candidates 24, n_startup 32) as in
                 v3 (featgen/tpe3.py: fresh sampler per batch with seed SeedSequence([seed, family id, batch]), the
                 told trials re-added in order, `batch` asks with constant liar); the 32 startup trials are the shared
                 start population (enqueued, the same distribution as the sampler's own random start).
  ga             pymoo MixedVariableGA as in 5min_up_down_pred/fit_indicators.py (commit 949acb1): MixedVariableSampling,
                 MixedVariableMating(crossover Real SBX(eta 3), Integer SBX(eta 3, vtype float, RoundingRepair),
                 Choice / Binary UX; mutation Real PM(eta 7), Integer PM(eta 7, vtype float, RoundingRepair), Choice
                 ChoiceRandomMutation, Binary BFM), MixedVariableDuplicateElimination, RandomSelection, FitnessSurvival,
                 n_offsprings = pop_size; linear Integer bounds as the source problems (no log encoding); pop_size of
                 the source rule compute_indicator_pop_sizes (base_pop_size x space score / mean space score of the nine
                 generators; Integer log2(count), Choice log2(options), Real 8) with base_pop_size from the config;
                 its own natural random initial population (pymoo seed). pymoo minimises: F = -score_v4 (sign tested);
                 rejected / failed configurations F = FAIL_F.
All methods see the same legal space (configs/feature_generators.json domains), the same canonical form
(gen3.canonicalize: kernel minimum periods, MACD branches, ordered VP / RP half-lives) and the same duplicate rule
(equal canonical key -> stored value, counted apart, never re-scored). Seeds change proposals only, never data, metric
or shifts. Every method is a deterministic function of (seed, family, told history): a checkpointed run is restored
by replaying its stored batches (proposals are compared with the stored ones) - no pickled sampler / population.
"""
from __future__ import annotations

import math
import warnings

import numpy as np

from . import gen3, tpe3

METHODS = ("random_refine", "tpe", "ga")
FAIL_F = 1.0e6
FAMILY_ID = {f: i for i, f in enumerate(("MA", "MACD", "BB", "KC", "ADX", "STOCH", "CHAIKIN", "VP", "RP"))}


def _py(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.str_,)):
        return str(v)
    return v


def proposal(family, cfg, raw, mode, **extra) -> dict:
    raw = {k: _py(v) for k, v in raw.items()}
    can, why = gen3.canonicalize(family, raw, cfg)
    return dict({"raw": raw, "params": can, "key": gen3.key(family, can) if can else None, "reject": why,
                 "mode": mode}, **extra)


def shared_start(family: str, cfg: dict, seed: int, n: int) -> list[dict]:
    """n valid configurations with distinct canonical keys, independent uniform / log-uniform draws of the TPE space
    (tpe3._rand_raw), rng SeedSequence([seed, family id, 5151]): the common start of random_refine and tpe."""
    rng = np.random.default_rng([int(seed), FAMILY_ID[family], 5151])
    out, seen = [], set()
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 200 * n:
            raise RuntimeError(f"{family}: cannot draw {n} distinct valid start configurations")
        p = proposal(family, cfg, tpe3._rand_raw(family, cfg, rng), "shared_start")
        if p["params"] is None or p["key"] in seen:
            continue
        seen.add(p["key"])
        out.append(p)
    return out


def ga_pop_size(family: str, cfg: dict) -> int:
    """Source rule features/common_utils.compute_indicator_pop_sizes on the nine v4 spaces."""
    g = cfg["optimizers"]["ga"]
    dom = cfg["domains"]

    def score(f):
        s = 0.0
        for k, v in dom["families"][f].items():
            if isinstance(v, str):
                n = len(dom[v])
                s += math.log2(n) if n > 1 else 0.0
            elif v["type"] == "int":
                c = int(v["hi"]) - int(v["lo"]) + 1
                s += math.log2(c) if c > 1 else 0.0
            else:
                s += float(g["real_var_weight"])
        return s
    names = sorted(dom["families"])
    sc = {f: score(f) for f in names}
    mean = sum(sc.values()) / len(sc)
    return max(1, int(round(float(g["base_pop_size"]) * sc[family] / mean)))


# ------------------------------------------------------------------------------------------------ methods
class RandomRefine:
    name = "random_refine"

    def __init__(self, family, cfg, seed):
        self.family, self.cfg, self.seed = family, cfg, int(seed)
        self.o = cfg["optimizers"]["random_refine"]
        self.phase = 0
        self.told: list[dict] = []
        self.seen: set = set()

    def propose(self) -> list[dict]:
        f, cfg, o = self.family, self.cfg, self.o
        fid = FAMILY_ID[f]
        out = []
        if self.phase == 0:
            start = shared_start(f, cfg, self.seed, int(cfg["optimizers"]["shared_start"]))
            for p in start:
                self.seen.add(p["key"])
                out.append(p)
            rng = np.random.default_rng([self.seed, fid, 4242, 0])
            tries = 0
            while len(out) < int(o["n_random"]) and tries < 200 * int(o["n_random"]):
                tries += 1
                p = proposal(f, cfg, tpe3._rand_raw(f, cfg, rng), "random")
                if p["params"] is None or p["key"] in self.seen:
                    continue
                self.seen.add(p["key"])
                out.append(p)
        else:
            ok = sorted([t for t in self.told if t.get("value") is not None],
                        key=lambda t: (-t["value"], t["key"]))[:int(o["top"])]
            for rank, c in enumerate(ok):
                rng = np.random.default_rng([self.seed, fid, 4242, self.phase, rank])
                made = 0
                for _ in range(20 * int(o["per_top"])):
                    if made >= int(o["per_top"]):
                        break
                    raw = tpe3._mutate_raw(f, cfg, c["raw"], rng, float(o["sigma"]), float(o["p_cat"]))
                    p = proposal(f, cfg, raw, f"refine{self.phase}", parent=c["key"])
                    if p["params"] is None or p["key"] in self.seen:
                        continue
                    self.seen.add(p["key"])
                    out.append(p)
                    made += 1
            if not out:                                       # nothing new around the leaders: random fill
                rng = np.random.default_rng([self.seed, fid, 4242, self.phase, 999])
                n_fill = int(o["top"]) * int(o["per_top"])
                tries = 0
                while len(out) < n_fill and tries < 200 * n_fill:
                    tries += 1
                    p = proposal(f, cfg, tpe3._rand_raw(f, cfg, rng), f"fill{self.phase}")
                    if p["params"] is None or p["key"] in self.seen:
                        continue
                    self.seen.add(p["key"])
                    out.append(p)
        self.phase += 1
        return out

    def tell(self, props, values):
        for p, v in zip(props, values):
            self.told.append({"key": p["key"], "raw": p["raw"], "value": v})


class TPE:
    name = "tpe"

    def __init__(self, family, cfg, seed):
        self.family, self.cfg, self.seed = family, cfg, int(seed)
        self.o = cfg["optimizers"]["tpe"]
        self.trials: list[dict] = []
        self.batch = 0
        self.start = None

    def _sampler(self, seed):
        import optuna
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return optuna.samplers.TPESampler(seed=seed, n_startup_trials=int(self.o["n_startup"]),
                                              multivariate=bool(self.o["multivariate"]), group=bool(self.o["group"]),
                                              constant_liar=bool(self.o["constant_liar"]),
                                              n_ei_candidates=int(self.o["n_ei_candidates"]))

    def propose(self) -> list[dict]:
        from optuna.distributions import distribution_to_json
        from optuna.trial import TrialState
        if self.start is None:
            self.start = shared_start(self.family, self.cfg, self.seed, int(self.cfg["optimizers"]["shared_start"]))
        seed = tpe3._seed(self.seed, FAMILY_ID[self.family], self.batch)
        study = tpe3.rebuild(self.trials, self._sampler(seed))
        n_start = int(self.o["n_startup"])
        used = sum(1 for t in self.trials if t["mode"] == "shared_start")
        nb = int(self.o["batch"])
        enq = self.start[used:used + nb]
        for p in enq:
            study.enqueue_trial(p["raw"], skip_if_exists=False)
        out = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i in range(nb):
                before = sum(1 for t in study.get_trials(deepcopy=False)
                             if t.state in (TrialState.COMPLETE, TrialState.PRUNED))
                tr = study.ask()
                raw = gen3.suggest(tr, self.family, self.cfg)
                mode = "shared_start" if i < len(enq) else ("startup_random" if before < n_start else "tpe")
                out.append(proposal(self.family, self.cfg, raw, mode, number=tr.number, batch=self.batch, seed=seed,
                                    dists={k: distribution_to_json(d) for k, d in tr.distributions.items()}))
        self.batch += 1
        return out

    def tell(self, props, values):
        for p, v in zip(props, values):
            self.trials.append({"number": p["number"], "raw": p["raw"], "dists": p["dists"], "mode": p["mode"],
                                "state": "COMPLETE" if v is not None else "FAIL", "value": v})


class GA:
    name = "ga"

    def __init__(self, family, cfg, seed):
        from pymoo.core.mixed import (MixedVariableDuplicateElimination, MixedVariableGA, MixedVariableMating,
                                      MixedVariableSampling)
        from pymoo.core.problem import Problem
        from pymoo.core.variable import Binary, Choice, Integer, Real
        from pymoo.operators.crossover.sbx import SBX
        from pymoo.operators.crossover.ux import UX
        from pymoo.operators.mutation.bitflip import BFM
        from pymoo.operators.mutation.pm import PolynomialMutation as PM
        from pymoo.operators.mutation.rm import ChoiceRandomMutation
        from pymoo.operators.repair.rounding import RoundingRepair
        from pymoo.termination.max_gen import MaximumGenerationTermination
        self.family, self.cfg, self.seed = family, cfg, int(seed)
        o = cfg["optimizers"]["ga"]
        dom = cfg["domains"]
        vars_ = {}
        for k, v in dom["families"][family].items():
            if isinstance(v, str):
                vars_[k] = Choice(options=list(dom[v]))
            elif v["type"] == "int":
                vars_[k] = Integer(bounds=(int(v["lo"]), int(v["hi"])))
            else:
                vars_[k] = Real(bounds=(float(v["lo"]), float(v["hi"])))
        self.vars = vars_

        class _P(Problem):
            def __init__(s):
                super().__init__(vars=vars_, n_obj=1)
        eta_x, eta_m = float(o["sbx_eta"]), float(o["pm_eta"])
        mating = MixedVariableMating(
            crossover={Binary: UX(), Real: SBX(eta=eta_x), Integer: SBX(eta=eta_x, vtype=float, repair=RoundingRepair()),
                       Choice: UX()},
            mutation={Binary: BFM(), Real: PM(eta=eta_m), Integer: PM(eta=eta_m, vtype=float, repair=RoundingRepair()),
                      Choice: ChoiceRandomMutation()},
            eliminate_duplicates=MixedVariableDuplicateElimination())
        self.pop_size = ga_pop_size(family, cfg)
        self.alg = MixedVariableGA(pop_size=self.pop_size, sampling=MixedVariableSampling(), mating=mating,
                                   eliminate_duplicates=MixedVariableDuplicateElimination())
        self.pymoo_seed = int(np.random.SeedSequence([self.seed, FAMILY_ID[family], 777]).generate_state(1)[0]
                              % (2 ** 31 - 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.alg.setup(_P(), seed=self.pymoo_seed, termination=MaximumGenerationTermination(10 ** 9))
        self._pop = None
        self.gen = 0

    def propose(self) -> list[dict]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._pop = self.alg.ask()
        out = []
        for ind in self._pop:
            raw = {k: _py(v) for k, v in dict(ind.X).items()}
            if self.family == "STOCH" and raw["slowK_period"] <= 1:
                raw.pop("slowK_ma_type", None)                # conditional parameter (unused when slowK_period 1)
            out.append(proposal(self.family, self.cfg, raw, "init" if self.gen == 0 else f"gen{self.gen}",
                                generation=self.gen))
        self.gen += 1
        return out

    def tell(self, props, values):
        F = np.array([[-float(v) if v is not None else FAIL_F] for v in values])
        self._pop.set("F", F)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.alg.tell(infills=self._pop)


def make(method: str, family: str, cfg: dict, seed: int):
    return {"random_refine": RandomRefine, "tpe": TPE, "ga": GA}[method](family, cfg, seed)


def settings(method: str, family: str, cfg: dict) -> dict:
    o = dict(cfg["optimizers"][method])
    if method == "ga":
        o["pop_size"] = ga_pop_size(family, cfg)
        o["n_offsprings"] = o["pop_size"]
    o["shared_start"] = int(cfg["optimizers"]["shared_start"]) if method != "ga" else 0
    return o
