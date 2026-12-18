"""Market-only benchmark features. No labels, sampling or calibration on validation data."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def blocks(periods, *, profiles):
    from ..featgen import gen3
    if not periods or list(periods) != sorted(set(periods)) or any(not 2 <= p <= 2000 for p in periods):
        raise ValueError("invalid or duplicate market horizons")
    items = []

    def add(family, **params):
        items.append(dict(family=family, params=params, key=gen3.key(family, params),
                          columns=gen3.column_names(family, params)))

    if profiles:
        for family in ("RP", "VP"):
            add(family, **gen3.source_default(family))
    for p in periods:
        add("MA", ma_type="VWMA", ma_period=p, source="close")
        add("BB", ma_type="SMA", ma_period=p, ma_source="close", std_ma_type="SMA",
            std_ma_period=p, std_source="close")
        add("ADX", atr_period=p, posDM_period=p, negDM_period=p, adx_period=p,
            ma_type_atr="RMA", ma_type_posDM="RMA", ma_type_negDM="RMA", ma_type_adx="RMA")
    for fast, slow in zip(periods, periods[1:]):
        if fast > 1000:
            raise ValueError("fast horizon exceeds generator domain")
        add("MACD", fast_period=fast, slow_period=slow, signal_period=fast, fast_source="close",
            slow_source="close", fast_ma_type="EMA", slow_ma_type="EMA", signal_ma_type="EMA")
        add("CHAIKIN", fast_period=fast, slow_period=slow, fast_ma_type="EMA", slow_ma_type="EMA")
    return items


def recipe(fc):
    with_profiles = {"market_scales_v1": True, "market_scales_compact_v1": False}
    return blocks(fc["periods_minutes"], profiles=with_profiles[fc["feature_recipe"]])


class FoldCache:
    """Worker-local reuse for one immutable market matrix and fixed training cuts."""
    def __init__(self, x, fit, apply):
        if x.flags.writeable or not x.flags.c_contiguous:
            raise ValueError("expected an immutable contiguous matrix")
        self.x, self._fit, self._apply = x, fit, apply
        self._cuts = {}
        self._scaled = {}

    def _check(self, view):
        if (not np.shares_memory(view, self.x) or view.ctypes.data != self.x.ctypes.data
                or view.strides != self.x.strides or view.shape[1:] != self.x.shape[1:]
                or view.dtype != self.x.dtype or len(view) > len(self.x)):
            raise ValueError("unexpected market prefix")

    def fit(self, view, rows):
        self._check(view)
        if len(view) not in self._cuts:
            self._cuts[len(view)] = rows.copy(), self._fit(view, rows)
        old, pp = self._cuts[len(view)]
        if not np.array_equal(old, rows):
            raise ValueError("training support changed")
        return pp

    def apply(self, view, pp):
        self._check(view)
        if not any(pp is saved for _, saved in self._cuts.values()):
            raise ValueError("unknown scaler")
        key = (id(pp), len(view))
        if key not in self._scaled:
            self._scaled[key] = self._apply(view, pp)
        return self._scaled[key]


def materialize(dev, items, workers):
    """Write independent blocks straight into their final locations, in declared order."""
    from ..featgen import gen3
    names = list(dev.base_names)
    jobs = []
    for item in items:
        cols = gen3.column_names(item["family"], item["params"])
        if cols != item["columns"]:
            raise ValueError("feature names changed")
        jobs.append((item, len(names), len(cols)))
        names.extend(cols)
    if len(set(names)) != len(names):
        raise ValueError("duplicate feature")
    x = np.empty((dev.n, len(names)), dtype=np.float64)
    x[:, :len(dev.base_names)] = dev.base_x

    def fill(job):
        item, start, size = job
        z = gen3.make(item["family"], item["params"]).run(dev.cols)
        if z.shape != (dev.n, size):
            raise ValueError("invalid block shape")
        x[:, start:start+size] = z

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fill, jobs))
    x.flags.writeable = False
    return x, names
