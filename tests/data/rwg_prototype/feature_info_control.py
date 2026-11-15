import numpy as np, hashlib, json, types
def sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def rng_from(material: dict) -> np.random.Generator:
    h = hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([int.from_bytes(h[i:i + 4], "little") for i in range(0, 16, 4)]))



mcmp=types.SimpleNamespace(rng_from=rng_from)
def _proc(rng, n, k, regime):
    e = rng.standard_normal((n, k))
    if regime == "iid":
        return e
    phi = 0.98
    out = np.empty_like(e)
    out[0] = e[0]
    c = np.sqrt(1 - phi * phi)
    for t in range(1, n):
        out[t] = phi * out[t - 1] + c * e[t]
    return out


def softmax3(u):
    z = np.stack([np.zeros_like(u), u, -u], 1)
    z -= z.max(axis=1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(axis=1, keepdims=True)


def latent(seed: int, regime: str, n: int, wmax: int) -> dict:
    rng = mcmp.rng_from({"rule": "mcmp-synth-1.0", "seed": seed, "regime": regime})
    L = _proc(rng, n, 5 + 6 + 8 + wmax, regime)
    lat = {f"x{i + 1}": L[:, i] for i in range(5)}
    lat.update(S=L[:, 5], S2=L[:, 6], s1=L[:, 7], s2=L[:, 8], enan=L[:, 9], ew=L[:, 10])
    lat["e"] = L[:, 11:19]
    lat["extra"] = L[:, 19:]
    return lat


def x_matrix(lat, width, target):
    n = lat["x1"].size
    if target == "constx":
        return np.ones((n, width)), [f"c{i}" for i in range(width)]
    base = [lat[f"x{i + 1}"] for i in range(5)]
    if target == "xor":
        base[0] = np.sign(lat["x1"])
    cols, names = list(base), [f"x{i + 1}" for i in range(5)]
    extra = width - 5
    nc = extra // 2
    for j in range(extra):
        if j < nc:
            cols.append(lat[f"x{(j % 5) + 1}"] + 0.5 * lat["extra"][:, j])
            names.append(f"corr{j}")
        else:
            cols.append(lat["extra"][:, j])
            names.append(f"irr{j}")
    return np.column_stack(cols), names


def target_q(lat, target, edges):
    n = lat["x1"].size
    blk = np.searchsorted(edges, np.arange(n), side="right") - 1
    if target in ("base", "constx"):
        return softmax3(lat["x1"] + 0.8 * (lat["x2"] ** 2 - 1) + 0.7 * lat["S"])
    if target in ("xor", "pair"):
        a = np.sign(lat["x1"]) if target == "xor" else np.sign(lat["s2"])
        agree = a * np.sign(lat["s1"]) > 0
        return np.where(agree[:, None], np.array([0.1, 0.8, 0.1]), np.array([0.1, 0.1, 0.8]))
    if target == "tconst":
        return softmax3(lat["x1"] + 1.2 * lat["S2"])
    if target == "toff":
        return softmax3(lat["x1"] + np.where(blk <= 2, 1.2, 0.0) * lat["S2"])
    if target == "tflip":
        return softmax3(lat["x1"] + np.where(blk <= 2, 1.2, -1.2) * lat["S2"])
    if target == "constq":
        return np.tile(np.array([0.2, 0.5, 0.3]), (n, 1))
    raise KeyError(target)


def z_matrix(case, lat):
    n = lat["x1"].size
    S, e = lat["S"], lat["e"]
    if case == "noise":
        return e[:, :2]
    if case == "copy":
        return np.column_stack([lat["x1"], lat["x2"]])
    if case == "rescale":
        return (3 * lat["x1"] + 1)[:, None]
    if case == "func_x":
        return (lat["x2"] ** 2)[:, None]
    if case == "redundant_joint":
        return (lat["x1"] + 0.8 * (lat["x2"] ** 2 - 1))[:, None]
    if case in ("signal", "const_q", "const_x"):
        return S[:, None]
    if case.startswith("weak_"):
        return (S + float(case.split("_")[1]) * lat["ew"])[:, None]
    if case == "width_copies":
        return np.tile(S[:, None], (1, 8))
    if case == "width_noise":
        return np.column_stack([S, e[:, :7]])
    if case == "nan_random":
        z = S.copy()
        z[np.abs(lat["enan"]) < 0.2533] = np.nan          # P(|N(0,1)| < 0.2533) = 0.2
        return z[:, None]
    if case == "nan_pattern":
        return np.where(S < 0.5, S, np.nan)[:, None]
    if case in ("xor", "pair_single"):
        return np.sign(lat["s1"])[:, None]
    if case == "pair":
        return np.column_stack([np.sign(lat["s1"]), np.sign(lat["s2"])])
    if case in ("t_const", "t_off", "t_flip"):
        return lat["S2"][:, None]
    if case == "empty":
        return np.empty((n, 0))
    if case == "const_z":
        return np.full((n, 1), 3.0)
    raise KeyError(case)



