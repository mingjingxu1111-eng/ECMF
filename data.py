"""Quarterly predictors are indexed by their target quarter."""

from pathlib import Path
import numpy as np
import pandas as pd

GROWTH = "realgdp realcons realinv realgovt realdpi cpi m1".split()
COLS = GROWTH + ["tbilrate", "unemp", "infl", "realint"]
TARGETS = ["gdp", "infl", "unemp"]
RULES = {"base": (0, 3, 0.15), "strict": (-0.5, 4, 0.25), "lenient": (0.5, 2.5, 0.10)}


def load(path=Path(__file__).with_name("macrodata.csv"), rule="base"):
    df = pd.read_csv(path)
    q = pd.PeriodIndex.from_fields(year=df.year, quarter=df.quarter, freq="Q")
    if not np.all(np.diff(q.asi8) == 1):
        raise ValueError("Expected consecutive quarters")
    df.index = q
    x = df[COLS].astype(float).copy()
    x[GROWTH] = 400 * np.log(x[GROWTH]).diff()
    y = x[["realgdp", "infl", "unemp"]].to_numpy()
    g, p, u = RULES[rule]
    stress = ((x.realgdp < g) | (x.infl >= p) | (x.unemp.diff().round(8) >= u)).to_numpy(int)
    inputs = np.stack([x.shift(i).values[6:] for i in range(1, 6)], axis=1)
    if not np.isfinite(inputs).all() or not np.isfinite(y[6:]).all():
        raise ValueError("Incomplete or invalid observations")
    hist = np.stack([stress[6 - i : len(q) - i] for i in range(1, 5)], axis=1)
    return q[6:], inputs, y[6:], stress[6:], hist


def splits(q, mode):
    if mode == "cv":
        for i in range(5):
            start = len(q) - 100 + 20 * i
            yield f"fold{i+1}", slice(0, start - 29), slice(start - 29, start), slice(
                start, start + 20
            )
    elif mode == "shift":
        end = q.searchsorted(pd.Period("2000Q1"))
        yield "shift", slice(0, end - 29), slice(end - 29, end), slice(
            q.searchsorted(pd.Period("2007Q4")), None
        )
    else:
        yield "holdout", slice(0, 137), slice(137, 166), slice(166, None)


def features(raw, train, test, variant, seed):
    ids = np.arange(11)
    if variant == "no_real":
        ids = ids[5:]
    if variant == "no_money":
        ids = np.delete(ids, [6, 7, 10])
    x = raw[:, : 1 if variant == "no_lag" else 5, ids]
    x = (x - x[train].mean(0)) / x[train].std(0).clip(1e-8)
    rng = np.random.default_rng(seed)
    z = x[test]
    if variant.startswith("noise"):
        z += rng.normal(size=z.shape) * float(variant[5:]) / 100
    if variant.startswith("mar"):
        # Keep current unemployment observed. Missing odds depend on it.
        rate = float(variant[3:]) / 100
        w = 1 + 0.5 * np.tanh(z[:, 0, 8])
        mask = rng.random(z.shape) < (rate * w / w.mean())[:, None, None]
        mask[:, 0, 8] = False
        z[mask] = 0
    return x, ids
