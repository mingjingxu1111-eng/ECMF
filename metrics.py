import numpy as np
from data import TARGETS


def evaluate(s, p, y, r, n, seed):
    """Vectorized circular bootstrap. AUROC counts tied pairs as one half."""
    rng = np.random.default_rng(seed)
    m = len(s)
    starts = rng.integers(m, size=(n, (m + 3) // 4, 1))
    ix = np.vstack([np.arange(m), ((starts + np.arange(4)) % m).reshape(n, -1)[:, :m]])
    a, b = s[ix], p[ix]
    positive = b >= 0.5
    tp = (positive * a).sum(1)

    def ratio(x, y):
        return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y > 0)

    pairs = (a[:, :, None] == 1) & (a[:, None, :] == 0)
    delta = b[:, :, None] - b[:, None, :]
    den = pairs.sum((1, 2))
    auc = ratio((pairs * ((delta > 0) + 0.5 * (delta == 0))).sum((1, 2)), den)
    auc[den == 0] = np.nan
    d = {
        "f1": ratio(2 * tp, positive.sum(1) + a.sum(1)),
        "auc": auc,
        "precision": ratio(tp, positive.sum(1)),
        "recall": ratio(tp, a.sum(1)),
        "accuracy": (positive == a).mean(1),
    }
    if r is not None:
        for j, key in enumerate(TARGETS):
            err = (r[:, j] - y[:, j])[ix]
            mse = (err**2).mean(1)
            var = y[:, j][ix].var(1)
            d[key + "_mae"] = abs(err).mean(1)
            d[key + "_rmse"] = np.sqrt(mse)
            d[key + "_r2"] = 1 - mse / np.where(var > 0, var, np.nan)
    for k, v in d.items():
        valid = v[1:][np.isfinite(v[1:])]
        lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
        yield dict(metric=k, value=v[0], low=lo, high=hi, valid=len(valid))
