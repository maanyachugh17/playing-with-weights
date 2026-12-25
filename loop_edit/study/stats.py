"""Small-sample statistics without scipy: ranks, Spearman, bootstrap, McNemar."""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def rankdata(x: Sequence[float]) -> np.ndarray:
    """Average ranks (1-based), ties share the mean rank."""
    a = np.asarray(x, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    return pearson(rankdata(x), rankdata(y))


def bootstrap_ci(
    stat: Callable[..., float],
    *arrays: Sequence,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired bootstrap over the shared first axis. Returns (point, lo, hi)."""
    arrs = [np.asarray(a) for a in arrays]
    n = len(arrs[0])
    point = float(stat(*arrs))
    if n < 2:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = stat(*[a[idx] for a in arrs])
        if not (isinstance(v, float) and math.isnan(v)):
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan")
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def mcnemar_exact(base: Sequence[bool], cond: Sequence[bool]) -> dict:
    """Paired binary outcomes on the same problems. Two-sided exact binomial test."""
    b = np.asarray(base, dtype=bool)
    c = np.asarray(cond, dtype=bool)
    n01 = int(np.sum(~b & c))  # became true under condition
    n10 = int(np.sum(b & ~c))  # became false
    m = n01 + n10
    if m == 0:
        p = 1.0
    else:
        k = min(n01, n10)
        p = min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / 2.0**m)
    return {"n01": n01, "n10": n10, "p": p}


def paired_rate_diff(base: Sequence[bool], cond: Sequence[bool], seed: int = 0) -> dict:
    """cond_rate - base_rate with bootstrap CI and McNemar p."""
    b = np.asarray(base, dtype=np.float64)
    c = np.asarray(cond, dtype=np.float64)
    d, lo, hi = bootstrap_ci(lambda x, y: float(y.mean() - x.mean()), b, c, seed=seed)
    return {"diff": d, "ci": [lo, hi], **mcnemar_exact(b.astype(bool), c.astype(bool))}


def null_position(value: float, null: Sequence[float]) -> dict:
    """Where an observed effect sits relative to a control distribution."""
    nv = np.asarray([v for v in null if v is not None and not math.isnan(v)], dtype=np.float64)
    if len(nv) == 0:
        return {"n_null": 0, "z": None, "frac_null_ge": None}
    sd = nv.std(ddof=1) if len(nv) > 1 else 0.0
    return {
        "n_null": int(len(nv)),
        "null_mean": float(nv.mean()),
        "z": float((value - nv.mean()) / sd) if sd > 0 else None,
        "frac_null_ge": float(np.mean(nv >= value)),
        "frac_null_le": float(np.mean(nv <= value)),
    }
