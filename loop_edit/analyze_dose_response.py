#!/usr/bin/env python3
"""Analysis for loop_edit/dose_response.py (paired by prompt; no model run).

Pre-specified BEFORE results were seen:
  metric:   loop severity = max 8-gram count per generation, analysed as log1p (heavy-tailed).
            Secondary: early_repeat rate, mean first-repeat index. Boxed rate / correctness are
            NOT used (not observable under the 512-token cap; see paper 4.4).
  primary:  u_L23-22 vs rand_L23-22 at alpha=12 (is the harm specific to u, not generic damage?)
  family (Holm-corrected, two-sided sign-flip permutation p on per-prompt differences):
    C1  u_L23-22  a12 - rand_L23-22 a12      (specificity of direction, high dose)
    C2  u_L23-22  a4  - rand_L23-22 a4       (specificity of direction, mid dose)
    C3  u_L23-22  a12 - u_L21-20  a12        (specificity of layers)
    C4  u_L23-22  a12 - base                  (does the edit harm at all, this run)
  descriptive: per-alpha means with paired-bootstrap CIs vs base; monotone fraction of prompts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "dose_response"


def load(tag):
    rows = [json.loads(l) for l in open(OUT / f"{tag}.jsonl")]
    return {r["id"]: r["metrics"] for r in rows}


def col(d, ids, f):
    return np.array([f(d[i]) for i in ids], float)


LOG8 = lambda m: np.log1p(m["max_8gram_count"])
RAW8 = lambda m: float(m["max_8gram_count"])
EARLY = lambda m: float(m["early_repeat"])
FIRST = lambda m: float(m["first_repeat_at"]) if m["first_repeat_at"] is not None else np.nan


def boot(d, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def sign_flip_p(d, n=50000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    obs = abs(d.mean())
    perm = np.abs((rng.choice([-1.0, 1.0], size=(n, len(d))) * d).mean(1))
    return float((np.sum(perm >= obs - 1e-12) + 1) / (n + 1))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def main():
    cfgs = {p.stem: load(p.stem) for p in sorted(OUT.glob("*.jsonl"))}
    ids = sorted(set.intersection(*[set(v) for v in cfgs.values()]))
    rep = {"n_prompts": len(ids), "configs": sorted(cfgs)}

    def pair(a, b, f):
        return col(cfgs[a], ids, f) - col(cfgs[b], ids, f)

    # descriptive: each config vs base
    desc = {}
    for t in cfgs:
        if t == "base":
            continue
        row = {}
        for name, f in (("log1p_max8", LOG8), ("raw_max8", RAW8), ("early_repeat", EARLY)):
            m, lo, hi = boot(pair(t, "base", f))
            row[name] = {"edit_mean": float(col(cfgs[t], ids, f).mean()),
                         "base_mean": float(col(cfgs["base"], ids, f).mean()),
                         "delta": m, "ci": [lo, hi]}
        desc[t] = row
    rep["vs_base"] = desc

    # dose-response on u @ 23-22
    ua = sorted([t for t in cfgs if t.startswith("u_L23-22_a")], key=lambda t: float(t.split("_a")[-1]))
    alphas = [float(t.split("_a")[-1]) for t in ua]
    means = [float(col(cfgs[t], ids, LOG8).mean()) for t in ua]
    mono = None
    if len(ua) >= 3:
        mat = np.stack([col(cfgs[t], ids, LOG8) for t in ua], 1)
        mono = float(np.mean([np.all(np.diff(r) >= -1e-9) for r in mat]))
    rep["dose_response_u_L23-22"] = {"alphas": alphas, "mean_log1p_max8": means,
                                      "frac_prompts_monotone_nondecreasing": mono,
                                      "note": "few alphas and prompts: descriptive, not a trend test"}

    # pre-specified family
    fam = [("C1_u_vs_rand_a12", "u_L23-22_a12", "rand_L23-22_a12"),
           ("C2_u_vs_rand_a4", "u_L23-22_a4", "rand_L23-22_a4"),
           ("C3_L23-22_vs_L21-20_a12", "u_L23-22_a12", "u_L21-20_a12"),
           ("C4_u_a12_vs_base", "u_L23-22_a12", "base")]
    rows = []
    for name, a, b in fam:
        if a not in cfgs or b not in cfgs:
            rows.append({"contrast": name, "status": "missing config"})
            continue
        d = pair(a, b, LOG8)
        m, lo, hi = boot(d)
        rows.append({"contrast": name, "a": a, "b": b, "delta_log1p_max8": m, "ci": [lo, hi],
                     "p_signflip": sign_flip_p(d)})
    done = [r for r in rows if "p_signflip" in r]
    adj = holm([r["p_signflip"] for r in done]) if done else []
    for r, p in zip(done, adj):
        r["p_holm"] = p
    rep["prespecified_family"] = rows
    json.dump(rep, open(OUT / "analysis.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
