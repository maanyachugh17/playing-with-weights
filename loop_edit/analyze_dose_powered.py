#!/usr/bin/env python3
"""Pre-registered analysis for docs/dose-response-confirmatory-prereg.md (no model run).
Per prompt: mean over replicates of log1p(max 8-gram count); paired u-rand across 24 prompts;
bootstrap CI + sign-flip p; Holm over {C1: alpha 8, C2: alpha 4}."""
import json
from pathlib import Path
import numpy as np
from .analyze_dose_response import boot, sign_flip_p, holm

OUT = Path(__file__).resolve().parent / "results" / "dose_powered"
SEEDS = (100, 1100, 2100)
f = lambda m: np.log1p(m["max_8gram_count"])

def load(seed, tag):
    return {r["id"]: f(r["metrics"]) for r in map(json.loads, open(OUT / f"seed{seed}" / f"{tag}.jsonl"))}

def arm(tag):
    ds = [load(s, tag) for s in SEEDS]
    ids = sorted(ds[0])
    return ids, np.array([[d[i] for i in ids] for d in ds])  # (rep, prompt)

rep = {"n_replicates": len(SEEDS)}
res = {}
for t in ("base", "u_L23-22_a4", "u_L23-22_a8", "rand_L23-22_a4", "rand_L23-22_a8"):
    res[t] = arm(t)
rep["arm_means"] = {t: float(v[1].mean()) for t, v in res.items()}
rep["per_replicate_means"] = {t: v[1].mean(1).tolist() for t, v in res.items()}
def contrast(a, b):
    d = res[a][1].mean(0) - res[b][1].mean(0)
    m, lo, hi = boot(d)
    return {"a": a, "b": b, "delta": m, "ci": [lo, hi], "p": sign_flip_p(d),
            "per_replicate_delta": (res[a][1] - res[b][1]).mean(1).tolist()}
fam = [contrast("u_L23-22_a8", "rand_L23-22_a8"), contrast("u_L23-22_a4", "rand_L23-22_a4")]
ph = holm([c["p"] for c in fam])
for c, p in zip(fam, ph): c["p_holm"] = p
rep["primary_C1_alpha8"], rep["secondary_C2_alpha4"] = fam
rep["vs_base"] = [contrast(t, "base") for t in res if t != "base"]
json.dump(rep, open(OUT / "analysis.json", "w"), indent=2)
print(json.dumps(rep, indent=1))
