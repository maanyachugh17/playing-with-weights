#!/usr/bin/env python3
"""Cluster (prompt-level) paired bootstrap pooling all sampling seeds.

Rows per config = 24 prompts x S seeds (seed 100 from the original sweep + seeds/ replicates).
Each draw resamples PROMPTS with replacement and keeps all of a drawn prompt's seed samples,
so intervals reflect prompt variability while using every sample. Edits are paired with base
on the same prompts. Composite recomputed per draw.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .bootstrap_sweep import metrics
from .evaluate import summarize_rows

HERE = Path(__file__).resolve().parent
# Bonferroni over 3 configs x 6 metrics = 18 comparisons
ALPHA_B = 0.05 / 18
S24 = HERE / "results" / "sweep24"
CONFIGS = {"base": ("sweep_layers_base", "base"), "L21-20": ("sweep_layers_a8.0_k64_L21-20", "L21-20"),
           "L18-19": ("sweep_layers_a8.0_k64_L18-19", "L18-19"), "L23-22": ("sweep_layers_a8.0_k64_L23-22", "L23-22")}


def read(p):
    return [json.loads(l) for l in open(p)]


def collect():
    """config -> seed -> {prompt_id: row}; only complete (24-prompt) runs."""
    out = defaultdict(dict)
    for name, (orig, short) in CONFIGS.items():
        rows = read(S24 / f"{orig}.jsonl")
        out[name][100] = {r["id"]: r for r in rows}
        for p in sorted((S24 / "seeds").glob(f"seed*_{short}.jsonl")):
            seed = int(re.match(r"seed(\d+)_", p.name).group(1))
            if not p.with_suffix(".summary.json").exists():
                continue  # unfinished run
            out[name][seed] = {r["id"]: r for r in read(p)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=4000)
    args = ap.parse_args()
    data = collect()
    seeds = sorted(set.intersection(*[set(v) for v in data.values()]))
    ids = sorted(data["base"][seeds[0]])
    print(f"seeds used (complete for all configs): {seeds}; prompts: {len(ids)}; samples/config: {len(ids)*len(seeds)}")

    def rows_for(cfg, prompts):
        return [data[cfg][s][i] for i in prompts for s in seeds]

    per_seed = {}
    print("\nper-seed composite score (higher=better):")
    for cfg in CONFIGS:
        per_seed[cfg] = [metrics([data[cfg][s][i] for i in ids])["score"] for s in seeds]
        print(f"  {cfg:7}", " ".join(f"{x:7.3f}" for x in per_seed[cfg]), f"| mean {np.mean(per_seed[cfg]):7.3f}  sd {np.std(per_seed[cfg], ddof=1):.3f}")

    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ids), size=(args.b, len(ids)))
    keys = ["score", "score_no_boxed", "early_repeat", "no_repeat", "max_8gram", "first_repeat"]
    pooled = {k: {} for k in CONFIGS}
    diffs = {c: {k: [] for k in keys} for c in CONFIGS if c != "base"}
    for d in draws:
        sel = [ids[j] for j in d]
        mb = metrics(rows_for("base", sel))
        for c in diffs:
            me = metrics(rows_for(c, sel))
            for k in keys:
                diffs[c][k].append(me[k] - mb[k])
    report = {"seeds": seeds, "n_prompts": len(ids), "B": args.b, "per_seed_score": per_seed, "vs_base": {}}
    print("\npooled paired cluster-bootstrap, edit minus base:")
    for c, dd in diffs.items():
        pt = {k: metrics(rows_for(c, ids))[k] - metrics(rows_for("base", ids))[k] for k in keys}
        report["vs_base"][c] = {k: {"diff": pt[k], "ci95": [float(np.percentile(dd[k], 2.5)), float(np.percentile(dd[k], 97.5))], "ci_bonf": [float(np.percentile(dd[k], 100*ALPHA_B/2)), float(np.percentile(dd[k], 100*(1-ALPHA_B/2)))]} for k in keys}
        print(c)
        for k in keys:
            lo, hi = report["vs_base"][c][k]["ci95"]
            bl, bh = report["vs_base"][c][k]["ci_bonf"]
            print(f"  {k:15} {pt[k]:+9.3f}  95% CI [{lo:+9.3f}, {hi:+9.3f}]   Bonferroni(18) CI [{bl:+9.3f}, {bh:+9.3f}]")
    (S24 / "pooled_bootstrap_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
