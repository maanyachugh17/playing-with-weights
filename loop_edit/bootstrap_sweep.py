#!/usr/bin/env python3
"""Paired bootstrap over prompts for the n=24 sweep (edit vs base, same prompts)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import summarize_rows
from .sweep_layers import score

HERE = Path(__file__).resolve().parent


def load(path):
    return {r["id"]: r for r in (json.loads(l) for l in open(path))}


def metrics(rows):
    s = summarize_rows(rows)
    first = s["mean_first_repeat_at"] or 0.0
    # Composite without the boxed/finished_clean terms: has_boxed matches an *empty*
    # \\boxed{} echoed from the prompt inside the thinking, so it is not an answer signal.
    score_nb = (s.get("no_repeat_rate", 0.0) + 0.002 * first - s["hit_cap_rate"]
                - 0.05 * s["mean_max_8gram"] - s["early_repeat_rate"])
    return {
        "score": score(s),
        "score_no_boxed": score_nb,
        "early_repeat": s["early_repeat_rate"],
        "no_repeat": s.get("no_repeat_rate", 0.0),
        "boxed": s["boxed_rate"],
        "max_8gram": s["mean_max_8gram"],
        "first_repeat": s["mean_first_repeat_at"] or 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE / "results" / "sweep24"))
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = Path(args.dir)
    base = load(d / "sweep_layers_base.jsonl")
    ids = sorted(base)
    rng = np.random.default_rng(args.seed)
    draws = rng.integers(0, len(ids), size=(args.b, len(ids)))
    tags = sorted(p.name[len("sweep_layers_"):-len(".jsonl")] for p in d.glob("sweep_layers_a*.jsonl"))
    out = {}
    for tag in tags:
        ed = load(d / f"sweep_layers_{tag}.jsonl")
        assert set(ed) == set(base), tag
        point = {k: metrics([ed[i] for i in ids])[k] - metrics([base[i] for i in ids])[k] for k in metrics([base[i] for i in ids])}
        diffs = {k: [] for k in point}
        for idx in draws:
            sel = [ids[j] for j in idx]
            # resampled prompts can repeat; summarize_rows only needs the row list
            mb, me = metrics([base[i] for i in sel]), metrics([ed[i] for i in sel])
            for k in diffs:
                diffs[k].append(me[k] - mb[k])
        out[tag] = {
            k: {"diff": point[k], "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
                "p_diff_gt0": float(np.mean(np.array(v) > 0))}
            for k, v in diffs.items()
        }
    (d / "bootstrap_report.json").write_text(json.dumps({"B": args.b, "n": len(ids), "vs_base": out}, indent=2))
    for tag, m in out.items():
        print(tag)
        for k, v in m.items():
            print(f"  {k:13} diff={v['diff']:+8.3f}  95% CI [{v['ci95'][0]:+8.3f}, {v['ci95'][1]:+8.3f}]  P(diff>0)={v['p_diff_gt0']:.3f}")


if __name__ == "__main__":
    main()
