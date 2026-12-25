#!/usr/bin/env python3
"""Re-score existing paired base/edited generations with the study's loop metrics.

No model needed. Example (the Arc XPU smoke at max-new 4096):

    python -m loop_edit.study.reanalyze \
        --base loop_edit/results/smoke_base_gpu.jsonl \
        --cond loop_edit/results/smoke_edited_gpu.jsonl \
        --max-new 4096 --out loop_edit/results/study_reanalysis_smoke_gpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..data import load_jsonl
from ..evaluate import summarize_rows
from .grading import grade
from .loopmetrics import FINISHED, LOOP, TRUNC, classify, position_matched
from .stats import paired_rate_diff


def score_rows(rows: list[dict], max_new: int, tau: float = 0.75) -> list[dict]:
    out = []
    for r in rows:
        t = classify(r["token_ids"], max_new, tau=tau)
        out.append(
            {
                "id": r["id"],
                **t.to_dict(),
                "correct": grade(r.get("text") or "", r.get("answer")),
                "closed_think": "</think>" in (r.get("text") or ""),
                "legacy_early_repeat": bool(r["metrics"]["early_repeat"]),
            }
        )
    return out


def rates(scored: list[dict]) -> dict:
    n = max(len(scored), 1)
    graded = [s["correct"] for s in scored if s["correct"] is not None]
    return {
        "n": len(scored),
        "loop_rate": sum(s["label"] == LOOP for s in scored) / n,
        "truncated_progress_rate": sum(s["label"] == TRUNC for s in scored) / n,
        "finished_rate": sum(s["label"] == FINISHED for s in scored) / n,
        "accuracy": (sum(graded) / len(graded)) if graded else None,
        "n_graded": len(graded),
        "legacy_early_repeat_rate": sum(s["legacy_early_repeat"] for s in scored) / n,
        "mean_loop_onset": (
            float(np.mean([s["loop_onset"] for s in scored if s["loop_onset"] is not None]))
            if any(s["loop_onset"] is not None for s in scored)
            else None
        ),
        "mean_repeat_frac": float(np.mean([s["mean_repeat_frac"] for s in scored])) if scored else None,
    }


def paired(base: list[dict], cond: list[dict]) -> dict:
    bmap = {s["id"]: s for s in base}
    ids = [s["id"] for s in cond if s["id"] in bmap]
    b = [bmap[i] for i in ids]
    c = [s for s in cond if s["id"] in bmap]
    out = {"n_paired": len(ids)}
    for name, fn in {
        "loop": lambda s: s["label"] == LOOP,
        "finished": lambda s: s["label"] == FINISHED,
        "correct": lambda s: bool(s["correct"]),
    }.items():
        out[name] = paired_rate_diff([fn(x) for x in b], [fn(x) for x in c])
    # Transition matrix of terminal labels (base -> cond)
    labels = [FINISHED, TRUNC, LOOP]
    out["transitions"] = {
        lb: {lc: sum(1 for x, y in zip(b, c) if x["label"] == lb and y["label"] == lc) for lc in labels}
        for lb in labels
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--cond", required=True, type=Path)
    ap.add_argument("--max-new", required=True, type=int)
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    base_rows, cond_rows = load_jsonl(args.base), load_jsonl(args.cond)
    base, cond = score_rows(base_rows, args.max_new, args.tau), score_rows(cond_rows, args.max_new, args.tau)

    sensitivity = {}
    for tau in (0.6, 0.7, 0.75, 0.8, 0.9):
        b, c = score_rows(base_rows, args.max_new, tau), score_rows(cond_rows, args.max_new, tau)
        sensitivity[str(tau)] = {
            "base_loop_rate": rates(b)["loop_rate"],
            "cond_loop_rate": rates(c)["loop_rate"],
            "paired_loop": paired(b, c)["loop"],
        }

    # Position-matched repeat fraction: base loopers vs base non-loopers, and base vs cond.
    positions = [p for p in (256, 512, 1024, 1536, 2048, 2560, 3072, 3584) if p + 256 <= args.max_new]
    lab = {s["id"]: s["label"] for s in base}
    pm = position_matched(
        {
            "base_eventual_loop": [r["token_ids"] for r in base_rows if lab[r["id"]] == LOOP],
            "base_not_loop": [r["token_ids"] for r in base_rows if lab[r["id"]] != LOOP],
            "base_all": [r["token_ids"] for r in base_rows],
            "cond_all": [r["token_ids"] for r in cond_rows],
        },
        positions,
    )

    report = {
        "inputs": {"base": str(args.base), "cond": str(args.cond), "max_new": args.max_new, "tau": args.tau},
        "base": rates(base),
        "cond": rates(cond),
        "legacy_summary": {"base": summarize_rows(base_rows), "cond": summarize_rows(cond_rows)},
        "paired": paired(base, cond),
        "tau_sensitivity": sensitivity,
        "position_matched_repeat_frac": pm,
        "per_problem": {"base": base, "cond": cond},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / "report.md").write_text(render_md(report), encoding="utf-8")
    print(render_md(report))


def _f(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def render_md(r: dict) -> str:
    b, c, p = r["base"], r["cond"], r["paired"]
    lines = [
        f"# Re-analysis: `{Path(r['inputs']['cond']).name}` vs `{Path(r['inputs']['base']).name}`",
        "",
        f"max_new={r['inputs']['max_new']}, loop threshold τ={r['inputs']['tau']} (8-gram repeat fraction, last 2 windows of 256)",
        "",
        "| metric | base | cond | paired diff [95% CI] | McNemar p |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, key in [("verbatim loop rate", "loop"), ("finished rate", "finished"), ("accuracy", "correct")]:
        bk = {"loop": "loop_rate", "finished": "finished_rate", "correct": "accuracy"}[key]
        d = p[key]
        lines.append(
            f"| {name} | {_f(b[bk])} | {_f(c[bk])} | {d['diff']:+.2f} [{_f(d['ci'][0])}, {_f(d['ci'][1])}] | {d['p']:.3f} |"
        )
    lines += [
        f"| truncated-but-progressing | {_f(b['truncated_progress_rate'])} | {_f(c['truncated_progress_rate'])} | | |",
        f"| legacy early_repeat_rate | {_f(b['legacy_early_repeat_rate'])} | {_f(c['legacy_early_repeat_rate'])} | | |",
        f"| legacy math_verify_rate | {_f(r['legacy_summary']['base'].get('math_verify_rate'))} | {_f(r['legacy_summary']['cond'].get('math_verify_rate'))} | | |",
        f"| mean loop onset (tokens) | {_f(b['mean_loop_onset'], 0)} | {_f(c['mean_loop_onset'], 0)} | | |",
        "",
        "## Terminal-state transitions (rows = base, cols = cond)",
        "",
        "| base \\ cond | finished | truncated_progress | verbatim_loop |",
        "| --- | --- | --- | --- |",
    ]
    for lb, row in p["transitions"].items():
        lines.append(f"| {lb} | " + " | ".join(str(v) for v in row.values()) + " |")
    lines += ["", "## Threshold sensitivity", "", "| τ | base loop | cond loop | diff [95% CI] | p |", "| --- | --- | --- | --- | --- |"]
    for tau, s in r["tau_sensitivity"].items():
        d = s["paired_loop"]
        lines.append(f"| {tau} | {_f(s['base_loop_rate'])} | {_f(s['cond_loop_rate'])} | {d['diff']:+.2f} [{_f(d['ci'][0])}, {_f(d['ci'][1])}] | {d['p']:.3f} |")
    pm = r["position_matched_repeat_frac"]
    pos = list(next(iter(pm.values())).keys())
    lines += ["", "## Position-matched repeat fraction (mean over sequences alive at that token; n in parens)", ""]
    lines.append("| group | " + " | ".join(str(x) for x in pos) + " |")
    lines.append("| --- |" + " --- |" * len(pos))
    for g, vals in pm.items():
        lines.append(f"| {g} | " + " | ".join(f"{_f(v['mean'])} ({v['n_alive']})" for v in vals.values()) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
