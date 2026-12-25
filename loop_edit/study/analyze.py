#!/usr/bin/env python3
"""Does localization predict intervention outcome? Analyze a run_study directory.

    python -m loop_edit.study.analyze --study-dir loop_edit/results/study/Qwen__Qwen3.5-0.8B

Outputs analysis.json and analysis.md in the study dir. Torch-free.

Questions answered
  Q1 (layer sweep)   per-layer paired effect of the targeted edit on loop rate,
                     finish rate, accuracy and reference-trace NLL.
  Q2 (prediction)    Spearman correlation across layers between each localization
                     signal and each outcome, with bootstrap CIs; and where the
                     top-ranked layer by each signal lands in the outcome ranking.
  Q3 (controls)      targeted effect minus norm-matched random-direction /
                     random-column effects at the same layer, and the position of
                     the targeted effect in the pooled control distribution.
                     Sign-flip (neg) as a causal-direction check.
  Q6 (preservation)  ΔNLL and Δaccuracy reported next to every loop effect.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..data import load_jsonl
from .loopmetrics import FINISHED, LOOP
from .stats import bootstrap_ci, null_position, paired_rate_diff, spearman

PREDICTORS = ("gap", "gap_rel", "dprime", "probe_auroc_heldout", "pos_mass", "topk_mass", "max_s")


def outcomes(base_rows: list[dict], rows: list[dict]) -> dict:
    bmap = {r["id"]: r for r in base_rows}
    pairs = [(bmap[r["id"]], r) for r in rows if r["id"] in bmap]
    if not pairs:
        return {}
    b, c = zip(*pairs)
    out = {"n": len(pairs)}
    for name, fn in {
        "loop": lambda r: r["traj"]["label"] == LOOP,
        "finished": lambda r: r["traj"]["label"] == FINISHED,
        "correct": lambda r: bool(r.get("correct")),
    }.items():
        out[name] = paired_rate_diff([fn(x) for x in b], [fn(x) for x in c])
        out[f"{name}_rate"] = float(np.mean([fn(x) for x in c]))
    return out


def load_study(d: Path) -> dict:
    loc = json.loads((d / "localization.json").read_text())
    base_rows = load_jsonl(d / "eval_base.jsonl") if (d / "eval_base.jsonl").exists() else []
    base_nll = json.loads((d / "nll_base.json").read_text())
    conds = []
    for p in sorted((d / "conditions").glob("*.json")):
        rec = json.loads(p.read_text())
        jl = p.with_suffix(".jsonl")
        rows = load_jsonl(jl) if jl.exists() else []
        rec["outcomes"] = outcomes(base_rows, rows) if rows else {}
        rec["d_nll"] = rec["nll"]["mean_nll"] - base_nll["mean_nll"]
        conds.append(rec)
    return {"loc": loc, "base_rows": base_rows, "base_nll": base_nll, "conds": conds}


def effect(rec: dict, key: str) -> float | None:
    if key == "d_nll":
        return rec["d_nll"]
    o = rec["outcomes"].get(key)
    return None if o is None else o["diff"]


def analyze(study: dict, alpha: float | None = None) -> dict:
    conds = study["conds"]
    sweep = [c for c in conds if c["condition"]["group"] == "layer_sweep" and len(c["condition"]["layers"]) == 1]
    if alpha is None and sweep:
        alpha = sorted({c["condition"]["alpha"] for c in sweep if c["condition"]["kind"] == "targeted"})[0]
    by_layer: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for c in sweep:
        if c["condition"]["alpha"] != alpha:
            continue
        by_layer[c["condition"]["layers"][0]][c["condition"]["kind"]].append(c)

    out_keys = ["loop", "finished", "correct", "d_nll"]
    loc_by_layer = {r["layer"]: r for r in study["loc"]["layers"]}

    # Pooled control null per outcome (norm-matched random dirs / cols, all layers).
    pooled = {k: [effect(c, k) for L in by_layer for kind in ("rand_dir", "rand_cols") for c in by_layer[L][kind]] for k in out_keys}

    layers = []
    for L in sorted(by_layer):
        g = by_layer[L]
        if not g["targeted"]:
            continue
        t = g["targeted"][0]
        row = {"layer": L, **{f"pred_{p}": loc_by_layer.get(L, {}).get(p) for p in PREDICTORS}}
        row["edit_fro_norm"] = t["edits"][0]["edit_fro_norm"]
        row["realized_fro_norm"] = t["edits"][0].get("realized_fro_norm")
        for k in out_keys:
            te = effect(t, k)
            row[f"targeted_{k}"] = te
            for kind in ("rand_dir", "rand_cols", "neg"):
                vals = [effect(c, k) for c in g[kind] if effect(c, k) is not None]
                row[f"{kind}_{k}"] = float(np.mean(vals)) if vals else None
            ctrl = [effect(c, k) for kind in ("rand_dir", "rand_cols") for c in g[kind] if effect(c, k) is not None]
            row[f"specificity_{k}"] = (te - float(np.mean(ctrl))) if (te is not None and ctrl) else None
            row[f"null_{k}"] = null_position(te, [v for v in pooled[k] if v is not None]) if te is not None else None
        o = t["outcomes"].get("loop")
        row["targeted_loop_ci"] = o["ci"] if o else None
        row["targeted_loop_p"] = o["p"] if o else None
        layers.append(row)

    # Q2: predictor -> outcome correlations across layers.
    corr = {}
    for p in PREDICTORS + ("edit_fro_norm",):
        key = p if p == "edit_fro_norm" else f"pred_{p}"
        for k in out_keys:
            for prefix in ("targeted", "specificity"):
                ok = [(r[key], r[f"{prefix}_{k}"]) for r in layers if r.get(key) is not None and r.get(f"{prefix}_{k}") is not None]
                if len(ok) < 4:
                    continue
                x, y = map(np.asarray, zip(*ok))
                rho, lo, hi = bootstrap_ci(lambda a, b: spearman(a, b), x, y)
                corr[f"{p}->{prefix}_{k}"] = {"rho": rho, "ci": [lo, hi], "n_layers": len(ok)}

    # Does the top layer by each predictor give the best loop reduction?
    top_pick = {}
    lw = [r for r in layers if r.get("targeted_loop") is not None]
    if lw:
        order = sorted(lw, key=lambda r: r["targeted_loop"])  # most negative = biggest loop reduction
        rank_of = {r["layer"]: i + 1 for i, r in enumerate(order)}
        for p in PREDICTORS:
            cand = [r for r in lw if r.get(f"pred_{p}") is not None]
            if cand:
                best = max(cand, key=lambda r: r[f"pred_{p}"])
                top_pick[p] = {"layer": best["layer"], "loop_effect": best["targeted_loop"], "rank_among_layers": rank_of[best["layer"]], "of": len(lw)}
        top_pick["best_by_outcome"] = {"layer": order[0]["layer"], "loop_effect": order[0]["targeted_loop"]}

    strength = [
        {
            "layer": c["condition"]["layers"][0], "kind": c["condition"]["kind"], "alpha": c["condition"]["alpha"],
            "effective_alpha": c["edits"][0]["effective_alpha"], "edit_fro_norm": c["edits"][0]["edit_fro_norm"],
            **{k: effect(c, k) for k in out_keys},
        }
        for c in conds
        if c["condition"]["group"] == "strength" or (c["condition"]["kind"] in ("targeted", "rand_dir") and c["condition"]["layers"][0] in {x["condition"]["layers"][0] for x in conds if x["condition"]["group"] == "strength"} and c["condition"].get("ctrl_seed", 0) == 0)
    ]
    strength.sort(key=lambda r: (r["layer"], r["kind"], r["alpha"]))

    base = study["base_rows"]
    return {
        "alpha": alpha,
        "base": {
            "n": len(base),
            "loop_rate": float(np.mean([r["traj"]["label"] == LOOP for r in base])) if base else None,
            "finished_rate": float(np.mean([r["traj"]["label"] == FINISHED for r in base])) if base else None,
            "accuracy": float(np.mean([bool(r.get("correct")) for r in base])) if base else None,
            "mean_nll": study["base_nll"]["mean_nll"],
        },
        "direction_estimation": {k: v for k, v in study["loc"].items() if k != "layers"},
        "layers": layers,
        "correlations": corr,
        "top_pick": top_pick,
        "strength": strength,
    }


def _f(x, nd=2, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def render_md(a: dict) -> str:
    L = [f"# Localization vs intervention (α={a['alpha']})", ""]
    b = a["base"]
    L += [f"Base: n={b['n']}, loop={_f(b['loop_rate'])}, finished={_f(b['finished_rate'])}, acc={_f(b['accuracy'])}, ref NLL={_f(b['mean_nll'], 3)}", ""]
    L += ["Direction estimation: " + json.dumps(a["direction_estimation"]), ""]
    L += ["## Q1/Q3: per-layer effects (paired vs base; controls are norm-matched)", ""]
    L += ["| layer | gap | AUROC | topk_mass | ‖ΔW‖ realized/intended | Δloop targeted [CI] | Δloop rand_dir | Δloop rand_cols | Δloop neg | specificity | Δacc | ΔNLL | ΔNLL rand_dir |", "|" + " --- |" * 13]
    for r in a["layers"]:
        ci = r["targeted_loop_ci"]
        L.append(
            f"| {r['layer']} | {_f(r['pred_gap'])} | {_f(r['pred_probe_auroc_heldout'])} | {_f(r['pred_topk_mass'])} | "
            f"{_f(r['realized_fro_norm'] / r['edit_fro_norm'] if r.get('realized_fro_norm') and r['edit_fro_norm'] else None)} | "
            f"{_f(r['targeted_loop'], sign=True)}" + (f" [{_f(ci[0], sign=True)}, {_f(ci[1], sign=True)}]" if ci else "") + " | "
            f"{_f(r['rand_dir_loop'], sign=True)} | {_f(r['rand_cols_loop'], sign=True)} | {_f(r['neg_loop'], sign=True)} | "
            f"{_f(r['specificity_loop'], sign=True)} | {_f(r['targeted_correct'], sign=True)} | {_f(r['targeted_d_nll'], 3, True)} | {_f(r['rand_dir_d_nll'], 3, True)} |"
        )
    L += ["", "## Q2: does a localization signal predict outcome? (Spearman across layers, 95% bootstrap CI)", "", "| predictor → outcome | ρ | CI | layers |", "| --- | --- | --- | --- |"]
    for k, v in a["correlations"].items():
        L.append(f"| {k} | {_f(v['rho'], sign=True)} | [{_f(v['ci'][0], sign=True)}, {_f(v['ci'][1], sign=True)}] | {v['n_layers']} |")
    if a["top_pick"]:
        L += ["", "## Top-ranked layer by each signal vs its loop effect", "", "| signal | layer | Δloop | rank (1 = biggest reduction) |", "| --- | --- | --- | --- |"]
        for p, v in a["top_pick"].items():
            if p == "best_by_outcome":
                continue
            L.append(f"| {p} | {v['layer']} | {_f(v['loop_effect'], sign=True)} | {v['rank_among_layers']}/{v['of']} |")
        bb = a["top_pick"]["best_by_outcome"]
        L.append(f"| *(oracle)* | {bb['layer']} | {_f(bb['loop_effect'], sign=True)} | 1 |")
    if a["strength"]:
        L += ["", "## Strength curves", "", "| layer | kind | α | eff. α | ‖ΔW‖_F | Δloop | Δacc | ΔNLL |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in a["strength"]:
            L.append(f"| {r['layer']} | {r['kind']} | {r['alpha']:g} | {_f(r['effective_alpha'])} | {_f(r['edit_fro_norm'])} | {_f(r['loop'], sign=True)} | {_f(r['correct'], sign=True)} | {_f(r['d_nll'], 3, True)} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", required=True, type=Path)
    ap.add_argument("--alpha", type=float, default=None)
    args = ap.parse_args()
    a = analyze(load_study(args.study_dir), args.alpha)
    (args.study_dir / "analysis.json").write_text(json.dumps(a, indent=2))
    md = render_md(a)
    (args.study_dir / "analysis.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
