#!/usr/bin/env python3
"""Primary-metric reanalysis: does a *correct* \\boxed{} answer appear anywhere in the
generation (within the budget), regardless of whether the model keeps going?
Zero new compute: grades the saved sweep generations against the split gold answers."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def boxed_contents(text: str) -> list[str]:
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            out.append(text[m.end(): i - 1])
    return out


def gold_answer(row: dict) -> str | None:
    a = row["answer"]
    if row["source"].startswith("gsm8k"):
        return a.split("####")[-1].strip().replace(",", "") if "####" in a else None
    b = boxed_contents(a)
    return b[-1] if b else None


def norm(s: str) -> str:
    s = s.strip().strip("$").replace("\\!", "").replace("\\,", "").replace("dfrac", "frac").replace("tfrac", "frac")
    s = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "").replace("\\$", "").replace("$", "").replace(" ", "").rstrip(".")
    if re.fullmatch(r"-?[\d,]+(\.\d+)?", s):
        s = s.replace(",", "")
    return s


def equal(pred: str, gold: str) -> bool:
    a, b = norm(pred), norm(gold)
    if a == b:
        return True
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        pass
    try:
        from math_verify import parse, verify
        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:  # noqa: BLE001
        return False


def grade(row: dict) -> dict:
    gold = gold_answer(row)
    boxes = boxed_contents(row["text"])
    return {
        "has_boxed": bool(boxes),
        "graded": gold is not None,
        "correct_any": bool(gold is not None and any(equal(b, gold) for b in boxes)),
        "correct_last": bool(gold is not None and boxes and equal(boxes[-1], gold)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(HERE / "results" / "sweep24"))
    ap.add_argument("--b", type=int, default=10000)
    args = ap.parse_args()
    d = Path(args.dir)
    load = lambda tag: {r["id"]: r for r in (json.loads(l) for l in open(d / f"sweep_layers_{tag}.jsonl"))}
    base = load("base")
    ids = sorted(base)
    tags = ["base"] + sorted(p.name[13:-6] for p in d.glob("sweep_layers_a*.jsonl"))
    G = {t: {i: grade(r) for i, r in load(t).items()} for t in tags}
    ungraded = [i for i in ids if not G["base"][i]["graded"]]
    print(f"n={len(ids)}  prompts without gold: {len(ungraded)}")
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ids), size=(args.b, len(ids)))
    report = {}
    print(f"{'config':26} boxed  correct_any  correct_last | Δcorrect_any vs base [95% CI]  disc(+/-)")
    for t in tags:
        v = {k: np.array([G[t][i][k] for i in ids], float) for k in ("has_boxed", "correct_any", "correct_last")}
        bv = np.array([G["base"][i]["correct_any"] for i in ids], float)
        diff = v["correct_any"] - bv
        bs = diff[draws].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        plus, minus = int((diff > 0).sum()), int((diff < 0).sum())
        report[t] = {
            "boxed": int(v["has_boxed"].sum()), "correct_any": int(v["correct_any"].sum()),
            "correct_last": int(v["correct_last"].sum()), "n": len(ids),
            "diff_correct_any": float(diff.mean()), "ci95": [float(lo), float(hi)],
            "prompts_gained": plus, "prompts_lost": minus,
        }
        print(f"{t:26} {int(v['has_boxed'].sum()):>3}/{len(ids)}  {int(v['correct_any'].sum()):>3}/{len(ids)}       "
              f"{int(v['correct_last'].sum()):>3}/{len(ids)}      | {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]   +{plus}/-{minus}")
    (d / "boxed_correct_report.json").write_text(json.dumps({"ungraded": ungraded, "vs_base": report}, indent=2))


if __name__ == "__main__":
    main()
