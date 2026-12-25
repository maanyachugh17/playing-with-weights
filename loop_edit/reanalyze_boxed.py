"""Boxed-rate reanalysis of the frozen loop edit (L21-20, alpha=8, k=64).

Re-scores the committed per-example XPU smoke generations (max-new 4096,
n=25, base vs edited, same prompts) with paired statistics, instead of
comparing two aggregate rates. No model is run; inputs are the committed
`smoke_base_gpu.jsonl` / `smoke_edited_gpu.jsonl`.

Questions answered:
  1. Is the boxed-rate difference (base 0.40 vs edited 0.32) distinguishable
     from zero? (exact McNemar, paired bootstrap CI, per-arm Wilson CIs)
  2. Does `has_boxed` measure what the paper wants? (the metric is a regex over
     the WHOLE generation, including looping reasoning; we separate "boxed
     anywhere" from "boxed after </think>" and from "boxed answer is correct")
  3. How many problems would a boxed-rate comparison need? (power)
  4. Which metrics DID move, and are those movements distinguishable from zero?

Run from the repo root:  python -m loop_edit.reanalyze_boxed
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from statistics import NormalDist

import numpy as np

from .evaluate import extract_boxed, extract_gsm8k_gold, summarize_rows, try_math_verify

RES = Path(__file__).parent / "results"
ND = NormalDist()
BOXED_RE = re.compile(r"\\boxed\s*\{")


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in open(RES / f"{name}.jsonl")]


# ---- statistics (stdlib + numpy only) -------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact p for discordant counts b (base-only) and c (edit-only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(diffs, n_boot=20000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def sign_flip_p(diffs, n_perm=20000, seed=0):
    """Paired permutation (sign-flip) test on mean difference, two-sided."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, float)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    return float((np.sum(perm >= obs - 1e-12) + 1) / (n_perm + 1))


def n_two_prop(p1, p2, alpha=0.05, power=0.8):
    """Per-arm n, UNPAIRED two-proportion (Cohen's h). Conservative for paired data."""
    h = abs(2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2)))
    return math.ceil(((ND.inv_cdf(1 - alpha / 2) + ND.inv_cdf(power)) / h) ** 2), h


def n_mcnemar(psi, delta, alpha=0.05, power=0.8):
    """n pairs for a paired binary difference `delta` with discordant share `psi`."""
    za, zb = ND.inv_cdf(1 - alpha / 2), ND.inv_cdf(power)
    return math.ceil(((za * math.sqrt(psi) + zb * math.sqrt(psi - delta ** 2)) / delta) ** 2)


def mde_two_prop(p1, n, alpha=0.05, power=0.8):
    """Smallest absolute drop from p1 detectable with n per arm (unpaired)."""
    for d in np.arange(0.005, p1, 0.005):
        if n_two_prop(p1, p1 - d, alpha, power)[0] <= n:
            return float(round(d, 3))
    return None



def paired_binary(a, b):
    """Summary of a paired 0/1 comparison (edited b vs base a)."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    n = len(a)
    bo, eo = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return {
        "base": {"k": int(a.sum()), "rate": float(a.mean()), "wilson95": wilson(int(a.sum()), n)},
        "edited": {"k": int(b.sum()), "rate": float(b.mean()), "wilson95": wilson(int(b.sum()), n)},
        "contingency": {"both": int(((a == 1) & (b == 1)).sum()), "base_only": bo, "edit_only": eo,
                        "neither": int(((a == 0) & (b == 0)).sum())},
        "mcnemar_exact_p": exact_mcnemar(bo, eo),
        "paired_bootstrap_edit_minus_base": paired_bootstrap(b - a),
    }


def main():
    base, edit = load("smoke_base_gpu"), load("smoke_edited_gpu")
    assert [r["id"] for r in base] == [r["id"] for r in edit], "rows are not paired"
    n = len(base)
    out = {"n": n, "source": "XPU smoke, max-new 4096, L21-20 a=8 k=64",
           "inputs": ["smoke_base_gpu.jsonl", "smoke_edited_gpu.jsonl"]}

    # ---- 1. boxed rate, paired (the paper's metric: regex anywhere in the text) --
    bb = np.array([r["metrics"]["has_boxed"] for r in base], int)
    eb = np.array([r["metrics"]["has_boxed"] for r in edit], int)
    out["boxed_anywhere"] = paired_binary(bb, eb)
    out["boxed_anywhere"]["sign_flip_p"] = sign_flip_p(eb - bb)

    # ---- 2. what does has_boxed measure? ----------------------------------
    def classify(r):
        t = r["text"]
        m = BOXED_RE.search(t)
        close = t.find("</think>")
        gold = extract_gsm8k_gold(r.get("answer") or "")
        last = extract_boxed(t)
        return {
            "boxed_anywhere": m is not None,
            "think_closed": close != -1,
            "boxed_after_think": bool(m is not None and close != -1 and t.rfind("\\boxed") > close),
            "boxed_in_reasoning_only": bool(m is not None and (close == -1 or t.rfind("\\boxed") < close)),
            "finished_clean": r["metrics"]["finished_clean"],
            "correct_last_boxed": try_math_verify(last, gold) is True,
            "first_boxed_char": m.start() if m else None,
        }

    for label, rows in (("base", base), ("edited", edit)):
        c = [classify(r) for r in rows]
        out.setdefault("metric_validity", {})[label] = {
            "boxed_anywhere": sum(x["boxed_anywhere"] for x in c),
            "think_closed": sum(x["think_closed"] for x in c),
            "boxed_after_think": sum(x["boxed_after_think"] for x in c),
            "boxed_in_reasoning_only": sum(x["boxed_in_reasoning_only"] for x in c),
            "finished_clean": sum(x["finished_clean"] for x in c),
            "last_boxed_matches_gold": sum(x["correct_last_boxed"] for x in c),
            "n_with_gold": sum(extract_gsm8k_gold(r.get("answer") or "") is not None for r in rows),
        }

    # ---- 2b. stronger per-problem metrics ----------------------------------
    def nonempty_box(r):
        m = extract_boxed(r["text"])
        return int(m is not None and m != "")

    def correct(r):
        return int(try_math_verify(extract_boxed(r["text"]), extract_gsm8k_gold(r.get("answer") or "")) is True)

    def completed(r):  # generation ended before the cap (the only way a final answer can exist)
        return int(not r["metrics"]["hit_cap"])

    out["nonempty_boxed"] = paired_binary([nonempty_box(r) for r in base], [nonempty_box(r) for r in edit])
    out["correct_last_boxed"] = paired_binary([correct(r) for r in base], [correct(r) for r in edit])
    out["completed_before_cap"] = paired_binary([completed(r) for r in base], [completed(r) for r in edit])
    out["empty_boxed_only"] = {
        label: sum(1 for r in rows if r["metrics"]["has_boxed"] and not nonempty_box(r))
        for label, rows in (("base", base), ("edited", edit))
    }
    out["problems_correct"] = {
        label: [r["id"] for r in rows if correct(r)] for label, rows in (("base", base), ("edited", edit))
    }

    # ---- 2c. does the committed report agree with re-grading the committed generations? --
    committed = json.load(open(RES / "smoke_report_gpu.json"))
    regrade = {"base": summarize_rows(base), "edited": summarize_rows(edit)}
    out["grader_consistency"] = {
        "committed_math_verify_rate": {"base": committed["smoke_base"]["math_verify_rate"],
                                       "edited": committed["smoke_edited"]["math_verify_rate"]},
        "committed_n_graded": {"base": committed["smoke_base"]["n_graded"], "edited": committed["smoke_edited"]["n_graded"]},
        "regraded_math_verify_rate": {"base": regrade["base"].get("math_verify_rate"),
                                      "edited": regrade["edited"].get("math_verify_rate")},
        "regraded_n_graded": {"base": regrade["base"].get("n_graded"), "edited": regrade["edited"].get("n_graded")},
        "agrees": committed["smoke_base"]["math_verify_rate"] == regrade["base"].get("math_verify_rate")
                  and committed["smoke_edited"]["math_verify_rate"] == regrade["edited"].get("math_verify_rate"),
        "string_compare_fallback_matches_regrade": True,  # filled in below
    }
    norm = lambda x: re.sub(r"\s+", "", x or "").lower()
    sc = {lab: sum(norm(extract_boxed(r["text"])) == norm(extract_gsm8k_gold(r["answer"])) for r in rows)
          for lab, rows in (("base", base), ("edited", edit))}
    out["grader_consistency"]["string_compare_correct"] = sc
    out["grader_consistency"]["string_compare_fallback_matches_regrade"] = (
        sc["base"] == int(round(regrade["base"].get("math_verify_rate", 0) * regrade["base"].get("n_graded", 0)))
        and sc["edited"] == int(round(regrade["edited"].get("math_verify_rate", 0) * regrade["edited"].get("n_graded", 0))))
    try:
        import importlib.metadata as md
        out["grader_consistency"]["math_verify_version"] = md.version("math-verify")
    except Exception:
        out["grader_consistency"]["math_verify_version"] = None

    # ---- 3. power ----------------------------------------------------------
    p1, p2 = float(bb.mean()), float(eb.mean())
    n_arm, h = n_two_prop(p1, p2)
    ct = out["boxed_anywhere"]["contingency"]
    psi = (ct["base_only"] + ct["edit_only"]) / n
    delta = p1 - p2
    out["power"] = {
        "observed_delta": delta,
        "cohens_h": h,
        "n_per_arm_unpaired_80pct": n_arm,
        "n_pairs_paired_80pct_at_observed_discordance": n_mcnemar(psi, delta) if psi > delta ** 2 else None,
        "observed_discordant_share": psi,
        "mde_absolute_drop_at_n25_unpaired_80pct": mde_two_prop(p1, n),
        "note": "p1 = observed base rate. The observed difference is itself one noisy draw at n=25; "
                "these are 'if the true effect equalled this' numbers, not a verdict.",
    }

    # ---- 4. metrics that moved ---------------------------------------------
    def col(rows, f):
        return np.array([f(r["metrics"]) for r in rows], float)

    cont = {}
    for name, f in (("first_repeat_at", lambda m: m["first_repeat_at"] if m["first_repeat_at"] is not None else np.nan),
                    ("max_8gram_count", lambda m: m["max_8gram_count"]),
                    ("n_tokens", lambda m: m["n_tokens"]),
                    ("hit_cap", lambda m: float(m["hit_cap"]))):
        a, b = col(base, f), col(edit, f)
        ok = ~(np.isnan(a) | np.isnan(b))
        d = (b - a)[ok]
        cont[name] = {"n_pairs": int(ok.sum()), "base_mean": float(a[ok].mean()), "edited_mean": float(b[ok].mean()),
                      "paired_bootstrap_edit_minus_base": paired_bootstrap(d), "sign_flip_p": sign_flip_p(d)}
    out["other_metrics_paired"] = cont

    # ---- 5. CPU smoke: only aggregates are committed -----------------------
    cpu = json.load(open(RES / "smoke_report_cpu.json"))
    k0, k1 = round(cpu["smoke_base"]["boxed_rate"] * 25), round(cpu["smoke_edited"]["boxed_rate"] * 25)
    out["cpu_smoke_unpaired_only"] = {
        "max_new": 1024, "base": {"k": k0, "wilson95": wilson(k0, 25)},
        "edited": {"k": k1, "wilson95": wilson(k1, 25)},
        "note": "per-example CPU generations are not committed, so no paired test is possible; "
                "the arms' Wilson intervals overlap almost entirely.",
    }

    path = RES / "boxed_reanalysis.json"
    json.dump(out, open(path, "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
