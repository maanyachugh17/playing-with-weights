#!/usr/bin/env python3
"""Gate check from docs/qwen3-0.6b-replication-prereg.md: does the UNEDITED model loop enough
under a 512-token cap for the repetition metric to be informative?
Gate: base early-repeat rate >= 0.30 AND (hit-cap < 1.00 OR max 8-gram >= 4 on >= 25% of prompts)."""
import argparse, json
from pathlib import Path
import numpy as np
from .data import load_jsonl
from .generate import generate_dataset, load_model_and_tokenizer, resolve_device

ROOT = Path(__file__).resolve().parent / "results"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out-dir", default="qwen3_0p6b")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=512)
    a = ap.parse_args()
    out = ROOT / a.out_dir; out.mkdir(parents=True, exist_ok=True)
    probs = load_jsonl(ROOT / "split_sweep24.jsonl")
    dev = resolve_device(a.device)
    model, tok = load_model_and_tokenizer(a.model, device=dev)
    path = out / "gate_base.jsonl"
    generate_dataset(model, tok, probs, path, max_new_tokens=a.max_new, seed=a.seed, device=dev,
                     early_repeat_threshold=3, stop_on_repeat=False)
    rows = [json.loads(l) for l in open(path)]
    m = [r["metrics"] for r in rows]
    early = float(np.mean([x["early_repeat"] for x in m]))
    cap = float(np.mean([x["hit_cap"] for x in m]))
    m8 = np.array([x["max_8gram_count"] for x in m])
    frac4 = float((m8 >= 4).mean())
    passed = early >= 0.30 and (cap < 1.0 or frac4 >= 0.25)
    rep = {"model": a.model, "n": len(rows), "early_repeat_rate": early, "hit_cap_rate": cap,
           "frac_max8_ge4": frac4, "mean_log1p_max8": float(np.log1p(m8).mean()),
           "mean_max8": float(m8.mean()), "gate_passed": bool(passed)}
    (out / "gate_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
