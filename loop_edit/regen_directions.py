#!/usr/bin/env python3
"""Rebuild directions.npz (gitignored) from the saved diagnose split, using the
phase-1 settings, without touching the committed splits or reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .activations import attribute_writer_mass, collect_early_late_from_generations
from .data import load_jsonl
from .edit import closure_direction
from .generate import format_prompt, generate_dataset, load_model_and_tokenizer
from .metrics import GenMetrics

RESULTS = Path(__file__).resolve().parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diag-max-tokens", type=int, default=640)
    ap.add_argument("--max-contrast", type=int, default=8)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--act-max-length", type=int, default=768)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, tok = load_model_and_tokenizer(args.model, device=args.device)
    problems = load_jsonl(RESULTS / "split_diagnose.jsonl")
    rows = generate_dataset(
        model, tok, problems, out / "diagnose_generations.jsonl",
        max_new_tokens=args.diag_max_tokens, seed=args.seed, device=args.device,
        early_repeat_threshold=3,
    )
    loops = [r for r in rows if GenMetrics(**r["metrics"]).early_repeat or GenMetrics(**r["metrics"]).hit_cap]
    contrast = (loops or rows)[: args.max_contrast]
    print("contrast rows:", len(contrast), flush=True)
    acts = collect_early_late_from_generations(
        model, tok, contrast, format_prompt_fn=format_prompt, device=args.device,
        max_length=args.act_max_length, early_window=args.window, late_window=args.window,
    )
    u_all, gaps = {}, {}
    for L in acts["h_late"]:
        u_all[L] = closure_direction(acts["h_late"][L], acts["h_early"][L])
        gaps[L] = float(np.linalg.norm(acts["h_late"][L].mean(0) - acts["h_early"][L].mean(0)))
    writers = attribute_writer_mass(model, u_all)
    top = sorted(writers, key=lambda r: -(0.5 * gaps.get(r["layer"], 0) + 0.5 * r["pos_mass"] / (writers[0]["pos_mass"] + 1e-9)))
    np.savez(out / "directions.npz", **{f"u_layer_{L}": u_all[L] for L in sorted(u_all)})
    ref = json.loads((RESULTS / "localization.json").read_text())["combined"]
    print("regenerated top layers:", [r["layer"] for r in top[:8]])
    print("committed   top layers:", [r["layer"] for r in ref[:8]])
    # cosine vs frozen u for 21,20 (committed in frozen_edit.json)
    fz = json.loads((RESULTS / "frozen_edit.json").read_text())["edits"]
    for e in fz:
        a, b = np.array(e["u"]), u_all[e["layer"]]
        print(f"layer {e['layer']}: cos(regen u, frozen u) = {float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))):.4f}")


if __name__ == "__main__":
    main()
