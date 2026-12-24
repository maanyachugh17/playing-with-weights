#!/usr/bin/env python3
"""Extra sampling seeds for the n=24 sweep on a lean set of configs.

Seed is the OUTER loop, so every finished seed is a complete replicate across configs.
Resumable: a (seed, config) with a saved summary is skipped on restart.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .activations import mlp_write_along_u
from .data import load_jsonl
from .edit import apply_edit_to_model, restore_model, select_top_writers
from .evaluate import summarize_rows
from .generate import generate_dataset, load_model_and_tokenizer

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

CONFIGS = {"base": [], "L21-20": [21, 20], "L18-19": [18, 19], "L23-22": [23, 22]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seeds", default="1100,2100,3100", help="spaced >=1000 apart: prompt i uses seed+i")
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--sweep-file", default="split_sweep24.jsonl")
    ap.add_argument("--directions", default=str(RESULTS / "sweep24" / "directions.npz"))
    ap.add_argument("--out-dir", default=str(RESULTS / "sweep24" / "seeds"))
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dirs = np.load(args.directions)
    u_all = {int(k.split("_")[-1]): dirs[k] for k in dirs.files if k.startswith("u_layer_")}
    problems = load_jsonl(RESULTS / args.sweep_file)
    model, tok = load_model_and_tokenizer(args.model, device=args.device)

    for seed in [int(x) for x in args.seeds.split(",")]:
        for name, layers in CONFIGS.items():
            tag = f"seed{seed}_{name}"
            sp, jp = out / f"{tag}.summary.json", out / f"{tag}.jsonl"
            if sp.exists():
                print(f"[cached] {tag}", flush=True)
                continue
            print(f"=== {tag} ===", flush=True)
            backups = None
            if layers:
                s = mlp_write_along_u(model, {L: u_all[L] for L in layers})
                edits = [{"layer": L, "u": u_all[L], "cols": select_top_writers(s[L], k=args.k), "alpha": args.alpha}
                         for L in layers]
                backups = apply_edit_to_model(model, edits)
            try:
                if jp.exists():
                    jp.unlink()
                rows = generate_dataset(model, tok, problems, jp, max_new_tokens=args.max_new, seed=seed,
                                        device=args.device, early_repeat_threshold=3, stop_on_repeat=False)
                sp.write_text(json.dumps(summarize_rows(rows), default=float), encoding="utf-8")
            finally:
                if backups is not None:
                    restore_model(model, backups)


if __name__ == "__main__":
    main()
