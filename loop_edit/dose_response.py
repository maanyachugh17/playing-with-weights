#!/usr/bin/env python3
"""Dose-response of the loop edit, with a matched random-direction control.

Question: does loop severity grow with edit strength alpha for OUR direction u at the
gap-top layers {23,22}, and is that growth specific to u? Any rank-one subtraction gets
more damaging as alpha grows, so the claim "u at 23/22 is specifically harmful" needs
arms that separate u from generic damage:

  u_L23-22   our direction u, top-k writer columns, alpha in the ladder
  rand_L23-22 same layers, SAME columns, but a seeded random unit direction r in place of u
              (the scale term s = W^T u is kept, so the edit has the same per-column size)
  u_L21-20   our direction at the lower-gap pair, for a layer-specificity comparison

Each config uses the same prompts and the same per-prompt sampling seeds, so comparisons are
paired. Resumable: a config whose rows file already has all prompts is skipped.

  python -m loop_edit.dose_response --device cpu --n-prompts 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .activations import mlp_write_along_u
from .data import load_jsonl
from .edit import apply_edit_numpy, restore_model, select_top_writers, unit
from .activations import get_down_proj, get_layers
from .generate import generate_dataset, load_model_and_tokenizer, resolve_device

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "dose_response"

# (arm, layers, alphas)
DEFAULT_CONFIGS = (
    [("u", [23, 22], a) for a in (2.0, 4.0, 8.0, 12.0)]
    + [("rand", [23, 22], a) for a in (4.0, 12.0)]
    + [("u", [21, 20], 12.0)]
)


# Confirmatory design (docs/dose-response-confirmatory-prereg.md): u vs a fresh random direction
# per replicate, at alpha 4 and 8, on layers 23/22.
POWERED_CONFIGS = (
    [("u", [23, 22], a) for a in (4.0, 8.0)] + [("rand", [23, 22], a) for a in (4.0, 8.0)]
)


def replication_configs(g, n, m):
    """Qwen3-0.6B replication (docs/qwen3-0.6b-replication-prereg.md, Addendum 1)."""
    return ([("u", g, 4.0), ("u", g, 8.0), ("u", n, 8.0), ("u", m, 8.0)]
            + [("rand", g, 4.0), ("rand", g, 8.0)])


def tag_of(arm, layers, alpha):
    return f"{arm}_L{'-'.join(map(str, layers))}_a{alpha:g}"


@torch.no_grad()
def apply_arm(model, arm, layers, alpha, u_all, k, rand_seed):
    """Edit in place; returns backups. `rand` swaps u for a seeded random unit direction."""
    layer_mods = get_layers(model)
    s_by = mlp_write_along_u(model, {L: u_all[L] for L in layers})
    backups = {}
    for L in layers:
        W_mod = get_down_proj(layer_mods[L])
        backups[f"layers.{L}.mlp.down_proj.weight"] = W_mod.weight.detach().cpu().clone()
        cols = select_top_writers(s_by[L], k=k)  # columns always chosen by u's write mass
        W = W_mod.weight.detach().float().cpu().numpy()
        if arm == "u":
            W_new = apply_edit_numpy(W, u_all[L], cols, alpha)
        else:
            r = unit(np.random.default_rng(rand_seed + L).standard_normal(W.shape[0]))
            m = np.zeros(W.shape[1])
            m[cols] = 1.0
            s = s_by[L]  # same scale term as the u edit, so per-column magnitude is matched
            W_new = np.asarray(W, np.float64) - alpha * np.outer(r, m * s)
        W_mod.weight.copy_(torch.from_numpy(W_new.astype(np.float32)).to(W_mod.weight.device).to(W_mod.weight.dtype))
    return backups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--rand-seed", type=int, default=7)
    ap.add_argument("--n-prompts", type=int, default=12)
    ap.add_argument("--sweep-file", default="split_sweep24.jsonl")
    ap.add_argument("--directions", default=str(RESULTS / "sweep24" / "directions.npz"))
    ap.add_argument("--out-name", default="dose_response", help="subdir of results/")
    ap.add_argument("--layers-g", default="27,25")
    ap.add_argument("--layers-n", default="24,22")
    ap.add_argument("--layers-m", default="13,14")
    ap.add_argument("--configs", choices=("pilot", "powered", "replication"), default="pilot")
    args = ap.parse_args()
    global OUT
    OUT = RESULTS / args.out_name
    ints = lambda x: [int(v) for v in x.split(",")]
    configs = {"powered": POWERED_CONFIGS, "pilot": DEFAULT_CONFIGS,
               "replication": replication_configs(ints(args.layers_g), ints(args.layers_n), ints(args.layers_m))}[args.configs]

    device = resolve_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    dirs = np.load(args.directions)
    u_all = {int(k.split("_")[-1]): dirs[k] for k in dirs.files if k.startswith("u_layer_")}
    problems = load_jsonl(RESULTS / args.sweep_file)[: args.n_prompts]
    model, tok = load_model_and_tokenizer(args.model, device=device)

    def run(tag, backups_fn):
        path = OUT / f"{tag}.jsonl"
        if path.exists() and sum(1 for _ in path.open()) >= len(problems):
            print(f"[cached] {tag}", flush=True)
            return
        if path.exists():
            path.unlink()
        backups = backups_fn()
        print(f"=== {tag} ===", flush=True)
        generate_dataset(model, tok, problems, path, max_new_tokens=args.max_new, seed=args.seed,
                         device=device, early_repeat_threshold=3, stop_on_repeat=False)
        if backups:
            restore_model(model, backups)

    run("base", lambda: None)
    for arm, layers, alpha in configs:
        run(tag_of(arm, layers, alpha),
            lambda a=arm, l=layers, al=alpha: apply_arm(model, a, l, al, u_all, args.k, args.rand_seed))
    (OUT / "protocol.json").write_text(json.dumps({
        "model": args.model, "device": device, "max_new": args.max_new, "k": args.k, "seed": args.seed,
        "rand_seed": args.rand_seed, "n_prompts": len(problems), "sweep_file": args.sweep_file,
        "directions": args.directions, "configs": [tag_of(*c) for c in configs],
        "torch": torch.__version__,
    }, indent=2))
    print("done", flush=True)


if __name__ == "__main__":
    main()
