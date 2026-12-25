#!/usr/bin/env python3
"""Localization-vs-intervention study driver (GPU/XPU recommended).

Phases (all resumable; re-running skips finished work):

  directions  generate base rollouts on the direction split (no early stop), label
              terminal states, estimate a per-layer loop direction from
              position-matched loop vs control windows, and record every
              localization signal per layer (gap, probe AUROC, writer mass).
  base        generate base rollouts on the eval split under the exact protocol
              used for every condition; collect reference traces for NLL.
  sweep       for every condition (each layer × {targeted, controls}, plus
              strength curves): apply edit, measure teacher-forced NLL on
              reference traces (reasoning preservation, cheap), then generate the
              eval split with identical seeds, then restore weights.

Then: python -m loop_edit.study.analyze --study-dir <out>

Example (Qwen3.5-0.8B, all layers, two control families, 2 seeds each):

    python -m loop_edit.study.run_study --model Qwen/Qwen3.5-0.8B --device auto \
        --n-dir 24 --n-eval 32 --max-new 2048 --alpha 8 --k 64 \
        --controls rand_dir,rand_cols,neg --n-ctrl-seeds 2 \
        --strength-layers 20,21,23 --strength-alphas 2,4,8,16

Cost scales as (#conditions × n_eval × max_new). Use `--nll-only` for a quick
first pass over every condition (no generation), or `--layers` to restrict.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..activations import get_down_proj, get_layers
from ..data import build_splits, load_jsonl, save_jsonl
from ..edit import apply_edit_to_model, restore_model
from ..generate import format_prompt, generate_one, load_model_and_tokenizer, resolve_device
from .conditions import Condition, build_conditions, layer_edit, unit
from .grading import grade
from .loopmetrics import FINISHED, LOOP, Trajectory, classify, matched_windows

ROOT = Path(__file__).resolve().parents[1]


def slug(model_id: str) -> str:
    return model_id.replace("/", "__")


def _sync_empty(device: str) -> None:
    if device.startswith("xpu") and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()
    elif device.startswith("cuda"):
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- generation


def generate_rows(model, tok, problems, out_path: Path, args, device: str, label: str) -> list[dict]:
    """Resume-safe generation: keeps rows already in out_path, generates the rest.

    Seeds are seed+index of the problem in the split, so every condition sees the
    same sampling noise for the same problem (paired design).
    """
    done = {r["id"]: r for r in load_jsonl(out_path)} if out_path.exists() else {}
    rows = []
    for i, prob in enumerate(problems):
        if prob["id"] in done:
            rows.append(done[prob["id"]])
            continue
        t0 = time.time()
        r = generate_one(
            model, tok, prob["prompt"], max_new_tokens=args.max_new if label != "dir" else args.dir_max_new,
            seed=args.seed + i, device=device, stop_on_repeat=False,
        )
        cap = args.max_new if label != "dir" else args.dir_max_new
        traj = classify(r["token_ids"], cap, tau=args.tau)
        r.update(
            {
                "id": prob["id"],
                "source": prob.get("source"),
                "answer": prob.get("answer"),
                "traj": traj.to_dict(),
                "correct": grade(r["text"], prob.get("answer")),
            }
        )
        with out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rows.append(r)
        print(
            f"  [{label} {i+1}/{len(problems)}] {prob['id']} {traj.label} n={traj.n_tokens} "
            f"onset={traj.loop_onset} correct={r['correct']} ({time.time()-t0:.0f}s)",
            flush=True,
        )
        _sync_empty(device)
    return rows


# --------------------------------------------------------------------------- activations


def prompt_ids(tok, prompt: str) -> list[int]:
    return tok(format_prompt(tok, prompt, enable_thinking=True), add_special_tokens=False)["input_ids"]


@torch.no_grad()
def window_means(model, tok, row: dict, windows: list[tuple[int, int]], device: str) -> dict[int, np.ndarray]:
    """Residual-stream mean over each generated-token window, every layer.

    Uses the exact generated token ids (no re-tokenization). Returns
    {layer: array(n_windows, d)}.
    """
    p = prompt_ids(tok, row["prompt"])
    end = max(e for _, e in windows)
    ids = torch.tensor([p + row["token_ids"][:end]], device=device)
    layers = get_layers(model)
    out: dict[int, list] = {i: [] for i in range(len(layers))}
    hooks = []

    def mk(i):
        def hook(_m, _inp, o):
            h = (o[0] if isinstance(o, (tuple, list)) else o)[0]
            for s, e in windows:
                out[i].append(h[len(p) + s : len(p) + e].float().mean(0).cpu().numpy())

        return hook

    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(mk(i)))
    try:
        model(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return {i: np.stack(v) for i, v in out.items()}


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC: P(score_pos > score_neg)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    from .stats import rankdata

    r = rankdata(allv)
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def estimate_directions(model, tok, rows: list[dict], args, device: str, out_dir: Path) -> dict:
    trajs = [Trajectory(**r["traj"]) for r in rows]
    wins = matched_windows(trajs, [len(r["token_ids"]) for r in rows], window=args.window)
    if not wins:
        raise RuntimeError(
            "No verbatim-loop rollouts in the direction split; raise --dir-max-new or --n-dir."
        )
    by_row: dict[int, list[int]] = {}
    for wi, w in enumerate(wins):
        by_row.setdefault(w["row"], []).append(wi)
    feats: dict[int, dict[int, np.ndarray]] = {}  # window idx -> layer -> vec
    for ri, widx in by_row.items():
        means = window_means(model, tok, rows[ri], [(wins[w]["start"], wins[w]["end"]) for w in widx], device)
        for j, w in enumerate(widx):
            feats[w] = {L: means[L][j] for L in means}
        _sync_empty(device)

    n_layers = len(get_layers(model))
    pairs = sorted({w["pair"] for w in wins})
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(pairs)
    half_a, half_b = set(perm[: len(perm) // 2]), set(perm[len(perm) // 2 :])
    dirs, loc = {}, []
    for L in range(n_layers):
        loop = np.stack([feats[i][L] for i, w in enumerate(wins) if w["label"] == "loop"])
        ctrl = np.stack([feats[i][L] for i, w in enumerate(wins) if w["label"] == "control"])
        diff = loop.mean(0) - ctrl.mean(0)
        u = unit(diff)
        dirs[L] = u
        # Held-out probe AUROC: direction from half A, scored on half B (and vice versa).
        aucs = []
        for tr, te in ((half_a, half_b), (half_b, half_a)):
            if not tr or not te:
                continue
            lt = [feats[i][L] for i, w in enumerate(wins) if w["pair"] in tr and w["label"] == "loop"]
            ct = [feats[i][L] for i, w in enumerate(wins) if w["pair"] in tr and w["label"] == "control"]
            ut = unit(np.mean(lt, 0) - np.mean(ct, 0))
            pe = np.array([feats[i][L] @ ut for i, w in enumerate(wins) if w["pair"] in te and w["label"] == "loop"])
            ne = np.array([feats[i][L] @ ut for i, w in enumerate(wins) if w["pair"] in te and w["label"] == "control"])
            aucs.append(auroc(pe, ne))
        W = get_down_proj(get_layers(model)[L]).weight.detach().float().cpu().numpy()
        s = W.T @ u
        pos = np.maximum(s, 0)
        pooled_sd = float(np.sqrt(0.5 * ((loop @ u).var() + (ctrl @ u).var())) + 1e-12)
        loc.append(
            {
                "layer": L,
                "gap": float(np.linalg.norm(diff)),
                "gap_rel": float(np.linalg.norm(diff) / (np.linalg.norm(ctrl.mean(0)) + 1e-12)),
                "dprime": float((loop @ u).mean() - (ctrl @ u).mean()) / pooled_sd,
                "probe_auroc_heldout": float(np.nanmean(aucs)) if aucs else None,
                "pos_mass": float(pos.sum()),
                "topk_mass": float(np.sort(pos)[-args.k :].sum()),
                "max_s": float(s.max()),
            }
        )
    np.savez(out_dir / "directions.npz", **{f"u_layer_{L}": dirs[L] for L in dirs})
    meta = {
        "n_rows": len(rows),
        "labels": {lb: sum(t.label == lb for t in trajs) for lb in (FINISHED, LOOP, "truncated_progress")},
        "n_pairs": len(pairs),
        "n_self_controls": sum(
            1 for a, b in zip(wins[::2], wins[1::2]) if a["row"] == b["row"]
        ),  # pairs that fell back to the same row's pre-onset window
        "window": args.window,
        "layers": loc,
    }
    (out_dir / "localization.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"dirs": dirs, "loc": meta}


# --------------------------------------------------------------------------- NLL


@torch.no_grad()
def completion_nll(model, tok, refs: list[dict], device: str, max_tokens: int) -> dict:
    """Mean per-token NLL of reference completions (prompt masked)."""
    tot, cnt, per = 0.0, 0, []
    for r in refs:
        p = prompt_ids(tok, r["prompt"])
        c = r["token_ids"][:max_tokens]
        ids = torch.tensor([p + c], device=device)
        logits = model(input_ids=ids, use_cache=False).logits[0, len(p) - 1 : -1].float()
        nll = torch.nn.functional.cross_entropy(logits, ids[0, len(p) :], reduction="sum").item()
        tot += nll
        cnt += len(c)
        per.append(nll / max(len(c), 1))
        _sync_empty(device)
    return {"mean_nll": tot / max(cnt, 1), "per_ref": per, "n_refs": len(refs), "n_tokens": cnt}


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=None, help="default loop_edit/results/study/<model>")
    ap.add_argument("--phase", default="all", choices=["directions", "base", "sweep", "all"])
    ap.add_argument("--n-dir", type=int, default=24)
    ap.add_argument("--n-eval", type=int, default=32)
    ap.add_argument("--dir-max-new", type=int, default=4096)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--tau", type=float, default=0.75)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--layers", default="all", help="'all' or comma list")
    ap.add_argument("--controls", default="rand_dir,rand_cols,neg")
    ap.add_argument("--n-ctrl-seeds", type=int, default=2)
    ap.add_argument("--strength-layers", default="")
    ap.add_argument("--strength-alphas", default="2,4,8,16")
    ap.add_argument("--n-nll-refs", type=int, default=8)
    ap.add_argument("--nll-max-tokens", type=int, default=1024)
    ap.add_argument("--nll-only", action="store_true", help="skip generation in sweep (fast first pass)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--split-seed", type=int, default=7)
    args = ap.parse_args()

    device = resolve_device(args.device)
    out = args.out or ROOT / "results" / "study" / slug(args.model)
    (out / "conditions").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    # Splits are fixed per study dir; GSM8K-only eval so correctness is gradable.
    split_dir = out / "splits"
    if not (split_dir / "eval.jsonl").exists():
        sp = build_splits(n_diagnose=args.n_dir, n_sweep=0, n_smoke=args.n_eval, seed=args.split_seed)
        save_jsonl(split_dir / "dir.jsonl", sp["diagnose"])
        save_jsonl(split_dir / "eval.jsonl", sp["smoke"])
    dir_set, eval_set = load_jsonl(split_dir / "dir.jsonl"), load_jsonl(split_dir / "eval.jsonl")
    assert not ({r["id"] for r in dir_set} & {r["id"] for r in eval_set}), "split leak"

    print(f"Loading {args.model} on {device}", flush=True)
    model, tok = load_model_and_tokenizer(args.model, device=device)
    n_layers = len(get_layers(model))

    if args.phase in ("directions", "all") or not (out / "directions.npz").exists():
        print("=== directions ===", flush=True)
        dir_rows = generate_rows(model, tok, dir_set, out / "dir_base.jsonl", args, device, "dir")
        estimate_directions(model, tok, dir_rows, args, device, out)
    if args.phase == "directions":
        return
    d = np.load(out / "directions.npz")
    dirs = {int(k.split("_")[-1]): d[k] for k in d.files}

    print("=== base eval ===", flush=True)
    base_rows = generate_rows(model, tok, eval_set, out / "eval_base.jsonl", args, device, "base") if not args.nll_only else []
    ref_path = out / "nll_refs.jsonl"
    if not ref_path.exists():
        pool = load_jsonl(out / "dir_base.jsonl") + base_rows
        refs = [r for r in pool if r["traj"]["label"] == FINISHED and r.get("correct")]
        refs += [r for r in pool if r["traj"]["label"] != LOOP and r not in refs]  # pad with non-loop text
        save_jsonl(ref_path, [{k: r[k] for k in ("id", "prompt", "token_ids")} for r in refs[: args.n_nll_refs]])
    refs = load_jsonl(ref_path)
    base_nll_path = out / "nll_base.json"
    if not base_nll_path.exists():
        base_nll_path.write_text(json.dumps(completion_nll(model, tok, refs, device, args.nll_max_tokens)))
    if args.phase == "base":
        return

    layers = list(range(n_layers)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    conds = build_conditions(
        layers, args.alpha, args.k,
        controls=[c for c in args.controls.split(",") if c],
        n_ctrl_seeds=args.n_ctrl_seeds,
        strength_layers=[int(x) for x in args.strength_layers.split(",") if x],
        strength_alphas=[float(x) for x in args.strength_alphas.split(",") if x],
    )
    print(f"=== sweep: {len(conds)} conditions ===", flush=True)
    W_cache: dict[int, np.ndarray] = {}
    for ci, cond in enumerate(conds):
        rec_path = out / "conditions" / f"{cond.tag}.json"
        rec = json.loads(rec_path.read_text()) if rec_path.exists() else None
        need_gen = not args.nll_only and (rec is None or rec.get("n_generated", 0) < len(eval_set))
        if rec is not None and not need_gen:
            continue
        print(f"--- [{ci+1}/{len(conds)}] {cond.tag}", flush=True)
        edits = []
        for L in cond.layers:
            if L not in W_cache:
                W_cache[L] = get_down_proj(get_layers(model)[L]).weight.detach().float().cpu().numpy()
            edits.append(layer_edit(cond, L, W_cache[L], dirs[L]))
        backups = apply_edit_to_model(model, edits)
        # Realized ||ΔW||_F after the cast to the model dtype (bf16 can round small deltas away).
        for e in edits:
            W_now = get_down_proj(get_layers(model)[e["layer"]]).weight.detach().float().cpu()
            W_old = backups[f"layers.{e['layer']}.mlp.down_proj.weight"].float()
            e["meta"]["realized_fro_norm"] = float(torch.linalg.norm(W_now - W_old))
        try:
            nll = rec["nll"] if rec else completion_nll(model, tok, refs, device, args.nll_max_tokens)
            rec = {
                "condition": cond.to_dict(),
                "edits": [{"layer": e["layer"], "alpha": e["alpha"], **e["meta"]} for e in edits],
                "nll": {k: v for k, v in nll.items()},
                "n_generated": 0,
            }
            rec_path.write_text(json.dumps(rec, indent=2))
            if not args.nll_only:
                rows = generate_rows(model, tok, eval_set, out / "conditions" / f"{cond.tag}.jsonl", args, device, cond.tag)
                rec["n_generated"] = len(rows)
                rec_path.write_text(json.dumps(rec, indent=2))
        finally:
            restore_model(model, backups)
    print("done. analyze with: python -m loop_edit.study.analyze --study-dir", out, flush=True)


if __name__ == "__main__":
    main()
