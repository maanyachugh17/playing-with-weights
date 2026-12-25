#!/usr/bin/env python3
"""Grow the held-out sweep set, keeping the original rows and staying disjoint
from the diagnose and smoke splits."""

from __future__ import annotations

import argparse

from .data import load_gsm8k_train, load_jsonl, load_math_train, save_jsonl
from .sweep_layers import RESULTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default="split_sweep24.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    old = load_jsonl(RESULTS / "split_sweep.jsonl")
    banned = {r["id"] for name in ("diagnose", "smoke") for r in load_jsonl(RESULTS / f"split_{name}.jsonl")}
    rows = list(old)
    have = {r["id"] for r in rows}
    need = args.n - len(rows)
    # Alternate GSM8K / MATH like build_splits does; fresh shuffle seeds.
    gsm = [r for r in load_gsm8k_train(limit=400, seed=args.seed + 11) if r["id"] not in banned | have]
    math = [r for r in load_math_train(limit=400, seed=args.seed + 12) if r["id"] not in banned | have]
    add = []
    for i in range(need):
        pool = gsm if i % 2 == 0 else math
        add.append(pool.pop(0))
    rows += add
    assert len({r["id"] for r in rows}) == len(rows) == args.n
    assert not ({r["id"] for r in rows} & banned)
    save_jsonl(RESULTS / args.out, rows)
    print(f"wrote {len(rows)} rows ({len(old)} original + {len(add)} new) to {RESULTS / args.out}")


if __name__ == "__main__":
    main()
