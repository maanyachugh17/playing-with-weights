# Re-analysis: `smoke_edited_gpu.jsonl` vs `smoke_base_gpu.jsonl`

max_new=4096, loop threshold τ=0.75 (8-gram repeat fraction, last 2 windows of 256)

| metric | base | cond | paired diff [95% CI] | McNemar p |
| --- | --- | --- | --- | --- |
| verbatim loop rate | 0.56 | 0.72 | +0.16 [-0.12, 0.44] | 0.424 |
| finished rate | 0.04 | 0.00 | -0.04 [-0.12, 0.00] | 1.000 |
| accuracy | 0.08 | 0.04 | -0.04 [-0.20, 0.08] | 1.000 |
| truncated-but-progressing | 0.40 | 0.28 | | |
| legacy early_repeat_rate | 1.00 | 1.00 | | |
| legacy math_verify_rate | 0.20 | 0.12 | | |
| mean loop onset (tokens) | 2322 | 2837 | | |

## Terminal-state transitions (rows = base, cols = cond)

| base \ cond | finished | truncated_progress | verbatim_loop |
| --- | --- | --- | --- |
| finished | 0 | 0 | 1 |
| truncated_progress | 0 | 2 | 8 |
| verbatim_loop | 0 | 5 | 9 |

## Threshold sensitivity

| τ | base loop | cond loop | diff [95% CI] | p |
| --- | --- | --- | --- | --- |
| 0.6 | 0.76 | 0.72 | -0.04 [-0.28, 0.20] | 1.000 |
| 0.7 | 0.64 | 0.72 | +0.08 [-0.20, 0.36] | 0.774 |
| 0.75 | 0.56 | 0.72 | +0.16 [-0.12, 0.44] | 0.424 |
| 0.8 | 0.56 | 0.64 | +0.08 [-0.20, 0.36] | 0.774 |
| 0.9 | 0.56 | 0.48 | -0.08 [-0.32, 0.16] | 0.754 |

## Position-matched repeat fraction (mean over sequences alive at that token; n in parens)

| group | 256 | 512 | 1024 | 1536 | 2048 | 2560 | 3072 | 3584 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base_eventual_loop | 0.17 (14) | 0.15 (14) | 0.34 (14) | 0.46 (14) | 0.67 (14) | 0.77 (14) | 0.93 (14) | 0.99 (14) |
| base_not_loop | 0.10 (11) | 0.15 (11) | 0.16 (11) | 0.23 (10) | 0.25 (10) | 0.46 (10) | 0.40 (10) | 0.54 (10) |
| base_all | 0.14 (25) | 0.15 (25) | 0.26 (25) | 0.36 (24) | 0.50 (24) | 0.64 (24) | 0.71 (24) | 0.81 (24) |
| cond_all | 0.15 (25) | 0.16 (25) | 0.28 (25) | 0.41 (25) | 0.51 (25) | 0.59 (25) | 0.72 (25) | 0.80 (25) |
