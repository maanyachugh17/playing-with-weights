# Boxed-rate reanalysis of the frozen loop edit

**Scope.** Re-scores the committed per-example XPU smoke generations (Qwen3.5-0.8B, frozen edit L21-20, α=8, k=64, `max-new=4096`, n=25 GSM8K prompts, base vs edited on identical prompts) with paired statistics. No model was run. Reproduce with `python -m loop_edit.reanalyze_boxed` → `loop_edit/results/boxed_reanalysis.json`. The resulting paper changes are listed at the end (§6).

## 1. Headline: the boxed-rate difference is not distinguishable from zero

| | Base | Edited |
| --- | ---: | ---: |
| `has_boxed` (paper's metric) | 10/25 = 0.40 (Wilson 95%: 0.23–0.59) | 8/25 = 0.32 (0.17–0.52) |

Paired contingency: both 8, base-only 2, edit-only 0, neither 15. Exact McNemar **p = 0.50**; paired-bootstrap Δ(edited − base) = **−0.08, 95% CI [−0.20, 0.00]**. Both arms' intervals overlap almost entirely. The direction is *against* the edit, but two discordant problems cannot support any claim in either direction.

CPU smoke (max-new 1024, 0.20 → 0.24, 5/25 vs 6/25): only aggregates are committed, so no paired test is possible. Wilson intervals (0.09–0.39 vs 0.11–0.43) overlap almost entirely, so the "boxed rate improved" reading of the CPU table is equally unsupported.

## 2. The metric itself is the bigger problem

`has_boxed` is a regex (`\boxed\s*{`) over the **entire** generation, and 24/25 base and 25/25 edited generations hit the 4096 cap while still in the reasoning trace.

| Count (of 25) | Base | Edited |
| --- | ---: | ---: |
| `has_boxed` (regex anywhere) | 10 | 8 |
| …of which the box is **empty** (`\boxed{}` — the model discussing the answer format) | 8 | 7 |
| non-empty `\boxed{…}` | **2** | **1** |
| generation finished before the cap | 1 | 0 |
| last boxed answer equals gold | 2 | 1 |

So ~80–90% of "boxed" hits are the model writing the literal string `\boxed{}` in its reasoning, not answering. The boxed rate measures *how often the reasoning trace mentions the answer format*, which is not a loop-closure or answer-production metric. On the two metrics that do track answers, the paired differences are even smaller (non-empty boxed / correct: 2 vs 1, McNemar p = 1.0, Δ CI [−0.16, +0.08]).

The only genuinely completed generation is a **base** one (`gsm8k-34`, 1562 tokens, closed `</think>`, correct `5250`). The code's `finished_clean` still scores it 0 because it also trips the 8-gram early-repeat flag, so `finished_clean_rate` is 0.0 in both arms. The edited model completed nothing before the cap (hit-cap 1.00 vs 0.96; Δ = +0.04, CI [0.00, 0.12]).

## 3. Grader inconsistency in the committed GPU report (needs your attention)

`smoke_report_gpu.json` and paper §5.4 report **math-verify = 0.00** for both arms (10 and 8 graded). Re-grading the *committed generations* with the repo's own `summarize_rows` (math-verify 0.9.0) gives **0.20 (2/10) base and 0.125 (1/8) edited**, and a plain normalised string comparison gives the same 2 and 1 (`gsm8k-291`, `gsm8k-34` base; `gsm8k-14` edited). The number graded (10 / 8) matches, so only the verification step differs. The Linux CPU report shows math-verify working (1/6), so the Windows/XPU run most likely had a math-verify behaviour difference. I could not confirm the cause. Until it is resolved, the "0.00 (10 graded)" row in §5.4 should not be treated as a measurement. The direction of the correction is not in the edit's favor (base 2, edited 1).

## 4. Other metrics, paired (n=25)

| Metric | Base | Edited | Δ, paired-bootstrap 95% CI |
| --- | ---: | ---: | --- |
| first-repeat token index | 347.3 | 378.2 | +30.9 [−64, +124] |
| max 8-gram count | 35.9 | 41.0 | +5.1 [−6.9, +17.3] |
| hit-cap rate | 0.96 | 1.00 | +0.04 [0.00, +0.12] |

None excludes zero. The "later first-repeat" movement the paper calls the only favorable signal at 4096 is also within noise.

## 5. Power

If the true boxed-rate gap equalled the observed 0.40 → 0.32 (Cohen's h = 0.167): unpaired needs **≈282 problems per arm**; a paired McNemar design at the observed 8% discordance needs **≈96 pairs**. At n=25 per arm, an unpaired comparison from a 0.40 baseline can only detect an absolute drop of about **0.25**. The observed gap is itself one noisy draw, so these are "if it were real" figures, not a verdict. Because `has_boxed` is dominated by format-mention noise (§2), more samples of this metric would mostly buy a more precise estimate of the wrong quantity.

## 6. Paper changes (applied in `weight-editing-paper.md`)

1. Replace boxed rate as a headline metric with **non-empty boxed answer** and **completed-before-cap** rate, or report boxed rate only alongside its empty-box fraction.
2. Report paired CIs / exact McNemar for every base-vs-edited comparison; drop language implying improvement on boxed rate (CPU 0.20 → 0.24) or first-repeat.
3. Fix or re-run grading for the GPU smoke table before quoting math-verify (§3), and state that the one completed-and-correct generation belongs to base.
4. Report completion separately (done in §5.4/§5.4.1). `finished_clean` itself was **not** changed in `metrics.py`, so existing reports stay comparable; it still zeroes a completed, boxed generation that also trips the 8-gram flag.
5. Keep the existing honest framing ("null/negative at the longer horizon"); this analysis supports it and shows the CPU "beats base" result is not distinguishable from noise on boxed rate either.

## Caveats

- n=25, single seed, one edit; this is a re-scoring of existing data, not new evidence about the edit.
- The grader discrepancy (§3) is an observation about committed files; the cause is unverified.
- Power figures assume the observed effect is the true effect.
- A separate session's n=24 / 4-seed sweep (branch `claude/trusting-bardeen-zkhboo`) independently found the same empty-`\boxed{}` problem and changed `has_boxed` in `metrics.py` (v2: non-empty box after `</think>`). This note and `reanalyze_boxed.py` analyse the committed **legacy (v1)** rows and were not recomputed under v2; its multi-seed results were not used here.
