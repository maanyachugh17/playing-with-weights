# Confirmatory dose-response: is the 23/22 harm specific to our direction u?

Written and committed BEFORE any confirmatory generation is run.

**Question.** In the 12-prompt pilot (`loop_edit/results/dose_response/`), a random direction on the same
columns did comparable damage at α=12 (u − rand Δ log1p max-8-gram = +0.70, CI [−0.87, +2.19]), and the
α=4 contrast was borderline (+0.38, CI [+0.05, +0.77], Holm p=0.13). The pilot used ONE random draw, so
"rand" was a single sample of generic damage. This run uses a fresh random direction per replicate.

**Design.** Qwen3.5-0.8B, CPU, max-new 512, k=64, layers {23,22}, directions from
`loop_edit/results/sweep24/directions.npz`. All 24 prompts of `split_sweep24.jsonl`. Three replicates r:
sampling seeds 100 / 1100 / 2100 with random-direction seeds 7 / 8 / 9. Arms per replicate: base,
u α=4, u α=8, rand α=4, rand α=8 (rand = same columns chosen by u, same scale term, random unit direction).
Output: `loop_edit/results/dose_powered/seed<s>/`.

**Primary metric.** log1p(max 8-gram count) per generation.
**Primary contrast (C1).** u − rand at α=8. **Secondary (C2).** u − rand at α=4. Holm over {C1, C2}.
**Estimator.** Mean over replicates within prompt, then paired difference by prompt (24 units);
bootstrap over prompts, 10,000 resamples, 95% CI; sign-flip permutation p over prompts.
Also report u vs base and rand vs base at each α, and the per-replicate random-draw spread.

**Decision rule (fixed in advance).**
- Holm-adjusted C1 p < 0.05 and CI excludes 0 → harm is (partly) specific to u at α=8.
- Otherwise → "not distinguishable from a random direction at this n"; we do not claim equivalence
  unless the CI lies inside ±0.5 log1p units (≈ the u−rand pilot spread at α=4), in which case we say so.
- No metric, prompt, arm or seed changes after generation starts. Deviations are listed in the write-up.

**Limits stated now.** One model, 24 prompts, 3 replicates, 3 random draws, 512-token cap, repetition
metric only; this cannot speak to long-budget accuracy.
