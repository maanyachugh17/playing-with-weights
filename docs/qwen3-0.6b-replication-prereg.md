# Replication on Qwen3-0.6B: does the loop-edit result transfer to a second model?

Written and committed BEFORE any Qwen3-0.6B generation is run. Companion to
`docs/dose-response-confirmatory-prereg.md` (same protocol, different model).

**Questions.**
Q1. Does a diff-of-means (late − early) direction `u` derived from this model's own rollouts reduce
repetition at any layer set under a 512-token cap (the claim our Qwen3.5-0.8B result rejects)?
Q2. Does editing the top-gap layers harm, and is that harm distinguishable from a random direction on the
same columns (the claim the pilot could not separate)?

**Model and setup.** `Qwen/Qwen3-0.6B`, CPU, thinking on, max-new 512, no early stop, k=64 columns per
layer, `down_proj`. Same prompt files as the 0.8B work (`split_diagnose.jsonl` for diagnosis,
`split_sweep24.jsonl` for evaluation; disjoint). Nothing from the 0.8B directions or frozen edit is
reused: `u`, localization and layer choice are re-derived from this model's own diagnose generations.
Code stays model-agnostic via `--model`; any code change needed to write outputs to
`loop_edit/results/qwen3_0p6b/` is made and committed before generating, and listed in the write-up.

**Gate (checked first, on the unedited model, 24 sweep prompts, seed 100).** The replication is only
informative if the repetition metric can vary. Proceed only if base early-repeat rate is ≥ 0.30 AND
base mean log1p(max 8-gram) leaves room (hit-cap < 1.00 or max 8-gram ≥ 4 on ≥ 25% of prompts).
If the gate fails we stop, report that Qwen3-0.6B does not loop at this budget in our protocol, and do
not run edits.

**Layer sets (fixed rule, not chosen by outcome).** Rank layers by localization strength on the diagnose
split. Layer sets: top-2 layers (`G`), next-2 layers (`N`), and the 2 layers at the middle of the stack
(`M`). The 0.8B analogues were 23/22, 21/20 and an earlier pair; we state the rule, not the indices, because
the layer count differs.

**Sweep arms.** Base; `u` at `G`, `N`, `M` with α=8; for `G` additionally α=4. Random arms: random unit
direction on the same columns and scale term (as in the 0.8B protocol) at `G`, α∈{4,8}, with a fresh random
seed per replicate. Three replicates: sampling seeds 100/1100/2100, random seeds 7/8/9. 24 prompts each.

**Primary metric:** log1p(max 8-gram count). Secondary: early-repeat rate, first-repeat index, hit-cap.
Boxed rate and correctness are not used (not observable at 512 tokens; paper §4.4).

**Primary contrasts (Holm over the four).**
- P1: `u` at `G` α=8 vs base (does it harm?).
- P2: `u` at `G` α=8 vs random at `G` α=8 (is any harm specific to `u`?).
- P3: best of `u` at {`G`,`N`,`M`} α=8 by score on replicate seed 100 only, re-evaluated against base on
  seeds 1100/2100 (selection and evaluation separated, to avoid a winner's curse).
- P4: `u` at `G` α=4 vs random at `G` α=4.
Estimator as in the 0.8B confirmatory prereg: per prompt mean over replicates, paired by prompt, 10,000-
resample bootstrap over prompts, sign-flip permutation p, Holm.

**Decision rules (fixed in advance).**
- "Improvement": a Holm-significant decrease in loop severity vs base (P3). Otherwise we report no
  improvement and exclude gains larger than the CI bound.
- "Specific harm": P2 Holm p < 0.05 with CI excluding 0. Otherwise: "not distinguishable from a random
  direction at this n"; equivalence is claimed only if the CI lies inside ±0.5 log1p units.
- "Replicates the 0.8B result" means: no improvement AND harm at `G` that is not shown to be specific.
  Any other outcome is reported as a divergence, not explained away.

**Limits stated now.** One more model of a similar family and size; 24 prompts, 3 replicates, 3 random
draws; 512-token cap; repetition metric only; no claim about long-budget accuracy or the published Astra
edit. Qwen3-0.6B may not loop enough to test (gate above).

**Deviations.** Any change to the above after generation starts is listed in the write-up with the reason.

---
## Addendum 1 (committed after diagnose, BEFORE any edited generation)

Gate passed on the unedited model (`loop_edit/results/qwen3_0p6b/gate_report.json`: early-repeat 0.625,
hit-cap 1.00, 37.5% of prompts with max 8-gram ≥ 4, mean log1p max-8-gram 1.39). Diagnose on the 20
shared diagnose prompts (640 tokens, early stop during diagnose as in the 0.8B protocol; hit-cap 0.45,
early-repeat 0.65, 8 contrast generations) gave the combined localization ranking
27, 25, 24, 22, 26, 23, 21, 19 (`localization.json`; 28 layers, indices 0–27). Applying the fixed rule:

- `G` (top-2 combined) = {27, 25};  `N` (next-2) = {24, 22};  `M` (middle of the 28-layer stack) = {13, 14}.

`G` is not an adjacent pair (unlike 23/22 in the 0.8B work); this is what the rule yields and we do not
adjust it. All arms are run for all three replicates (7 arms × 24 prompts × 3 seeds = 504 generations):
base; `u` at G α=4, G α=8, N α=8, M α=8; random at G α=4, G α=8. P3's selection uses replicate seed 100 only,
as specified above.
