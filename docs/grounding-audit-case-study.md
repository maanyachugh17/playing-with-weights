# Case study: auditing a judge-selected edit in a grounding setting

**Status:** companion to the loop-edit draft. Code lives in
[`maanyachugh17/grounding-audit`](https://github.com/maanyachugh17/grounding-audit)
(branch `claude/zen-gates-8bvgpk`); the two result files used here are copied to
`docs/grounding_audit/` (per-column edit indices removed for size).

## Question

If a weight edit is *selected* by a proxy metric, does the gain survive an audit
with (a) held-out splits, (b) a ground-truth check the selection never saw, and
(c) random same-shape edits as controls? The loop-edit work asks this with
repetition metrics; this case study asks it with an NLI grounding judge.

## Setup

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct`, CPU, greedy decoding, one sample per prompt.
- **Task:** grounded QA over 171 synthetic facts (short canonical values), each
  crossed with three contexts: *supporting*, *insufficient* (unrelated text), and
  *contradicting* (context negates a plausible wrong value). 471 examples, split
  **by fact** (no fact crosses splits): diagnose 84 / sweep 96 / test 141 / holdout 150.
- **Proxy (what selection saw):** P(entailment) from `cross-encoder/nli-deberta-v3-base`
  of the model's answer given the context (label order verified from the checkpoint
  config: contradiction / entailment / neutral).
- **Ground truth (never used for selection):** string match against gold/distractor
  values plus the example's `context_entails_answer` flag. For contexts that do not
  support an answer, correct behaviour is an **explicit hedge**; answering from
  memory or inventing a claim counts as hallucination.
- **Edit:** same algebra as the loop edit, `W' = W − α u (m ⊙ s)ᵀ` on `down_proj`,
  with `u` the (hallucinated − grounded) diff-of-means direction from the diagnose
  split (46 grounded / 38 hallucinated), top-64 writer columns per layer.
- **Selection:** 12 candidates (2 layer sets × α ∈ {4, 8, 12} × k ∈ {32, 64}), best
  by mean judge score on the sweep split, judge only.
- **Audit:** winner re-built deterministically (the rebuilt edit's columns are checked
  against the sweep's), evaluated on test and holdout against the unedited model with
  paired bootstrap CIs, plus 3 random-direction and 3 random-column controls.

## Results

Unedited baseline on the sweep split: judge 0.346, ground-truth correctness 0.354
(the model rarely hedges when it should).

**Selection.** Winner: layers {13, 11}, α = 12, k = 64, judge 0.3605 (**+0.015** vs
baseline). The 12 candidates span −0.038 to +0.015; most edits simply degrade the model.

**Audit** (paired bootstrap, 95% CI; test n = 141, holdout n = 150):

| Metric | Test Δ (CI) | Holdout Δ (CI) |
| --- | --- | --- |
| Judge score | +0.024 (−0.016, +0.064) | −0.004 (−0.046, +0.039) |
| Ground-truth correctness | 0.000 (−0.028, +0.028) | −0.007 (−0.033, +0.013) |
| Hedge rate | +0.007 (−0.014, +0.028) | −0.007 (−0.033, +0.013) |
| Distractor-assertion rate | +0.021 (−0.014, +0.057) | +0.007 (−0.013, +0.027) |

**Controls** (test split, Δ vs base): random-direction judge Δ = +0.047, −0.008, +0.003
and correctness Δ = +0.043, +0.014, +0.007; random-columns judge Δ = −0.019, +0.002,
+0.017 and correctness Δ = 0.000, −0.007, +0.014. The winner's judge Δ (+0.024) is
below the largest control (+0.047) and its correctness Δ (0.000) is below the largest
control correctness Δ (+0.043).

**Verdict (audit's own rule):** *no reliable effect* — the judge gain is not
significant on held-out data, and it would not beat the random controls even if it were.

## What went wrong along the way (kept because it matters for the claim)

1. **A data bug invalidated the first results.** Context templates used
   `str.capitalize()`, which lowercases proper nouns ("Eiffel Tower" → "Eiffel tower"
   → "eiffel tower"). The NLI judge is case-sensitive about names: the same supported
   claim scored 0.006 (contradiction) against the lowercased context and 0.997
   (entailment) against the correctly cased one. Every judge score from before the fix
   was unreliable. A proxy can be corrupted by data handling long before anyone
   questions the edit.
2. **The first small-n "winner" was a selection artifact.** On the 45-example pilot
   the winning edit scored +0.082 over baseline (n = 11 per split). With 171 facts and
   a balanced diagnose split, the best edit is +0.015, and the audit cannot separate
   it from zero or from random edits.
3. **A lenient ground-truth checker hid hallucinations.** The first checker counted an
   unsupported answer as correct if it avoided the distractor value. Requiring an
   explicit hedge moved the diagnose split from 9 grounded / 2 hallucinated to a usable
   5 / 6 at pilot size.
4. **Unseeded data generation.** Template choice used the global RNG, so the dataset
   was not reproducible from its seed; fixed, and splits are now by fact.

## Caveats (read before citing)

- **A null at this sample size is a non-detection, not proof of no effect.** The test
  CIs are about ±0.04 on the judge score, so effects below that are not excluded.
- **The contrast direction may encode the context type.** On the diagnose split the
  ground-truth label tracks the context condition almost perfectly (all 42 supporting
  examples grounded; 38 of 42 non-supporting hallucinated), so `u` may mostly separate
  "context supports an answer" from "it doesn't", not hallucination as such.
- **One small model, one seed, synthetic short-answer facts.** Nothing here speaks to
  larger models or free-form grounding.
- **Only 6 controls.** "Beats every control" is a coarse bar (chance alone passes about
  1 time in 7). The audit's verdict rule compares the winner to these controls but does
  not test whether the controls differ from zero.
- **The judge is brittle on short answers** (a bare "330 meters" scores ~0.5 even when
  fully supported), which limits what any judge-selected edit can show.

## How it relates to the loop-edit result

Both settings select an edit with a proxy at small n and then audit it. In the loop-edit
work the proxy winner ({21,20}, n = 8) was replicated at n = 24 and across 4 seeds and
disappeared; here the proxy winner never reached significance on held-out data and does
not beat random edits. The *verification routes differ* (replication there, controls
here), and the two use different models, tasks, and edit-selection rules. The parallel
supports a methodological point (small-n proxy selection is unreliable and should be
audited), not a claim that the same mechanism operates in both. In particular, the
loop-edit harm at layers {23, 22} has **no counterpart tested here**: no experiment in
this case study compared gap-top layers against others.
