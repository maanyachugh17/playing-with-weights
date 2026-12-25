# Phase 1 study: when localization fails

Working title: **When Localization Fails: Investigating the Disconnect Between Activation Signals and Weight Interventions in Reasoning Language Models.**

The paper does not need a working loop-removal edit. The claim to test is narrower:
*the activation signals commonly used to choose where to edit (residual gap, probe
separability, writer mass) do not predict which edits reduce loops, once you control
for edit magnitude, direction choice, and reasoning damage.* If that holds, the
contribution is showing it carefully and finding what *does* predict effectiveness.

Deletion tuning (Phase 2) is paused until this is settled.

## What already looks wrong with the earlier result

From `loop_edit/results/study_reanalysis_smoke_gpu/report.md` (the existing Arc XPU
smoke, Qwen3.5-0.8B, max-new 4096, n=25, frozen L21+L20 edit; no new compute):

1. **The legacy loop metric cannot discriminate.** `early_repeat_rate` = 1.00 for
   base *and* edited, because thinking traces naturally repeat 8-grams ("Let's check
   the wording again."). Labelling by terminal state instead gives base 14 verbatim
   loops / 10 truncated-but-progressing / 1 finished.
2. **The edit's effect is not established either way.** Paired Δ verbatim-loop rate
   = +0.16, 95% CI [−0.12, +0.44], McNemar p = 0.42, and the sign flips across loop
   thresholds τ ∈ [0.6, 0.9]. n=25 is too small to claim help *or* harm.
3. **The direction estimate mixes up position with loop state.** The direction came
   from the first 64 vs last 64 tokens of a trace. But at the same token positions,
   traces that never loop *also* become more repetitive (repeat fraction 0.10 at
   token 256 → 0.54 at 3584). Part of "late − early" is "deep into a long trace",
   not "in a loop".
4. **`boxed_rate` mostly counts the model quoting the prompt.** 8 of the 10 "boxed"
   base outputs are an empty `\boxed{}`, the model echoing the instruction "put your
   final answer within \boxed{}" while thinking. The old sweep score gave
   `boxed_rate` weight 1.5, so it partly rewarded instruction-echoes. The legacy
   `math_verify_rate` is also conditional on having a box (2/10 = 0.20). Accuracy over
   all problems is base 2/25 vs edited 1/25. (The Arc report's `math_verify_rate = 0.0`
   does not reproduce here, where the same rows grade 0.20 with math-verify
   installed. The cause is unknown and may be environment-specific. The new grader
   agrees with the legacy one on every row.)

## Mapping the six next steps to code

| # | Step | Where |
| --- | --- | --- |
| 1 | Systematic sweep: every layer, single-layer edits, identical α, k, seeds, prompts, budget | `run_study.py` (`--layers all`), `conditions.build_conditions` |
| 2 | Do localization scores predict intervention outcomes? | `analyze.py` Q2: Spearman (bootstrap CI) between each per-layer signal (`gap`, `gap_rel`, `dprime`, held-out `probe_auroc`, `pos_mass`, `topk_mass`, `max_s`) and each outcome; rank of each signal's top layer among layers |
| 3 | Controls | `conditions.py`: `rand_dir` (random direction orthogonal to u, top writers for it), `rand_cols` (true u, random k columns), both **norm-matched** so ‖ΔW‖_F equals the targeted edit's; `neg` (−α, sign flip); strength curves over α. `analyze.py` Q3: specificity = targeted − control effect, and the targeted effect's position in the pooled control distribution |
| 4 | Better loop detection; position-matched comparison | `loopmetrics.py`: per-position 8-gram repeat profile, terminal states (finished / verbatim_loop / truncated_progress), loop onset; `position_matched`; directions are estimated from `matched_windows` (loop window vs. a non-looping window **at the same absolute token position**) instead of early-vs-late |
| 5 | Replicate across models | `run_study.py --model …`; any HF causal LM exposing `model.layers[i].mlp.down_proj` |
| 6 | Reasoning preservation | Per condition: teacher-forced NLL of reference traces from the base model (finished-and-correct first; cheap, runs for every condition), paired Δ accuracy (`grading.py`), and Δ finish rate, reported next to every loop effect |

Supporting: `stats.py` (paired bootstrap, exact McNemar, Spearman with ties),
`reanalyze.py` (re-score any existing paired base/edited jsonl), `tests/test_study.py`.

## Protocol

- **Splits** are fixed per study dir (`splits/dir.jsonl` for direction estimation,
  `splits/eval.jsonl` for outcomes; GSM8K-only eval so it is gradable; disjoint, checked).
- **Paired design.** Every condition generates the same eval problems with the same
  per-problem seed as base. All effects are paired differences.
- **No early stop** during evaluation; terminal state comes from the full trace.
- **Primary outcome:** Δ verbatim-loop rate. **Co-primary guardrail:** ΔNLL on reference
  traces. Secondary: Δ finish rate, Δ accuracy, loop onset.
- **Realized edit norm** is logged after the cast to model dtype, so a null result
  can't secretly be a bf16 no-op.

### Decision rules, fixed before running

- *Localization predicts outcome* if, for some signal, Spearman ρ with targeted
  Δloop is ≤ −0.5 with a CI excluding 0 **and** the effect survives the controls
  (specificity CI excludes 0).
- *Localization fails* if no signal reaches that bar while some layers do show
  specific effects (oracle layer beats the controls), or if targeted effects sit
  inside the norm-matched control distribution (|z| < 2).
- An edit only "reduces loops" if ΔNLL is within the spread of the `rand_dir`
  controls' ΔNLL at the same norm. Otherwise it is breaking the model, not fixing loops.

## Running

```bash
pip install torch transformers datasets accelerate math-verify pytest
python -m pytest tests
```

Stage A, a cheap first pass over every condition (NLL only, no generation):

```bash
python -m loop_edit.study.run_study --model Qwen/Qwen3.5-0.8B --nll-only \
  --n-dir 24 --dir-max-new 4096 --alpha 8 --k 64 \
  --controls rand_dir,rand_cols,neg --n-ctrl-seeds 2
```

Stage B, full generation sweep (resumable; kill and re-run freely):

```bash
python -m loop_edit.study.run_study --model Qwen/Qwen3.5-0.8B \
  --n-dir 24 --n-eval 32 --max-new 2048 --alpha 8 --k 64 \
  --controls rand_dir,neg --n-ctrl-seeds 1 \
  --strength-layers 20,21,23 --strength-alphas 2,4,8,16
python -m loop_edit.study.analyze --study-dir loop_edit/results/study/Qwen__Qwen3.5-0.8B
```

Replication (step 5), the same commands with:

- `--model Qwen/Qwen3-0.6B`
- `--model Qwen/Qwen3-1.7B`
- `--model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`

### Budget

Generation cost ≈ #conditions × n_eval × max_new tokens. Stage B on a 24-layer model is
24 × (targeted + neg + rand_dir) + 12 strength conditions = 84 conditions × 32 × 2048 ≈ 5.5M
tokens. That is days at batch-1 HF `generate` speeds. Ways to cut it, in order:

1. Run Stage A first, then generate only for layers whose ΔNLL is not catastrophic.
2. `--max-new 1536` (loops mostly have their onset before ~2.3k tokens at 4096; check
   with `reanalyze` at your budget first).
3. Batched generation. Not implemented yet; the biggest remaining engineering lever.

Re-score any earlier paired run without a model:

```bash
python -m loop_edit.study.reanalyze --base <base.jsonl> --cond <edited.jsonl> \
  --max-new 4096 --out <dir>
```
