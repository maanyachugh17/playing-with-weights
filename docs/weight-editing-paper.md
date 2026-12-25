# Own Findings on Weight Editing: Thinking-Loop Closure and Deletion Tuning

**Draft — Project “playing with weights”**  
**Models:** `Qwen/Qwen3.5-0.8B` (loop edit), `Qwen/Qwen2.5-0.5B` (deletion tuning)  
**Code:** `github.com/maanyachugh17/playing-with-weights`  
**Principle:** Discover and measure *our* edits. Published checkpoints are comparison-only after freeze.

---

## Abstract

Small reasoning models often fail by repeating text until they hit a token limit. Prior work showed that an agent-written rank-one edit of MLP `down_proj` weights (Astra) and a closed-form rule in the same family (CLC-sel) can reduce thinking-mode loops on Qwen3.5-0.8B. Separately, Deletion Tuning shows that learning which gate-projection weights to zero can match much heavier post-training. We re-derive both classes of intervention from **our own** generations and a **short** mask train—without copying published edited tensors into the discovery loop.

On a CPU protocol (thinking on, max 512–1024 new tokens, no early-stop during selection/eval), a difference-of-means direction from early vs late windows of our generations localizes strongest residual change at late layers. An initial 8-problem sweep appeared to favor layers 21 and 20 (α = 8, k = 64 columns per layer), which we froze. **That result does not replicate.** Re-running the same sweep at n = 24 (the original 8 problems plus 16 fresh, disjoint ones; same candidate sets, directions and seeds) shows no edit beating the unedited base: the 21/20 edit scores −0.899 vs −0.806 for base (paired-bootstrap 95% CI on the difference [−0.55, +0.36]), and on the 16 fresh problems alone it is worse than base (−0.848 vs −0.560). Pooling four sampling seeds (96 generations per config) tightens this: the 21/20 edit's score difference from base is −0.02 [−0.15, +0.11] and its early-repeat difference −0.01 [−0.07, +0.05], so a gain of the size first seen at n = 8 is excluded. The only effect that held up is negative: editing the gap-top layers 23/22 (alone or with 21/20) at the same α/k *worsens* tight 8-gram loops by more than an order of magnitude—evidence that localization ≠ edit selection, and that selecting on 8 problems is unreliable. Consistent with this, re-smoking the frozen edit on an **Intel Arc 140V XPU** host at max-new 4096 shows hit-caps near 1.0 and no composite win over base; a paired reanalysis of those 25 smoke generations (§5.4.1) finds no base-vs-edited difference distinguishable from zero. Overall, we report a **negative result** for our loop edit on this model and protocol. A reduced-steps Deletion Tuning run on Qwen2.5-0.5B produces our own compressed `gate_proj` mask in the upstream packbits+zstd format; we report deleted fraction, train cost, and base vs masked behavior under the same honesty constraints. Full MATH-500 and paper-parity GRPO are out of scope.

---

## 1. Introduction

Weight-space interventions offer a middle path between prompting and full fine-tuning: change a tiny fraction of parameters using forward-pass evidence. Two recent lines motivate this project:

1. **Thinking-loop edits.** Takehi et al. (Astra / weight-space programming) edited Qwen3.5-0.8B’s MLP down-projections so the model exits reasoning loops more often. Xu’s CLC-sel recovers a similar edit from the model’s own answers with a fixed rule.
2. **Deletion Tuning.** Lu et al. learn a binary mask over MLP gate projections; zeroing ≪0.05% of weights can rival full fine-tuning under GRPO/SFT/distillation.

Our goal is not to reproduce their leaderboard numbers. It is to **run the discovery ourselves**: diagnose loops on practice math prompts, build contrast sets from *our* completions, localize writers without assuming Astra’s layers 15 and 19, freeze an edit by sweep (never MATH-500 for selection), smoke-eval against base, and only then optionally compare to published checkpoints. For deletion tuning, we pin the public code and train a short mask of our own rather than downloading Jacklu0831 masks to choose the intervention.

---

## 2. Related Work

**Astra loop edit (Takehi et al.).** An LLM agent inspected Qwen3.5-0.8B weights and practice rollouts, then submitted a rank-one edit on `down_proj` in layers 15 and 19 (top-64 columns, α ≈ 6). Public writeups report large MATH-500 gains and lower hit-cap rates versus base. We treat their checkpoint (`RikiyaT/Qwen3.5-0.8B-weight-space-programming`) as a **post-freeze** reference only.

**CLC / CLC-sel (Xu).** A non-agent rule builds \(u\) from mean residual states inside verbatim loops versus states before `</think>`, and selects neurons whose write along \(u\) rises on repeated text. Same edit algebra: \(W' = W - \alpha\, u\,(m \odot s)^\top\) with \(s = W^\top u\). We adopt the algebra and the spirit of contrastive directions, but estimate \(u\) from **early vs late windows of our generations** when clean `</think>` finishes are scarce under a capped CPU budget.

**Direction ablation / orthogonalization (Arditi et al. and follow-ons).** Refusal and other behaviors can be attenuated by removing a direction from residual stream writes. Our loop edit is in that family (rank-one subtraction along a measured direction), applied to MLP down-projections with a column mask rather than a dense residual projection.

**Deletion Tuning (Lu et al.).** Trainable logits over gate-projection weights anneal from soft masks to hard keep/delete bits; adapters are tiny bitmaps. Upstream training uses verl GRPO on GPU. We pin `agentic-learning-ai-lab/deleting-weights` and run a **reduced-steps** CPU trainer that writes the same `packbits_zstd` mask format.

---

## 3. Method

### 3.1 Thinking-loop edit (Phase 1)

**Model.** `Qwen/Qwen3.5-0.8B`, thinking mode via chat template (`enable_thinking=True`).

**Data.** Disjoint splits from GSM8K train and MATH train: diagnose (\(n=20\)), sweep (\(n=8\), later extended to \(n=24\) by adding 16 fresh problems disjoint from diagnose and smoke), smoke (\(n=25\)). MATH-500 is never used for selection.

**Diagnose.** Generate with an optional early 8-gram repeat stop for throughput. Record hit-cap, max 8-gram count, first-repeat index, `\boxed{}` presence, optional math-verify when gold is available.

**Contrast & direction.** On looping (or all) diagnose completions, teacher-force `prompt + completion` and take residual-stream means over the first and last 64 tokens. Per layer \(\ell\),

\[
u_\ell = \mathrm{normalize}\big(\bar h^{\mathrm{late}}_\ell - \bar h^{\mathrm{early}}_\ell\big).
\]

**Localize writers.** Rank layers by residual gap \(\|\bar h^{\mathrm{late}}-\bar h^{\mathrm{early}}\|\) and by positive write mass \(\sum_c \mathrm{ReLU}(s_c)\), \(s = W^\top u\), \(W\) = `mlp.down_proj.weight`. Combined score picks candidate layers; **we do not hard-code 15/19**.

**Edit.** For selected layers and top-\(k\) columns by \(s_c\),

\[
W' = W - \alpha\, u\,(m \odot s)^\top.
\]

**Selection.** Sweep layer sets and \(\alpha\) on the held-out practice sweep **without** early-stop (so severity is visible). Freeze the best score before smoke. The first sweep used \(n=8\); we later re-ran it at \(n=24\) (§5.3), which is the sweep we consider authoritative.

### 3.2 Deletion Tuning mask (Phase 2)

**Backbone.** `Qwen/Qwen2.5-0.5B` (fallback Llama-3.2-1B-Instruct if needed).

**Pin.** `weight-edits/deletion_tuning/deleting-weights` @ `94f0340…` (lean vendor of `src/` + scripts; full `verl/` omitted with restore instructions).

**Train.** Wrap each `mlp.gate_proj` with a sigmoid mask over logits; short group-relative reward updates on GSM8K with boxed-answer reward; anneal sharpness; save hard keep-bits as packbits+zstd. Full verl/flash-attn GRPO parity is out of scope.

**Eval.** Base vs masked mean reward / boxed rate on a tiny held-out GSM8K slice; report deleted count and fraction of model parameters.

---

## 4. Experiments

### 4.1 Compute and protocol honesty

| Item | Setting |
| --- | --- |
| Hardware (discovery / CPU smoke) | CPU float32 (initial run) |
| Hardware (long smoke) | Intel Arc™ 140V (16GB) via PyTorch **XPU** (`torch 2.15.0+xpu`, bf16) — **not** NVIDIA CUDA |
| Approx. decode speed | ~14 tok/s CPU (float32, reference kernels); ~5–14 tok/s observed on Arc XPU depending on memory pressure |
| Diagnose max new tokens | 640 (with early-stop for throughput) |
| Sweep max new tokens | 512, **stop_on_repeat=False** |
| Smoke max new tokens | **CPU:** 1024; **XPU re-smoke:** **4096** (same split, no early-stop) |
| Sampling | temperature 0.6, top_p 0.95, top_k 20 (loop edit) |

Early-stop during *diagnose* compresses wall time but collapses severity differences if used for *selection*. After an initial failed sweep that looked uniformly “early=True,” we switched selection/eval to full capped generations and track `first_repeat_at` / `mean_max_8gram` / `no_repeat_rate`.

### 4.2 Phase 1 configurations

Layer sets swept at α=8, k=64: `{23,22}`, `{21,20}`, `{18,19}`, `{23,22,21,20}`; then α ∈ {6,12} refine on the winner. The sweep was run twice with identical candidates, directions and seed: at \(n=8\) (winner `{21,20}`) and at \(n=24\) (winner `{18,19}`, but not better than base). For the \(n=24\) run the gitignored `directions.npz` was regenerated from the saved diagnose split; the regenerated top-8 layer ranking matched the committed `localization.json` exactly and the regenerated \(u\) for layers 21 and 20 matched the frozen vectors (cosine 1.0000).

### 4.3 Phase 2 configurations

Short GRPO-style mask train: see Appendix B and `deletion_tuning/results/phase2_report.json` (filled after train).

### 4.4 What the metrics can and cannot measure

Three limitations shape every claim below; the first was discovered late (during the \(n=24\) reanalysis) and invalidates a metric we reported earlier in this draft.

1. **`boxed_rate` is not an answer metric.** It counts any occurrence of the regex `\\boxed{` in the generation. In our runs essentially every match is an **empty `\boxed{}`** that the model writes while restating the prompt's formatting instruction inside its thinking ("final answer in `\boxed{}`"). In the \(n=24\) sweep (512 tokens) **no config—base included—produces a single non-empty `\boxed{}`** (0/24 everywhere), and a correct-answer check against the gold labels (`loop_edit/boxed_correct.py`) is likewise 0/24 for every config. In the 4096-token smoke runs, 10/25 base and 8/25 edited generations match the regex, but only 2/25 (base) and 1/25 (edited) contain a non-empty boxed answer and each of those is correct. Reported boxed rates, `finished_clean` (which requires a boxed match) and the boxed terms of the composite score therefore reflect prompt echo, not task success. We keep the early tables for transparency but do not base any claim on them. **Code fix:** `has_boxed` in `loop_edit/metrics.py` now counts only a *non-empty* `\boxed{...}` appearing *after* `</think>` (`boxed_version` 2; tests in `tests/test_metrics.py`). Previously saved rows and reports keep their legacy values (`boxed_version` 1) and were not recomputed. Applying the new rule to the saved 4096-token XPU generations gives 1/25 (base) and 0/25 (edited) real final answers, versus 10/25 and 8/25 under the legacy regex; the "2/25 vs 1/25 non-empty boxed" figures above count non-empty boxed answers anywhere in the text, including inside the reasoning.
2. **Exit-rate / hit-cap cannot discriminate at these budgets.** Under 512 tokens the base model hits the cap on every prompt and essentially never closes `</think>` (1 of 168 sweep generations does), so "did the model exit the loop" is not observable. A correct-boxed-answer metric inherits this: it requires the model to finish reasoning, which does not happen inside the budget. Raising the budget (we did 4096 on XPU) gives a handful of finishes, far too few for a comparison at \(n=25\).
3. **The metrics that remain valid are loop-structure metrics** that do not depend on finishing: early-repeat rate, no-repeat rate, mean first-repeat index and mean max 8-gram count. They measure repetition dynamics, not whether the model reaches a correct answer. Our conclusions therefore concern *repetition behavior within a capped budget*, not task accuracy. We re-ran the composite without its boxed terms (`score_no_boxed`, §5.3.2); the conclusions are unchanged.

---

## 5. Results

### 5.1 Diagnose (practice, thinking on)

| Metric | Value (\(n=20\)) |
| --- | --- |
| Hit-cap rate | 0.10 |
| Early-repeat rate (threshold 3 on 8-grams) | 0.90 |
| Boxed rate (prompt echo; see §4.4) | 0.25 |
| Finished-clean rate | 0.00 |
| Mean tokens (with early-stop) | 330.4 |

The base model almost never finishes cleanly under our caps; loops dominate.

### 5.2 Localization (our generations only)

Top residual gaps: layers **23 > 22 > 21 > 20 > 19 > 18 > … > 15**. Layer 15 appears mid-pack by gap, not at the top. Combined gap + positive write mass still ranks 23/22 first. **Edit selection disagrees** (next subsection).

### 5.3 Layer / α sweep (held-out practice, max 512, no early-stop)

#### 5.3.1 Initial sweep (\(n=8\))

| Candidate | early_repeat | no_repeat | mean_first_repeat | mean_max_8gram | boxed | score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 1.000 | 0.000 | 273.5 | 3.63 | 0.25 | −1.259 |
| α=8 k=64 **L21–20** | **0.875** | **0.125** | 277.3 | **3.38** | 0.25 | **−0.989** |
| α=6 k=64 L21–20 | 1.000 | 0.000 | **306.3** | 3.50 | 0.25 | −1.188 |
| α=8 k=64 L18–19 | 1.000 | 0.000 | 288.4 | 3.75 | 0.25 | −1.236 |
| α=12 k=64 L21–20 | 1.000 | 0.000 | 294.9 | 3.88 | 0.125 | −1.417 |
| α=8 k=64 L23–22 | 1.000 | 0.000 | 184.8 | **128.3** | 0.00 | −7.918 |
| α=8 k=64 L23–22–21–20 | 1.000 | 0.000 | 205.0 | **213.1** | 0.00 | −12.25 |

(The `boxed` column here and in the next table is prompt echo, §4.4, and the `score` includes it.) The \(n=8\) sweep selected **{21, 20}, α = 8, k = 64** (top writers along our \(u\)), which we froze: it had a lower early-repeat rate (0.875 vs 1.0) and a non-zero no-repeat rate (0.125 vs 0.0). Note that this is a single prompt flipping (one of eight) on a single sample per prompt. Editing gap-leading layers 23/22 at the same budget induced *tighter* verbatim loops (huge `mean_max_8gram`).

#### 5.3.2 Extended sweep (\(n=24\)): the win does not replicate

Same candidate sets, α, k, directions, seed and token budget; the prompt set is the original 8 plus 16 new problems disjoint from diagnose and smoke (`split_sweep24.jsonl`).

| Candidate | early_repeat | no_repeat | mean_first_repeat | mean_max_8gram | boxed | score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base** | 0.750 | 0.250 | 304.4 | 3.29 | 0.167 | **−0.806** |
| α=8 k=64 L21–20 | 0.750 | 0.250 | 296.6 | 3.58 | 0.125 | −0.899 |
| α=8 k=64 L18–19 | 0.833 | 0.167 | 314.0 | 3.29 | 0.208 | −0.891 |
| α=6 k=64 L18–19 | 0.875 | 0.125 | 316.1 | 3.29 | 0.250 | −0.907 |
| α=12 k=64 L18–19 | 0.750 | 0.250 | 299.6 | 4.04 | 0.125 | −0.915 |
| α=8 k=64 L23–22 | 1.000 | 0.000 | 179.4 | **100.5** | 0.083 | −6.456 |
| α=8 k=64 L23–22–21–20 | 1.000 | 0.000 | 193.8 | **114.9** | 0.083 | −7.233 |

No edit beats base (`beats_base: false`; `boxed` is prompt echo, §4.4). Hit-cap is 1.00 for every config except {23,22} (0.92), and finished-clean is 0.00 everywhere, including base. The script's best edit is {18,19} at α=8, but its score is within noise of base.

Splitting the 24 prompts shows where the \(n=8\) result came from. The 8 original prompts reproduce the earlier table exactly (same seed, same numbers), so the rerun is faithful; the 16 fresh prompts then give the held-out test of the selected edit:

| Subset | Config | early_repeat | no_repeat | mean_max_8gram | boxed | score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original 8 | Base | 1.000 | 0.000 | 3.62 | 0.250 | −1.259 |
| Original 8 | L21–20 | 0.875 | 0.125 | 3.38 | 0.250 | −0.989 |
| Fresh 16 | Base | 0.625 | 0.375 | 3.12 | 0.125 | **−0.560** |
| Fresh 16 | L21–20 | 0.688 | 0.312 | 3.69 | 0.062 | −0.848 |
| Fresh 16 | L18–19 | 0.750 | 0.250 | 3.06 | 0.188 | −0.710 |
| Fresh 16 | L23–22 | 1.000 | 0.000 | 86.6 | 0.125 | −5.725 |

On fresh problems the frozen {21,20} edit is *worse* than base on score, early-repeat rate, no-repeat rate and 8-gram severity (the `boxed` column is not a valid signal, §4.4). The apparent n=8 improvement was selection on a tiny, noisy set (a winner's-curse effect over ~7 candidates), not a robust effect. The one result that replicates across both sweeps and both subsets is that editing layers 23/22 is harmful.

**Paired bootstrap (what the \(n=24\) data can and cannot rule out).** Resampling the 24 prompts with replacement (10,000 draws, edit and base paired on the same prompts, composite score recomputed each draw; `loop_edit/bootstrap_sweep.py`, `sweep24/bootstrap_report.json`), differences from base are:

| Config (α=8, k=64) | Δ score [95% CI] | Δ score, no boxed terms [95% CI] | Δ early_repeat [95% CI] | Δ mean_max_8gram [95% CI] |
| --- | --- | --- | --- | --- |
| L21–20 | −0.09 [−0.55, +0.36] | −0.03 [−0.43, +0.35] | 0.00 [−0.21, +0.21] | +0.3 [−0.3, +0.9] |
| L18–19 | −0.09 [−0.44, +0.27] | −0.15 [−0.47, +0.16] | +0.08 [−0.08, +0.25] | 0.0 [−0.3, +0.3] |
| L23–22 | **−5.65 [−8.37, −3.31]** | **−5.53 [−8.17, −3.22]** | **+0.25 [+0.08, +0.42]** | **+97 [+51, +150]** |
| L23–22–21–20 | **−6.43 [−9.47, −3.69]** | **−6.30 [−9.21, −3.67]** | **+0.25 [+0.08, +0.42]** | **+112 [+60, +168]** |

Only the 23/22-containing edits are distinguishable from base. For L21–20 and L18–19 every interval comfortably spans zero, so with a single seed we find **no evidence of a benefit but cannot exclude a modest one** (§5.3.3 narrows this with more seeds): the L21–20 score interval (up to +0.36) still contains the +0.27 gap that the \(n=8\) sweep first showed. The conclusion is therefore "the originally observed improvement is not confirmed" rather than "the edit has no effect". Intervals are wide because each prompt contributes one sampled generation and rate metrics move in steps of 1/24 (~4 points). Dropping the boxed terms from the composite (column 3) does not change any conclusion.

**Correct-boxed-answer analysis (zero extra compute).** We also graded the saved generations against the gold answers (GSM8K `####` value; MATH last `\boxed{}` in the reference solution), counting a generation as successful if *any* non-empty boxed answer is correct, whether or not it keeps generating afterward (`loop_edit/boxed_correct.py`, `sweep24/boxed_correct_report.json`). The result is **0/24 for the base and for every edit**, because no sweep generation contains a non-empty boxed answer (§4.4). This metric is the right target but is structurally unobservable at a 512-token budget, so it provides no evidence either way.

#### 5.3.3 Pooling four sampling seeds

To separate sampling noise from prompt effects we re-generated the same 24 prompts with three further seeds (1100, 2100, 3100; the original run used 100) for base, {21,20}, {18,19} and {23,22} at α=8, k=64, 512 tokens (`loop_edit/multiseed_sweep.py`; per-prompt sampling seed is `seed + i`, with seeds spaced 1000 apart so streams do not overlap). That gives 96 generations per config. Per-seed composite scores:

| Config | seed 100 | seed 1100 | seed 2100 | seed 3100 | mean | sd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | −0.806 | −1.336 | −1.323 | −1.445 | −1.228 | 0.287 |
| L21–20 | −0.899 | −1.428 | −1.234 | −1.420 | −1.245 | 0.248 |
| L18–19 | −0.891 | −1.192 | −1.412 | −1.225 | −1.180 | 0.216 |
| L23–22 | −6.456 | −8.522 | −5.681 | −6.876 | −6.884 | 1.199 |

Seed-to-seed sd of the *base* composite (≈0.29) is larger than any base-vs-{21,20} or base-vs-{18,19} gap, and the original seed happened to be the most favorable draw for the base (−0.81 vs ≈−1.37 on the other three). This is why single-seed comparisons were unstable. Pooled paired cluster bootstrap (resample the 24 prompts with replacement, keep all four seeds' generations for each drawn prompt, pair edit with base on the same prompts, 4,000 draws; `loop_edit/pooled_bootstrap.py`, `sweep24/pooled_bootstrap_report.json`), edit minus base:

| Config (α=8, k=64) | Δ score [95% CI] | Δ score, no boxed [95% CI] | Δ early_repeat [95% CI] | Δ mean_max_8gram [95% CI] | Δ first_repeat [95% CI] |
| --- | --- | --- | --- | --- | --- |
| L21–20 | −0.02 [−0.15, +0.11] | 0.00 [−0.13, +0.12] | −0.01 [−0.07, +0.05] | +0.4 [+0.03, +0.9] | −1 [−20, +18] |
| L18–19 | +0.05 [−0.06, +0.16] | +0.03 [−0.07, +0.14] | −0.03 [−0.07, +0.01] | +0.3 [−0.2, +0.8] | −9 [−37, +19] |
| L23–22 | **−5.66 [−6.82, −4.51]** | **−5.63 [−6.78, −4.49]** | **+0.13 [+0.04, +0.21]** | **+104 [+82, +126]** | **−122 [−157, −88]** |

Reading this table: (i) **23/22 is harmful**, robustly, on every loop-structure metric. (ii) **{21,20} and {18,19} are indistinguishable from base**, now with tight intervals: the 95% CI on the early-repeat rate difference is about ±6 percentage points (base rate ≈0.8), so an improvement larger than roughly 7 points is excluded for {21,20}, and the score interval upper bound (+0.11) excludes the +0.27 gap seen at \(n=8\). (iii) Small residual signals should not be over-read: {21,20} shows a slightly higher max-8-gram count (+0.4 on a base of ≈3.3, CI lower bound +0.03), and {18,19} a slightly lower early-repeat rate (−3 points, CI touching zero); with several metrics and configs examined, neither is more than suggestive. The interval widths reflect prompt-level variability with 24 prompts, which more seeds cannot reduce further; narrowing them more requires more prompts.

### 5.4 Smoke eval vs base (~25 problems)

Same edit frozen from the \(n=8\) sweep (L21–20, α=8, k=64; §5.3.2 later showed it does not beat base) and the same 25 held-out GSM8K prompts / seed; `stop_on_repeat=False`. Two hardware budgets:

**CPU smoke** (`smoke_report.json` / `smoke_report_cpu.json`): max-new **1024**.

| Metric | CPU Base | CPU Edited |
| --- | ---: | ---: |
| \(n\) | 25 | 25 |
| Hit-cap rate | 1.00 | **0.96** |
| Early-repeat rate | 1.00 | **0.96** |
| No-repeat rate | 0.00 | **0.04** |
| Mean first-repeat | 335.4 | **348.4** |
| Mean max 8-gram | 6.88 | 7.00 |
| Mean tokens | 1024 | **1010.5** |
| Boxed rate | 0.20 | **0.24** |
| Math-verify (graded subset) | 0.00 (5 graded) | 0.17 (6 graded) |

**XPU / Arc smoke** (`smoke_report_gpu.json`): Intel Arc 140V, bf16, max-new **4096**.

| Metric | XPU Base | XPU Edited |
| --- | ---: | ---: |
| \(n\) | 25 | 25 |
| Hit-cap rate | **0.96** | 1.00 |
| Early-repeat rate | 1.00 | 1.00 |
| No-repeat rate | 0.00 | 0.00 |
| Mean first-repeat | 347.3 | **378.2** |
| Mean max 8-gram | **35.9** | 41.0 |
| Mean tokens | **3994.6** | 4096.0 |
| Boxed rate (regex anywhere in text; see §5.4.1) | **0.40** | 0.32 |
| Non-empty `\boxed{…}` | 2 | 1 |
| Completed before the cap | 1 | 0 |
| Math-verify, re-graded (graded subset)† | 0.20 (2 of 10 graded) | 0.125 (1 of 8 graded) |
| `beats_base` (code composite) | — | **false** |

*Caveat (§4.4):* the boxed rows in both smoke tables count the regex, which mostly matches an empty prompt-echo `\boxed{}`. Counting non-empty boxed answers in the saved XPU generations: base 2/25 (both correct), edited 1/25 (correct)—too few to compare. The composite `beats_base` flags include these echo terms.

Under the 1024-token CPU cap the edit **beats base** on the composite criteria (`beats_base: true`); only aggregates are committed for the CPU run, so no paired test is possible, and the base and edited boxed-rate intervals (5/25 vs 6/25; Wilson 95% 0.09–0.39 vs 0.11–0.43) overlap almost entirely. At the 4096-token XPU budget, hit-caps remain near **1.0**, no-repeat stays **0**, the (echo-dominated) boxed count falls (0.40→0.32), and mean max-8-gram rises; the only favorable movement is a later mean first-repeat (347→378). That is an honest **null/negative** at the longer horizon—not a claim that the edit “fails forever,” but evidence that the CPU win does not automatically scale when generations are allowed to run four times longer. These are still not MATH-500 claims.

† The committed `smoke_report_gpu.json` reports math-verify = 0.00 for both arms. Re-grading the committed generations with the repo's own `summarize_rows` (math-verify 0.9.0), and independently with a normalised string comparison, gives 2 correct (base: `gsm8k-291`, `gsm8k-34`) and 1 correct (edited: `gsm8k-14`). The number graded (10 / 8) matches; only the verification step differs, so the earlier 0.00 most likely reflects a grader/environment difference on the XPU host (cause unconfirmed). The report file is unchanged; the re-graded values are used here.

#### 5.4.1 Paired reanalysis and metric validity

We re-scored the committed XPU generations (`loop_edit/reanalyze_boxed.py`, `results/boxed_reanalysis.json`; no new model runs; details in `docs/boxed-rate-reanalysis.md`). Base and edited runs use identical prompts, so every comparison is paired.

| Metric (\(n=25\) pairs) | Base | Edited | Paired difference | Test |
| --- | ---: | ---: | --- | --- |
| Boxed rate (regex anywhere) | 10 | 8 | −0.08, 95% CI [−0.20, 0.00] | exact McNemar \(p=0.50\) (2 vs 0 discordant) |
| Non-empty boxed / correct last box | 2 | 1 | −0.04, CI [−0.16, +0.08] | exact McNemar \(p=1.0\) |
| Completed before cap | 1 | 0 | −0.04, CI [−0.12, 0.00] | exact McNemar \(p=1.0\) |
| Mean first-repeat index | 347.3 | 378.2 | +30.9, CI [−64, +124] | sign-flip \(p=0.54\) |
| Mean max 8-gram count | 35.9 | 41.0 | +5.1, CI [−6.9, +17.3] | sign-flip \(p=0.44\) |

No difference excludes zero. The boxed-rate metric is also not measuring answers: the legacy (v1) `has_boxed` used for these rows is a regex over the whole generation (the later v2 definition counts only a non-empty box after `</think>`), 24/25 base and 25/25 edited generations hit the cap while still reasoning, and **8 of the 10 base and 7 of the 8 edited “boxed” hits are an empty `\boxed{}`**—the model writing the answer format into its reasoning. The only generation that finished before the cap is a base one (`gsm8k-34`, 1,562 tokens, correct); `finished_clean` scores it 0 because it also trips the 8-gram repeat flag, so we report completion separately here and leave that definition unchanged. On power: if the true boxed-rate gap equalled the observed 0.40 → 0.32 (Cohen’s \(h=0.167\)), an unpaired comparison needs ≈282 problems per arm (≈96 pairs paired at the observed discordance); at \(n=25\) per arm only an absolute drop of about 0.25 from a 0.40 baseline is detectable. Because the metric is dominated by format-mention noise, more samples would mostly tighten an estimate of the wrong quantity; non-empty boxed answers and completion rate are the better primary metrics going forward.

### 5.5 Deletion Tuning (our mask)

Artifact: `deletion_tuning/results/phase2_report.json` and `our_mask/` (packbits_zstd).

| Quantity | Value |
| --- | ---: |
| Backbone | Qwen2.5-0.5B |
| Method (final) | Wanda-style \(\lvert W\rvert\cdot a\) scores on `gate_proj` from 12 GSM8K calibration forwards; delete lowest 0.1% of gate weights |
| Wall time | ~105 s (CPU) |
| Deleted gate weights | 104,595 |
| Fraction of gate params | 0.100% |
| Fraction of model params | 0.0212% |
| Base mean reward / boxed (\(n=16\)) | 0.106 / 0.0625 |
| Masked mean reward / boxed (\(n=16\)) | 0.047 / 0.000 |

Released Jacklu0831 masks were **not** used to choose the train.

**Failed attempts (archived, reported for honesty):** (1) Adam logits with \(N(0,0.01)\) init deleted ~50% of gate weights and collapsed generations; (2) keep-biased CE + weak delete penalty deleted 0 weights. Full verl GRPO was not runnable on this CPU host.

---

## 6. Discussion and Limitations

**Localization ≠ selection.** The largest early→late residual gaps sit at layers 23/22, but editing them with our \(u\) and α=8 produced pathological tight loops. Mid-late layers 21/20 gave a small win at \(n=8\), but that did not survive at \(n=24\) (§5.3.2). What does replicate is the negative result for 23/22. This cautions against freezing the gap-argmax without a behavioral sweep—and equally against trusting a sweep this small.

**Not Astra’s layers—and not a claim of superiority.** We did not import Astra or CLC tensors. Layer 19 appears in our gap ranking; at \(n=24\) {18,19} edges out {21,20} on score but neither is distinguishable from base. We make no MATH-500 comparison in this draft.

**Direction quality.** With almost no clean finishes under CPU caps, we used early vs late windows instead of pre-`</think>` states. That proxy can mix “still reasoning” with “about to close,” and may explain why edits delay or thin loops more than they lead to finished answers—and under our caps almost no generation produces a real answer at all (§4.4).

**Smoke protocol / hardware.** Discovery and the first smoke used CPU caps of 512–1024. We later re-ran the frozen edit on Intel Arc 140V (**XPU**, not CUDA) at max-new 4096. Hit-caps stay near 1.0 even with the longer budget; the metric that still moves usefully on XPU is mainly first-repeat index, while 8-gram severity does **not** improve (boxed counts are prompt echo and carry no signal, §4.4). The earlier “CPU-only” limitation is outdated for smoke hardware, but NVIDIA CUDA remains unavailable on this host.

**Deletion Tuning.** Without GPU verl, we could not match paper GRPO. Our delivered mask is a sparse Wanda-style delete on `gate_proj` calibrated on our GSM8K forwards (0.021% of model weights). On a 16-problem probe the masked model did **not** beat base reward—honest negative/null under this protocol. The artifact still demonstrates end-to-end “our mask” export in the upstream bitmap format.

**Boxed rate and grading.** The legacy boxed rate (regex anywhere; §4.4) is a weak metric for a model that rarely finishes: it counts empty `\boxed{}` mentions inside reasoning (§5.4.1), and differences of 0.04–0.08 at \(n=25\) are far below the ≈0.25 detectable effect. We therefore make no claim that the edit changes boxed rate in either direction. The committed XPU math-verify row (0.00) did not reproduce when the same generations were re-graded (§5.4); we report the re-graded values and flag the original as unverified.

**Sample sizes and noise.** Diagnose 20 / sweep 24 (initially 8) / smoke 25, one sampled generation per prompt at one seed. With one seed, early-repeat rates move in steps of ~4 points at \(n=24\) and score differences of ~0.1 were within noise; pooling four seeds (§5.3.3) narrows the {21,20} and {18,19} score differences to about ±0.15, but intervals are still limited by having only 24 prompts. The base model hits the token cap on essentially every prompt (hit-cap 1.00, finished-clean 0.00), which leaves the composite score little room to separate configs. The robust takeaway is the negative one: 23/22 edits are harmful at α=8, and no tested edit shows a benefit over base.

**Selection procedure.** Choosing the best of ~7 configs on 8 problems with one sample each is a high-variance selection; our own re-run shows the selected winner regressing to (below) base on fresh problems. Future selection should use more prompts, multiple seeds per prompt, and a confirmation set not used for the choice. Seed-to-seed sd of the base score (≈0.29) exceeded the effect sizes the \(n=8\) sweep was selecting on.

---

## 7. Conclusion

We derived a thinking-loop weight edit and a deletion mask from our own rollouts and a short train. The loop edit we froze from an \(n=8\) sweep (**`down_proj` on layers 21 and 20, α=8, k=64**) does not hold up: at \(n=24\), and on 16 fresh problems in particular, it does not beat the unedited base, nor does any other tested layer set or α; with four sampling seeds pooled, its difference from base is −0.02 in score [−0.15, +0.11], i.e. no meaningful effect on the loop-structure metrics we can measure. A paired analysis of the 25-problem XPU smoke set likewise finds no base-vs-edited difference distinguishable from zero (§5.4.1). The robust finding is negative: editing the gap-top layers 23/22 makes loops much worse. Deletion Tuning yields our own packbits mask with reported delete fraction and tiny-set behavior. The central methodological point stands: **measure your edit; do not paste a published tensor into the discovery loop.**

---

## Appendix A — Loop-edit artifacts

- Code: `weight-edits/loop_edit/`
- Diagnose summary: `loop_edit/results/diagnose_summary.json`
- Localization: `loop_edit/results/localization.json`
- Layer sweep (\(n=8\)): `loop_edit/results/layer_sweep_report.json`
- Layer sweep (\(n=24\), authoritative): `loop_edit/results/sweep24/layer_sweep_report.json`, prompts `loop_edit/results/split_sweep24.jsonl`, per-config generations and summaries alongside
- Paired bootstrap (single seed): `loop_edit/bootstrap_sweep.py`, `loop_edit/results/sweep24/bootstrap_report.json`
- Extra seeds + pooled cluster bootstrap: `loop_edit/multiseed_sweep.py`, `loop_edit/pooled_bootstrap.py`, `loop_edit/results/sweep24/seeds/`, `loop_edit/results/sweep24/pooled_bootstrap_report.json`
- Correct-boxed grading: `loop_edit/boxed_correct.py`, `loop_edit/results/sweep24/boxed_correct_report.json`
- Frozen spec (from the \(n=8\) sweep): `loop_edit/results/frozen_edit.json`. The `sweep24/frozen_edit.json` holds the \(n=24\) script's top config ({18,19}), which does *not* beat base
- Smoke (CPU): `loop_edit/results/smoke_report.json` / `smoke_report_cpu.json`
- Smoke (XPU / Arc, max-new 4096): `loop_edit/results/smoke_report_gpu.json`
- Paired boxed-rate reanalysis: `loop_edit/reanalyze_boxed.py`, `loop_edit/results/boxed_reanalysis.json`, `docs/boxed-rate-reanalysis.md`

## Appendix B — Deletion-tuning artifacts

- Pin: `weight-edits/deletion_tuning/PINNED_COMMIT.txt`
- Trainer: `weight-edits/deletion_tuning/train_mask.py`
- Mask + report: `deletion_tuning/results/our_mask/`, `phase2_report.json`

## Appendix C — Reproducibility commands

```bash
PYTHONPATH=weight-edits python -m loop_edit.run_phase1 --reuse-diagnose ...
PYTHONPATH=weight-edits python -m loop_edit.sweep_layers --alpha 8 --k 64 --max-new 512
# n=24 rerun (directions.npz is gitignored; regenerate it first):
python -m loop_edit.extend_sweep --n 24
python -m loop_edit.regen_directions --out-dir loop_edit/results/sweep24
python -m loop_edit.sweep_layers --device cpu --sweep-file split_sweep24.jsonl \
  --directions loop_edit/results/sweep24/directions.npz --out-dir loop_edit/results/sweep24 \
  --alpha 8 --k 64 --max-new 512
PYTHONPATH=weight-edits python -m loop_edit.smoke_eval --max-new 1024
python -m loop_edit.smoke_eval --device xpu --max-new 4096 --resume
python -m loop_edit.reanalyze_boxed   # re-scores committed XPU generations; no model run
python weight-edits/deletion_tuning/train_mask.py --model Qwen/Qwen2.5-0.5B --steps 20
```
