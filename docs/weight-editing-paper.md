# Own Findings on Weight Editing: Thinking-Loop Closure and Deletion Tuning

**Draft — Project “playing with weights”**  
**Author:** Maanya Chugh, The University of Texas at Austin (maanyac17@utexas.edu)  
**Models:** `Qwen/Qwen3.5-0.8B` (loop edit), `Qwen/Qwen2.5-0.5B` (deletion tuning)  
**Code:** `github.com/maanyachugh17/playing-with-weights`  
**Principle:** Discover and measure *our* edits. Published checkpoints are comparison-only after freeze.

---

## Abstract

Small reasoning models often fail by repeating text until they hit a token limit. Prior work showed that an agent-written rank-one edit of MLP `down_proj` weights (Astra) and a closed-form rule in the same family (CLC-sel) can reduce thinking-mode loops on Qwen3.5-0.8B. Separately, Deletion Tuning shows that learning which gate-projection weights to zero can match much heavier post-training. We re-derive both classes of intervention from **our own** generations and a **short** mask train—without copying published edited tensors into the discovery loop.

On a CPU protocol (thinking on, max 512–1024 new tokens, no early-stop during selection/eval), a difference-of-means direction from early vs late windows of our generations localizes strongest residual change at late layers. An initial 8-problem sweep appeared to favor layers 21 and 20 (α = 8, k = 64 columns per layer), which we froze. **That result does not replicate.** Re-running the same sweep at n = 24 (the original 8 problems plus 16 fresh, disjoint ones; same candidate sets, directions and seeds) shows no edit beating the unedited base: the 21/20 edit scores −0.899 vs −0.806 for base (paired-bootstrap 95% CI on the difference [−0.55, +0.36]), and on the 16 fresh problems alone it is worse than base (−0.848 vs −0.560). Pooling four sampling seeds (96 generations per config) tightens this: the 21/20 edit's score difference from base is −0.02 [−0.15, +0.11] and its early-repeat difference −0.01 [−0.07, +0.05], so a gain of the size first seen at n = 8 is excluded. The only effect that held up is negative: editing the gap-top layers 23/22 (alone or with 21/20) at the same α/k *worsens* tight 8-gram loops by more than an order of magnitude. A pre-registered follow-up (24 prompts × 3 seeds with a fresh random direction on the same columns per seed; §6) shows this harm grows with α and, at α = 8, is **specific to our direction**: Δ log1p max-8-gram, u − random = +2.27, 95% CI [+1.96, +2.58], with the same sign in all three replicates (a random direction at α = 8 moves the metric by only +0.26 versus base). At α = 4 the u–random difference is small and not significant (+0.12, CI [−0.01, +0.27]); in an earlier 12-prompt pilot with one random draw, a random direction did comparable damage at α = 12, so very large rank-one edits at those layers are harmful whatever their direction—evidence that localization ≠ edit selection, and that selecting on 8 problems is unreliable. Consistent with this, re-smoking the frozen edit on an **Intel Arc 140V XPU** host at max-new 4096 shows hit-caps near 1.0 and no composite win over base; a paired reanalysis of those 25 smoke generations (§5.4.1) finds no base-vs-edited difference distinguishable from zero. Overall, we report a **negative result** for our loop edit on this model and protocol. **Scope:** this is a result about *repetition behavior within a capped token budget*, not about whether the model exits its loops or answers correctly. At ≤512 new tokens no sweep generation reaches a final answer (0 of 456, across all configs and seeds), so loop exit and answer correctness are not observable in our protocol (§4.4); our result therefore neither supports nor contradicts the large gains reported for the published Astra edit at 32k-token budgets, which we did not evaluate. A reduced-steps Deletion Tuning run on Qwen2.5-0.5B produces our own compressed `gate_proj` mask in the upstream packbits+zstd format; we report deleted fraction, train cost, and base vs masked behavior under the same honesty constraints. Full MATH-500 and paper-parity GRPO are out of scope.

---

## 1. Introduction

Weight-space interventions offer a middle path between prompting and full fine-tuning: change a tiny fraction of parameters using forward-pass evidence. Two recent lines motivate this project:

1. **Thinking-loop edits.** Takehi et al. (Astra / weight-space programming) edited Qwen3.5-0.8B’s MLP down-projections so the model exits reasoning loops more often. Xu’s CLC-sel recovers a similar edit from the model’s own answers with a fixed rule.
2. **Deletion Tuning.** Lu et al. learn a binary mask over MLP gate projections; zeroing ≪0.05% of weights can rival full fine-tuning under GRPO/SFT/distillation.

Our goal is not to reproduce their leaderboard numbers. It is to **run the discovery ourselves**: diagnose loops on practice math prompts, build contrast sets from *our* completions, localize writers without assuming Astra’s layers 15 and 19, freeze an edit by sweep (never MATH-500 for selection), smoke-eval against base, and only then optionally compare to published checkpoints. For deletion tuning, we pin the public code and train a short mask of our own rather than downloading Jacklu0831 masks to choose the intervention.

---

## 2. Related Work

**Astra loop edit (Takehi et al. [1]).** An LLM agent inspected Qwen3.5-0.8B weights and practice rollouts, then submitted a rank-one edit on `down_proj` in layers 15 and 19 (top-64 columns, α ≈ 6; layer indices as given in public write-ups, which we have not independently verified). Public write-ups report MATH-500 rising from 7.9% to 48.1% at a 32k-token budget and lower hit-cap rates versus base; 131,072 edited weights is consistent with 2 layers × 64 columns × 1024 rows. We treat their checkpoint (`RikiyaT/Qwen3.5-0.8B-weight-space-programming`) as a **post-freeze** reference only.

**CLC / CLC-sel (Xu [2]).** A non-agent rule builds \(u\) from mean residual states inside verbatim loops versus states before `</think>`, and selects neurons whose write along \(u\) rises on repeated text. Same edit algebra: \(W' = W - \alpha\, u\,(m \odot s)^\top\) with \(s = W^\top u\). We adopt the algebra and the spirit of contrastive directions, but estimate \(u\) from **early vs late windows of our generations** when clean `</think>` finishes are scarce under a capped CPU budget.

**Direction ablation / orthogonalization (Arditi et al. [3] and follow-ons).** Refusal and other behaviors can be attenuated by removing a direction from residual stream writes. Our loop edit is in that family (rank-one subtraction along a measured direction), applied to MLP down-projections with a column mask rather than a dense residual projection.

**Deletion Tuning (Lu et al. [4]).** Trainable logits over gate-projection weights anneal from soft masks to hard keep/delete bits; adapters are tiny bitmaps. Upstream training uses verl GRPO [15] on GPU. We pin `agentic-learning-ai-lab/deleting-weights` and run a **reduced-steps** CPU trainer that writes the same `packbits_zstd` mask format.

**Follow-ups and baselines for the Astra edit (read as abstracts only).** Several independent write-ups probe what the Astra edit does and how much of its gain is specific to it. Fischetti [7] reports that replacing the edit's sparse LP with a simple sort of low-variance neurons performs equivalently (paired difference −0.4 points, 95% CI [−2.9, +2.1], inside a pre-declared 5-point non-inferiority margin, with further sampling seeds), and concludes the edit acts as a nearly constant bias along the loop direction; Syed [8] reaches a similar "constant vector" reading and shows that fine-tuning only 140–139,750 highest-gradient weights also stops the loops (random positions work only at the largest size), while also measuring that at a 4,096-token budget only 1–2 of 500 unedited MATH-500 answers close their think block—the same regime in which we find essentially no finishes. Cochran [6] preregisters the missing thinking-off comparison and finds the unedited model recovers 82% of the gap with thinking off, so the edit's measured benefit is concentrated in the thinking-on, loop-prone configuration. Kundu [9] replicates the headline MATH-500 gain with a different agent but reports edits that act at the output (final-norm scaling, i.e. an effective temperature change) rather than by removing a loop direction. Hu et al. [10] run 16 agent editing trajectories and note that six retained the original weights because candidate gains could not be reliably validated. **Our position relative to these:** they evaluate (mostly) long budgets where finishing is observable and report positive effects for the published edit or for gradient/LP/sort variants of it; we instead (a) re-derive the edit ourselves with an automated, non-agent procedure, (b) evaluate under short caps where only repetition dynamics are observable, and (c) find that our re-derived early-vs-late diff-of-means edit does not help there. These are different questions, and our negative result is not evidence against the published edits at long budgets; it is consistent with the view in [6–8] that the benefit, when present, is tied to the thinking-on regime and to the model being able to finish.

**Agent weight edits with controls (Scalpel and Brush, Koltcov et al. [5]).** A single LLM agent edits Qwen2.5-Math-1.5B-Instruct under a BLEU objective (targeted repair "brush", MLP neuron pruning "scalpel", layer removal) over three independent runs per task, and the authors explicitly ask which part of an agent-edit result is attributable to the agent versus a random edit of the same shape, a prompt instruction, or a standard non-LLM procedure; they also report that an independent substitution check showed higher BLEU reflected notation alignment rather than improved correctness. We share its concern that a proxy metric can move without the intended behavior improving—in our case `boxed_rate` was dominated by prompt echo (§4.4)—and its emphasis on replication across independent runs (here: sampling seeds). We differ in model, task and objective (loop repetition rather than BLEU, GoEmotions or ODEs), in that our edit comes from a fixed diff-of-means procedure rather than an agent, and in that we ran a small matched random-direction control (§6, dose-response paragraph) only for the harmful setting, not for the full sweep; the control shows the α=8 harm is specific to our direction (a random direction on the same columns does not reproduce it), while at α=12 a single random draw did comparable damage ([8] suggests random positions are informative at larger edit sizes).

**Reliability and baselines for agent weight edits (AWE-bench, Liu et al. [16]; Koenigstein [17]).** AWE-bench has editor LLMs edit Qwen3.5-0.8B—our model—through a sandboxed forward-pass tool, with the model's reasoning-loop failure as its flagship task, and counts a run as a success only if it closes at least three quarters of the gap to a reference edit, passes preservation gates, and breaks no rule as judged by an LLM panel. Across 69 runs by 12 editors, 10 close three quarters of the gap, 4 of those also pass every numeric gate and 1 passes the strict audit; success rarely repeats across sessions (6% of editor–task cells succeed in all three sessions; 0 of 33 meet every numeric gate every time). Its controls include a norm-matched random-direction edit of the released edit's tensors, which scores 6.9% on MATH-500 and 10.8% on GSM8K in thinking mode, fails the retention gate and moves nothing on the primary metric, and an inference-only baseline: the unedited model with thinking off already reaches 88% of the distance to the reference edit on MATH-500. The authors describe their LLM judge panel as a measured instrument rather than a source of truth and report that the human check of its labels is still open. Koenigstein [17], in a single-run article (not peer reviewed), reports the released edit at 50.0% on MATH-500 against the 48.1% the authors state, and a random-direction edit of the same size at the same location at 8.8% (unedited, thinking on: 7.6%), and recommends evaluating agent edits against cheap alternatives, held-out problems and a random-direction control. These results concern the *released* Astra edit and measure accuracy under long budgets, whereas ours concern an edit derived from our own direction and measure repetition under a 512-token cap (§4.4), so the numbers are not comparable; what they share with this work is the conclusion that an edit's apparent gain has to be checked against matched random edits and against replication, and that a small number of runs is not enough. Neither speaks to the layer-specific harm we report for {23,22}.

---

## 3. Method

### 3.1 Thinking-loop edit (Phase 1)

**Model.** `Qwen/Qwen3.5-0.8B`, thinking mode via chat template (`enable_thinking=True`).

**Data.** Disjoint splits from GSM8K train [11] and MATH train [12]: diagnose (\(n=20\)), sweep (\(n=8\), later extended to \(n=24\) by adding 16 fresh problems disjoint from diagnose and smoke), smoke (\(n=25\)). MATH-500 [13] is never used for selection.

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

Layer sets swept at α=8, k=64: `{23,22}`, `{21,20}`, `{18,19}`, `{23,22,21,20}`; then α ∈ {6,12} refine on the winner. The sweep was run twice with identical candidates, directions and seed: at \(n=8\) (winner `{21,20}`) and at \(n=24\) (winner `{18,19}`, but not better than base). For the \(n=24\) run `directions.npz` was regenerated from the saved diagnose split (the regenerated file is also committed under `loop_edit/results/sweep24/`); the regenerated top-8 layer ranking matched the committed `localization.json` exactly and the regenerated \(u\) for layers 21 and 20 matched the frozen vectors (cosine 1.0000).

### 4.3 Phase 2 configurations

Short GRPO-style mask train: see Appendix B and `deletion_tuning/results/phase2_report.json` (filled after train).

### 4.4 What the metrics can and cannot measure

Three limitations shape every claim below; the first was discovered late (during the \(n=24\) reanalysis) and invalidates a metric we reported earlier in this draft.

1. **`boxed_rate` is not an answer metric.** It counts any occurrence of the regex `\\boxed{` in the generation. In our runs essentially every match is an **empty `\boxed{}`** that the model writes while restating the prompt's formatting instruction inside its thinking ("final answer in `\boxed{}`"). In the \(n=24\) sweep (512 tokens) **no config—base included—produces a single non-empty `\boxed{}`** (0/24 everywhere), and a correct-answer check against the gold labels (`loop_edit/boxed_correct.py`) is likewise 0/24 for every config. In the 4096-token smoke runs, 10/25 base and 8/25 edited generations match the regex, but only 2/25 (base) and 1/25 (edited) contain a non-empty boxed answer and each of those is correct. Reported boxed rates, `finished_clean` (which requires a boxed match) and the boxed terms of the composite score therefore reflect prompt echo, not task success. We keep the early tables for transparency but do not base any claim on them. **Code fix:** `has_boxed` in `loop_edit/metrics.py` now counts only a *non-empty* `\boxed{...}` appearing *after* `</think>` (`boxed_version` 2; tests in `tests/test_metrics.py`). Previously saved rows and reports keep their legacy values (`boxed_version` 1) and were not recomputed. Applying the new rule to the saved 4096-token XPU generations gives 1/25 (base) and 0/25 (edited) real final answers, versus 10/25 and 8/25 under the legacy regex; the "2/25 vs 1/25 non-empty boxed" figures above count non-empty boxed answers anywhere in the text, including inside the reasoning.
2. **Exit-rate / hit-cap cannot discriminate at these budgets.** Under 512 tokens the base model hits the cap on every prompt and essentially never closes `</think>` (0 of 456 sweep generations across all configs and seeds reach a final answer; the 11 that emit `</think>` at all are degenerate generations from {23,22}-containing edits, none followed by a boxed answer), so "did the model exit the loop" is not observable. A correct-boxed-answer metric inherits this: it requires the model to finish reasoning, which does not happen inside the budget. Raising the budget (we did 4096 on XPU) gives a handful of finishes, far too few for a comparison at \(n=25\).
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

On fresh problems the frozen {21,20} edit is *worse* than base on score, early-repeat rate, no-repeat rate and 8-gram severity (the `boxed` column is not a valid signal, §4.4). The apparent n=8 improvement was selection on a tiny, noisy set (a winner's-curse effect over ~7 candidates), not a robust effect. The one result that replicates across both sweeps and both subsets is that editing layers 23/22 is harmful (a later pre-registered control, §6, confirms the α=8 harm is specific to our direction: a random direction on the same columns does not reproduce it).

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

Seed-to-seed sd of the *base* composite (≈0.29) is larger than any base-vs-{21,20} or base-vs-{18,19} gap, and the original seed happened to be the most favorable draw for the base (−0.81 vs ≈−1.37 on the other three). This is why single-seed comparisons were unstable. Pooled paired cluster bootstrap (resample the 24 prompts with replacement, keep all four seeds' generations for each drawn prompt, pair edit with base on the same prompts, 20,000 draws; `loop_edit/pooled_bootstrap.py`, `sweep24/pooled_bootstrap_report.json`), edit minus base:

| Config (α=8, k=64) | Δ score [95% CI] | Δ score, no boxed [95% CI] | Δ early_repeat [95% CI] | Δ mean_max_8gram [95% CI] | Δ first_repeat [95% CI] |
| --- | --- | --- | --- | --- | --- |
| L21–20 | −0.02 [−0.15, +0.11] | 0.00 [−0.13, +0.12] | −0.01 [−0.07, +0.05] | +0.4 [+0.04, +0.9] | −1 [−21, +17] |
| L18–19 | +0.05 [−0.06, +0.16] | +0.03 [−0.07, +0.14] | −0.03 [−0.07, +0.01] | +0.3 [−0.2, +0.8] | −9 [−37, +18] |
| L23–22 | **−5.66 [−6.84, −4.51]** | **−5.63 [−6.81, −4.49]** | **+0.13 [+0.04, +0.21]** | **+104 [+82, +127]** | **−122 [−158, −88]** |

Reading this table (intervals are uncorrected; see the multiple-comparisons paragraph below): (i) **23/22 is harmful**, on every loop-structure metric at the nominal level and, after correction, on score, 8-gram severity and first-repeat index (the early-repeat interval then just touches zero). (ii) **{21,20} and {18,19} are indistinguishable from base**, now with tight intervals: the 95% CI on the early-repeat rate difference is about ±6 percentage points (base rate ≈0.8), so an improvement larger than roughly 7 points is excluded for {21,20}, and the score interval upper bound (+0.11) excludes the +0.27 gap seen at \(n=8\). (iii) Small residual signals should not be over-read: {21,20} shows a slightly higher max-8-gram count (+0.4 on a base of ≈3.3, CI lower bound +0.03), and {18,19} a slightly lower early-repeat rate (−3 points, CI touching zero); with several metrics and configs examined, neither is more than suggestive, and the {21,20} 8-gram signal does not survive the correction below. **Multiple comparisons.** The pooled table reports 3 configs × 6 metrics = 18 comparisons against base (score, score without boxed terms, early-repeat, no-repeat, max-8-gram, first-repeat), and the configs themselves came from selection among ~7 candidates in the earlier sweeps. The 95% intervals above are therefore uncorrected. Bonferroni-adjusted intervals (α = 0.05/18, i.e. 99.7% intervals, same bootstrap draws; conservative because the metrics are strongly correlated) are:

| Config | Δ score | Δ early_repeat | Δ mean_max_8gram | Δ first_repeat |
| --- | --- | --- | --- | --- |
| L21–20 | [−0.23, +0.18] | [−0.10, +0.08] | [−0.08, +1.15] | [−33, +26] |
| L18–19 | [−0.12, +0.22] | [−0.10, +0.03] | [−0.38, +1.19] | [−50, +33] |
| L23–22 | **[−7.58, −3.99]** | [−0.010, +0.260] | **[+72, +141]** | **[−177, −71]** |

The {23,22} score, 8-gram and first-repeat effects survive this correction with large margin (their effect sizes are many interval-widths from zero), while its early-repeat interval now just touches zero—the early-repeat rate saturates at 1.00 for several seeds, so it is the least informative of the metrics here. Nothing for {21,20} or {18,19} is distinguishable from zero after correction, including the marginal {21,20} 8-gram signal. The correction therefore removes the small residual signals and leaves the headline conclusions unchanged. The interval widths reflect prompt-level variability with 24 prompts, which more seeds cannot reduce further; narrowing them more requires more prompts.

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
| Method (final) | Wanda-style [14] \(\lvert W\rvert\cdot a\) scores on `gate_proj` from 12 GSM8K calibration forwards; delete lowest 0.1% of gate weights |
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

**Dose-response and random-direction control.** *Pilot (exploratory; 12 prompts, one seed, one random draw).* For `{23,22}` mean log1p(max 8-gram count) rises with α (α=2/4/8/12: 1.53/1.82/3.75/4.58; base 1.43); a random unit direction on the same columns with the same scale term gave 1.44 at α=4 and 3.88 at α=12 (u − random at α=12: +0.70, CI [−0.87, +2.19]). `{21,20}` at α=12 was near base (1.56). Data: `loop_edit/results/dose_response/`.
*Confirmatory (pre-registered before generation: `docs/dose-response-confirmatory-prereg.md`; 24 prompts × 3 sampling seeds, fresh random direction per seed; `loop_edit/results/dose_powered/`).* Arm means of log1p(max 8-gram): base 1.48; u α=4 1.62; random α=4 1.49; u α=8 4.01; random α=8 1.74. **Primary (u − random, α=8): +2.27, 95% CI [+1.96, +2.58], Holm p < 10⁻³; per-replicate +2.30/+2.34/+2.18.** Secondary (α=4): +0.12, CI [−0.01, +0.27], Holm p=0.11. Versus base: u α=8 +2.53 [+2.20, +2.84]; random α=8 +0.26 [+0.07, +0.49] (nominal); u α=4 +0.14 [+0.02, +0.27] (nominal). So at α=8 the harm is large, consistent across replicates and specific to the direction u: a random direction of the same norm on the same columns reproduces under a tenth of it. The pilot's α=12 comparability is therefore best read as saturation or generic damage at very large α from a single random draw; we do not claim specificity at α=12 and we did not rerun it. Limits: one model, 24 prompts (the same prompts as the sweeps, not used to select anything here), three random draws, one random-direction family, 512-token cap, repetition metric only. It says the edit does harm that a random edit does not; it says nothing about loop exit, correctness or long budgets.

**Relation to published positive results.** Our null result should not be read as a failed replication of the Astra edit. We did not test the published checkpoint, we evaluated a different (self-derived) edit on different layers, and we measured repetition under a 512-token cap rather than finish-and-correct accuracy at 32k tokens. If, as [6–8] suggest, the published gains come from a near-constant bias along a loop direction that matters when the model can actually finish thinking, then a short-cap repetition metric is the wrong instrument for it, and a negative result here is expected whether or not the edit works at long budgets. A fair test of our own edit would need long generation budgets (and hence substantially more compute), a correctness metric, and a random-edit control; we leave this to future work.

**Direction quality.** With almost no clean finishes under CPU caps, we used early vs late windows instead of pre-`</think>` states. That proxy can mix “still reasoning” with “about to close,” and may explain why edits delay or thin loops more than they lead to finished answers—and under our caps almost no generation produces a real answer at all (§4.4).

**Smoke protocol / hardware.** Discovery and the first smoke used CPU caps of 512–1024. We later re-ran the frozen edit on Intel Arc 140V (**XPU**, not CUDA) at max-new 4096. Hit-caps stay near 1.0 even with the longer budget; the metric that still moves usefully on XPU is mainly first-repeat index, while 8-gram severity does **not** improve (boxed counts are prompt echo and carry no signal, §4.4). The earlier “CPU-only” limitation is outdated for smoke hardware, but NVIDIA CUDA remains unavailable on this host.

**Deletion Tuning.** Without GPU verl, we could not match paper GRPO. Our delivered mask is a sparse Wanda-style delete on `gate_proj` calibrated on our GSM8K forwards (0.021% of model weights). On a 16-problem probe the masked model did **not** beat base reward—honest negative/null under this protocol. The artifact still demonstrates end-to-end “our mask” export in the upstream bitmap format.

**Boxed rate and grading.** The legacy boxed rate (regex anywhere; §4.4) is a weak metric for a model that rarely finishes: it counts empty `\boxed{}` mentions inside reasoning (§5.4.1), and differences of 0.04–0.08 at \(n=25\) are far below the ≈0.25 detectable effect. We therefore make no claim that the edit changes boxed rate in either direction. The committed XPU math-verify row (0.00) did not reproduce when the same generations were re-graded (§5.4); we report the re-graded values and flag the original as unverified.

**Sample sizes and noise.** Diagnose 20 / sweep 24 (initially 8) / smoke 25, one sampled generation per prompt at one seed. With one seed, early-repeat rates move in steps of ~4 points at \(n=24\) and score differences of ~0.1 were within noise; pooling four seeds (§5.3.3) narrows the {21,20} and {18,19} score differences to about ±0.15, but intervals are still limited by having only 24 prompts. The base model hits the token cap on essentially every prompt (hit-cap 1.00, finished-clean 0.00), which leaves the composite score little room to separate configs. The robust takeaway is the negative one: 23/22 edits are harmful at α=8 (and, per the pre-registered control in the next paragraph, specific to our direction at that α), and no tested edit shows a benefit over base.

**Selection procedure.** Choosing the best of ~7 configs on 8 problems with one sample each is a high-variance selection; our own re-run shows the selected winner regressing to (below) base on fresh problems. Future selection should use more prompts, multiple seeds per prompt, and a confirmation set not used for the choice. Seed-to-seed sd of the base score (≈0.29) exceeded the effect sizes the \(n=8\) sweep was selecting on.

---

## 7. Conclusion

We derived a thinking-loop weight edit and a deletion mask from our own rollouts and a short train. The loop edit we froze from an \(n=8\) sweep (**`down_proj` on layers 21 and 20, α=8, k=64**) does not hold up: at \(n=24\), and on 16 fresh problems in particular, it does not beat the unedited base, nor does any other tested layer set or α; with four sampling seeds pooled, its difference from base is −0.02 in score [−0.15, +0.11], i.e. no meaningful effect on the loop-structure metrics we can measure. This is a statement about repetition behavior under a 512-token cap only: our protocol cannot observe loop exit or answer correctness (§4.4), so it neither supports nor contradicts published long-budget gains for the Astra edit, which we did not test. A paired analysis of the 25-problem XPU smoke set likewise finds no base-vs-edited difference distinguishable from zero (§5.4.1). The robust finding is negative: editing the gap-top layers 23/22 at α=8–12 makes loops much worse, and a pre-registered control (24 prompts × 3 seeds, fresh random directions; §6) shows that at α=8 this is specific to our direction rather than generic rank-one damage (u − random +2.27 in log1p max-8-gram, CI [+1.96, +2.58]). At α=12 a one-draw pilot found a random direction comparably harmful, so we claim direction-specificity only at α=8. The harm is of the opposite sign to the intended effect: we have no evidence of any improvement. Deletion Tuning yields our own packbits mask with reported delete fraction and tiny-set behavior. The central methodological point stands: **measure your edit; do not paste a published tensor into the discovery loop.**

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

## Appendix C — Qualitative examples

Full excerpts, selection rule and an aggregate table are in `docs/qualitative_examples.md` (generated by `loop_edit/make_qualitative.py` from the saved generations). Summary:

- **Example A (first prompt of the sweep set, seed 100; no selection).** Base and edited-{21,20} generations both spend the 512 tokens re-reading the problem ("Wait, let's re-check…") with first 8-gram repeats around token 380–435 and max 8-gram counts of 4 each; neither finishes. The {23,22} generation degenerates into a starred word-by-word echo (`*in* *his* *field* …`, max 8-gram count 206) and ends early at 439 tokens.
- **Example B (largest {23,22}-vs-base max-8-gram gap among 96 prompt–seed pairs, chosen deliberately as an extreme).** Base re-reads an ambiguous sentence (max 8-gram count 4); {23,22} collapses within ~70 tokens into a run of zeros (max count 443); and {21,20}, on the same prompt, falls into a verbatim loop of its own (`Bear $n$: Price = $4.00. …`, max count 17), i.e. the {21,20} edit does not prevent loops here.
- **Aggregate backstop (all 24 prompts × 4 seeds = 96 generations per config).** A degenerate run (max 8-gram count ≥ 50) occurs in 53/96 {23,22} generations versus 0/96 for base, {21,20} and {18,19}; a first 8-gram repeat within 100 tokens occurs in 11/96 {23,22} generations versus 0/96, 0/96 and 1/96. The base, {21,20} and {18,19} configurations produce the same kind of loops (re-reading and restating) at similar rates (no repeat in 14/96, 15/96 and 17/96 generations).

These excerpts are illustrations, not evidence by themselves; the quantitative claims rest on §5.3.

## Appendix D — Reproducibility commands

```bash
PYTHONPATH=weight-edits python -m loop_edit.run_phase1 --reuse-diagnose ...
PYTHONPATH=weight-edits python -m loop_edit.sweep_layers --alpha 8 --k 64 --max-new 512
# n=24 rerun (directions.npz is committed; regeneration is optional):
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

---

## References

Entries marked † were verified against the arXiv abstract page during preparation of this draft; we read abstracts only, not full texts. Entries marked ‡ could not be located and must be completed or replaced before submission.

1. ‡ Takehi et al. (MIT CSAIL), 2026. Weight-space programming with GPT-6 Astra (Qwen3.5-0.8B loop edit). No arXiv identifier found; public write-ups describe it as a lab blog post. Checkpoint: `RikiyaT/Qwen3.5-0.8B-weight-space-programming` (Hugging Face).
2. ‡ Xu. CLC / CLC-sel closed-form loop-closure edit. Source not located in this session; citation to be completed.
3. † A. Arditi, O. Obeso, A. Syed, D. Paleka, N. Panickssery, W. Gurnee, N. Nanda. Refusal in Language Models Is Mediated by a Single Direction. NeurIPS 2024. arXiv:2406.11717.
4. † J. Lu, Z. Yang, M. Lasby, T. Pote, Y. Ioannou, M. Ren. The Surprising Effectiveness of Deleting Weights in LLM Post-Training. arXiv:2611.10866, 2026.
5. † S. Koltcov, V. Ignatenko, A. Surkov, R. A. Ramadan. Scalpel and Brush: Pruning and Targeted Weight Editing of a Small Language Model by a Single LLM Agent. arXiv:2611.33426, 2026.
6. † T. O. Cochran. How Much of a Weight-Space Edit's Gain Does an Inference Configuration Recover? A Preregistered Check on Qwen3.5-0.8B. arXiv:2612.05890, 2026.
7. † M. Fischetti. Just sort it! A note on the LP behind rank-one anti-loop edits. arXiv:2611.21432, 2026.
8. † H. Syed. A Bias in Disguise: Tiny Gradient Edits Stop a Small Language Model's Thinking Loops and Complement a Frontier Model's Weight Edit. arXiv:2611.33133, 2026.
9. † S. Kundu. Same Fix, Different Weights: Replicating Weight-Space Programming with Claude. arXiv:2611.20953, 2026.
10. † J. Hu, C. Tang, W. Li, H. Zhu, C.-M. Feng, Q. Zhang, Y. Chen, M. Hu. Exploring Weight-Space Programming: Capabilities, Generalization, and Limitations. arXiv:2611.09382, 2026.
11. † K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, et al. Training Verifiers to Solve Math Word Problems (GSM8K). arXiv:2110.14168, 2021.
12. † D. Hendrycks, C. Burns, S. Kadavath, A. Arora, et al. Measuring Mathematical Problem Solving With the MATH Dataset. arXiv:2103.03874, 2021.
13. † H. Lightman, V. Kosaraju, Y. Burda, H. Edwards, et al. Let's Verify Step by Step (MATH-500 split). arXiv:2305.20050, 2023.
14. † M. Sun, Z. Liu, A. Bair, J. Z. Kolter. A Simple and Effective Pruning Approach for Large Language Models (Wanda). arXiv:2306.11695, 2023.
15. † Z. Shao, P. Wang, Q. Zhu, R. Xu, et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO). arXiv:2402.03300, 2024.
16. † C. Liu, X. Chen, Y. Weng, F. Tu, S. Manoharan. AWE-bench: Evaluating How Reliably LLM Agents Edit Language Model Weights. arXiv:2612.06726, 4 Dec 2026. (Full text read, including the random-direction control in Appendix A; the numbers quoted in §2 are from it.)
17. † N. Koenigstein. Weight-Space Programming: Can AI Agents Improve Without Training? O'Reilly Radar, 16 Dec 2026. https://www.oreilly.com/radar/weight-space-programming-can-ai-agents-improve-without-training/ (Page read in full; a magazine article reporting single-run experiments, not peer reviewed.)
