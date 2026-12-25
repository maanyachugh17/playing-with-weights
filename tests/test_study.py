"""Torch-free tests for loop_edit.study (python -m pytest tests)."""

import numpy as np
import pytest

from loop_edit.study import conditions as C
from loop_edit.study.grading import grade, last_boxed, to_number
from loop_edit.study.loopmetrics import FINISHED, LOOP, TRUNC, classify, matched_windows, repeated_mask
from loop_edit.study.stats import mcnemar_exact, paired_rate_diff, rankdata, spearman

rng = np.random.default_rng(0)


def novel(n, start=0):
    return list(range(start, start + n))


def looped(prefix, period, total):
    cyc = list(range(10_000, 10_000 + period))
    out = novel(prefix)
    while len(out) < total:
        out += cyc
    return out[:total]


# ---------------------------------------------------------------- loop metrics


def test_repeated_mask_basic():
    m = repeated_mask([1, 2, 3, 1, 2, 3, 1, 2], n=3)
    assert m.tolist() == [0, 0, 0, 1, 1, 1]


def test_classify_terminal_states():
    cap = 2048
    assert classify(novel(500), cap).label == FINISHED
    assert classify(novel(cap), cap).label == TRUNC
    t = classify(looped(1000, 37, cap), cap)
    assert t.label == LOOP
    assert 900 <= t.loop_onset <= 1100


def test_classify_transient_loop_recovers():
    cap = 3000
    seq = novel(800) + looped(0, 29, 600) + novel(cap - 1400, start=50_000)
    t = classify(seq, cap)
    assert t.label == TRUNC and t.transient_loop


def test_matched_windows_position_matched():
    cap = 2048
    seqs = [looped(1200, 41, cap), novel(cap), novel(1600)]
    trajs = [classify(s, cap) for s in seqs]
    wins = matched_windows(trajs, [len(s) for s in seqs], window=64)
    assert wins
    for a, b in zip(wins[::2], wins[1::2]):
        assert a["label"] == "loop" and b["label"] == "control" and a["pair"] == b["pair"]
        assert a["row"] == 0
        if b["row"] != a["row"]:
            assert b["start"] == a["start"]  # equivalent absolute position
        assert b["end"] <= len(seqs[b["row"]])


def test_matched_windows_falls_back_to_pre_onset():
    cap = 2048
    seqs = [looped(1200, 41, cap)]
    trajs = [classify(s, cap) for s in seqs]
    wins = matched_windows(trajs, [cap], window=64)
    ctrl = [w for w in wins if w["label"] == "control"]
    assert ctrl and all(w["end"] <= trajs[0].loop_onset for w in ctrl)


# ---------------------------------------------------------------- stats


def test_rank_and_spearman():
    assert rankdata([10, 20, 20, 30]).tolist() == [1, 2.5, 2.5, 4]
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_mcnemar():
    r = mcnemar_exact([0] * 10, [1] * 10)
    assert r["n01"] == 10 and r["p"] == pytest.approx(2 / 2**10)
    assert mcnemar_exact([1, 0], [1, 0])["p"] == 1.0


def test_paired_rate_diff_sign():
    d = paired_rate_diff([1] * 20, [0] * 20)
    assert d["diff"] == pytest.approx(-1.0)


# ---------------------------------------------------------------- conditions


def W_and_u(d=32, n=128):
    return rng.standard_normal((d, n)), rng.standard_normal(d)


def test_norm_matched_controls():
    W, u = W_and_u()
    t = C.layer_edit(C.Condition("targeted", (3,), 8.0, 16), 3, W, u)
    for kind in ("rand_dir", "rand_cols"):
        e = C.layer_edit(C.Condition(kind, (3,), 8.0, 16, ctrl_seed=1), 3, W, u)
        assert e["meta"]["edit_fro_norm"] == pytest.approx(t["meta"]["edit_fro_norm"], rel=1e-9)
    rd = C.layer_edit(C.Condition("rand_dir", (3,), 8.0, 16), 3, W, u)
    assert abs(rd["meta"]["cos_u_true"]) < 1e-9


def test_controls_deterministic_and_seeded():
    W, u = W_and_u()
    a = C.layer_edit(C.Condition("rand_cols", (1,), 8.0, 16, ctrl_seed=0), 1, W, u)
    b = C.layer_edit(C.Condition("rand_cols", (1,), 8.0, 16, ctrl_seed=0), 1, W, u)
    c = C.layer_edit(C.Condition("rand_cols", (1,), 8.0, 16, ctrl_seed=1), 1, W, u)
    assert a["cols"].tolist() == b["cols"].tolist() != c["cols"].tolist()


def test_neg_flips_sign():
    W, u = W_and_u()
    e = C.layer_edit(C.Condition("neg", (0,), 8.0, 16), 0, W, u)
    assert e["alpha"] == -8.0


def test_targeted_matches_legacy_edit():
    torch = pytest.importorskip("torch")  # legacy module imports torch
    from loop_edit.edit import apply_edit_numpy, select_top_writers

    W, u = W_and_u()
    e = C.layer_edit(C.Condition("targeted", (0,), 6.0, 16), 0, W, u)
    legacy_cols = select_top_writers(W.T @ C.unit(u), 16)
    assert e["cols"].tolist() == legacy_cols.tolist()
    W2 = apply_edit_numpy(W, e["u"], e["cols"], e["alpha"])
    assert np.linalg.norm(W2 - W) == pytest.approx(e["meta"]["edit_fro_norm"], rel=1e-9)


def test_build_conditions_counts():
    conds = C.build_conditions([0, 1, 2], 8.0, 64, ["rand_dir", "rand_cols", "neg"], n_ctrl_seeds=2,
                               strength_layers=[1], strength_alphas=[2, 8, 16])
    sweep = [c for c in conds if c.group == "layer_sweep"]
    assert len(sweep) == 3 * (1 + 2 + 2 + 1)
    assert len({c.tag for c in conds}) == len(conds)


# ---------------------------------------------------------------- grading


def test_grading():
    gold = "blah\n#### 5,250"
    assert grade("... \\boxed{5250}", gold) is True
    assert grade("\\boxed{\\$5,250.00}", gold) is True
    assert grade("\\boxed{12} then \\boxed{5250}", gold) is True
    assert grade("\\boxed{5251}", gold) is False
    assert grade("no answer", gold) is False
    assert grade("\\boxed{3}", "no gold") is None
    assert last_boxed("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert to_number("\\frac{1}{4}") == pytest.approx(0.25)
    assert to_number("18 \\text{ dollars}") == 18
