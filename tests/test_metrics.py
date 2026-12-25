from loop_edit.metrics import GenMetrics, boxed_contents, has_boxed, score_generation


def test_prompt_echo_is_not_an_answer():
    echo = "Format: final answer in `\\boxed{}`.\n2. Let me think... (still reasoning)"
    assert not has_boxed(echo)
    assert not has_boxed(echo + "</think>\nThe answer is: ")


def test_empty_boxed_after_think_does_not_count():
    assert not has_boxed("reasoning</think>\n\\boxed{}")
    assert not has_boxed("reasoning</think>\n\\boxed{  }")


def test_nonempty_boxed_after_think_counts_even_if_model_rambles_after():
    assert has_boxed("reasoning</think>\nSo \\boxed{\\frac{14}{3}}. blah blah blah")


def test_boxed_inside_thinking_only_does_not_count():
    assert not has_boxed("so the answer is \\boxed{5}, wait, let me recheck")
    assert has_boxed("so the answer is \\boxed{5}", require_think_close=False)


def test_brace_matching():
    assert boxed_contents("\\boxed{\\frac{1}{2}} and \\boxed{3}") == ["\\frac{1}{2}", "3"]


def test_score_generation_marks_version_and_finished_clean():
    m = score_generation("r</think>\\boxed{4}", list(range(10)), max_new_tokens=512)
    assert m.has_boxed and m.finished_clean and m.boxed_version == 2


def test_legacy_rows_load_with_version_1():
    legacy = dict(n_tokens=512, hit_cap=True, has_boxed=True, max_8gram_count=3,
                  early_repeat=True, finished_clean=False, first_repeat_at=100)
    assert GenMetrics(**legacy).boxed_version == 1
