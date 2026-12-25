"""Robust GSM8K-style answer grading.

The legacy path (`evaluate.try_math_verify`) calls math_verify.parse on a bare
gold string like "5250"; when math_verify is installed that can return an empty
parse and grade every answer wrong. Here we compare numerically first and use
math_verify only as a fallback with `$...$`-wrapped inputs.
"""

from __future__ import annotations

import re


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, handling nested braces."""
    idx = text.rfind("\\boxed")
    while idx != -1:
        j = text.find("{", idx)
        if j == -1:
            return None
        depth, k = 0, j
        while k < len(text):
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
                if depth == 0:
                    return text[j + 1 : k].strip()
            k += 1
        idx = text.rfind("\\boxed", 0, idx)
    return None


def gsm8k_gold(answer: str | None) -> str | None:
    if not answer or "####" not in answer:
        return None
    return answer.split("####")[-1].strip()


_NUM = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def to_number(s: str | None) -> float | None:
    if s is None:
        return None
    t = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "")
    t = re.sub(r"\\text\{[^}]*\}", "", t)
    t = re.sub(r"\\(?:,|!|;|quad)", "", t)
    frac = re.fullmatch(r"\s*-?\\d?frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}\s*", t)
    if frac:
        try:
            return float(frac.group(1)) / float(frac.group(2))
        except (ValueError, ZeroDivisionError):
            return None
    nums = _NUM.findall(t)
    if len(nums) != 1:
        return None
    try:
        return float(nums[0].replace(",", ""))
    except ValueError:
        return None


def grade(text: str, answer: str | None) -> bool | None:
    """True/False if gradable (GSM8K gold present), None otherwise. No boxed → False."""
    gold = gsm8k_gold(answer)
    if gold is None:
        return None
    pred = last_boxed(text or "")
    if pred is None:
        return False
    a, b = to_number(pred), to_number(gold)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-6 * max(1.0, abs(b))
    try:
        from math_verify import parse, verify  # type: ignore

        return bool(verify(parse(f"${gold}$"), parse(f"${pred}$")))
    except Exception:
        return re.sub(r"\s+", "", pred) == re.sub(r"\s+", "", gold)
