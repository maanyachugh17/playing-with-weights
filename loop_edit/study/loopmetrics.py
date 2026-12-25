"""Loop detection that separates verbatim loops from long-but-progressing reasoning.

The legacy metric (`metrics.first_ngram_repeat_at`, threshold 3) fires on almost
every thinking-mode trace — reasoning naturally reuses phrases like
"Let's check the wording again." — so base and edited models both score
early_repeat_rate = 1.0 and the metric cannot discriminate.

Here we instead compute a *repeat profile*: for each token position i, whether
the n-gram starting at i already occurred earlier in the sequence. Averaged over
windows, verbatim loops sit near 1.0 while progressing reasoning stays well
below. A trajectory is labelled by its terminal state:

  finished            stopped before the cap (EOS)
  verbatim_loop       hit the cap with a sustained high-repeat tail
  truncated_progress  hit the cap but the tail is still mostly novel text
                      ("rumination" / long reasoning, not a loop)

and a `loop_onset` (token index where the terminal high-repeat run begins).
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass

import numpy as np

FINISHED = "finished"
LOOP = "verbatim_loop"
TRUNC = "truncated_progress"


def repeated_mask(token_ids: list[int], n: int = 8) -> np.ndarray:
    """mask[i] = 1 if the n-gram starting at i occurred at some j < i. Length L-n+1."""
    L = len(token_ids)
    if L < n:
        return np.zeros(0, dtype=np.float64)
    seen: set[tuple[int, ...]] = set()
    out = np.zeros(L - n + 1, dtype=np.float64)
    for i in range(L - n + 1):
        g = tuple(token_ids[i : i + n])
        if g in seen:
            out[i] = 1.0
        else:
            seen.add(g)
    return out


def repeat_profile(token_ids: list[int], n: int = 8, window: int = 256, stride: int = 128) -> list[dict]:
    """Windowed repeat fraction. Each entry: {start, end, repeat_frac, compress_ratio}."""
    mask = repeated_mask(token_ids, n)
    ids = np.asarray(token_ids, dtype=np.int32)
    out = []
    if len(mask) == 0:
        return out
    start = 0
    while start < len(mask):
        end = min(start + window, len(mask))
        if end - start < window // 2 and out:
            break
        chunk = ids[start : start + window].tobytes()
        ratio = len(zlib.compress(chunk, 6)) / max(len(chunk), 1)
        out.append(
            {
                "start": start,
                "end": end,
                "repeat_frac": float(mask[start:end].mean()),
                "compress_ratio": float(ratio),
            }
        )
        start += stride
    return out


def repeat_frac_at(token_ids: list[int], pos: int, n: int = 8, window: int = 256) -> float | None:
    """Repeat fraction in [pos, pos+window), or None if the sequence is shorter."""
    if len(token_ids) < pos + window:
        return None
    mask = repeated_mask(token_ids[: pos + window + n - 1], n)
    return float(mask[pos : pos + window].mean())


@dataclass
class Trajectory:
    label: str
    n_tokens: int
    loop_onset: int | None
    tail_repeat_frac: float
    max_repeat_frac: float
    mean_repeat_frac: float
    transient_loop: bool  # a high-repeat window occurred but the tail recovered

    def to_dict(self) -> dict:
        return asdict(self)


def classify(
    token_ids: list[int],
    max_new_tokens: int,
    n: int = 8,
    window: int = 256,
    stride: int = 128,
    tau: float = 0.75,
    sustain: int = 2,
) -> Trajectory:
    """Label a generation by terminal state. `tau` is the loop repeat-fraction threshold;
    the last `sustain` windows must all be >= tau for a verbatim loop."""
    L = len(token_ids)
    prof = repeat_profile(token_ids, n=n, window=window, stride=stride)
    fracs = [p["repeat_frac"] for p in prof]
    tail = fracs[-1] if fracs else 0.0
    mx = max(fracs) if fracs else 0.0
    mean = float(np.mean(fracs)) if fracs else 0.0

    tail_run = 0
    for f in reversed(fracs):
        if f >= tau:
            tail_run += 1
        else:
            break
    onset = prof[len(prof) - tail_run]["start"] if tail_run else None

    if L < max_new_tokens:
        label = FINISHED
        onset = None
    elif tail_run >= min(sustain, len(fracs)) and tail_run > 0:
        label = LOOP
    else:
        label = TRUNC
        onset = None
    transient = (mx >= tau) and label != LOOP
    return Trajectory(label, L, onset, tail, mx, mean, transient)


def position_matched(
    groups: dict[str, list[list[int]]],
    positions: list[int],
    n: int = 8,
    window: int = 256,
) -> dict[str, dict[int, dict]]:
    """Repeat fraction at the same absolute token positions, per group.

    Only sequences still alive at a position contribute (avoids comparing a loop
    tail at token 3800 with the opening of a short successful solution).
    """
    out: dict[str, dict[int, dict]] = {}
    for name, seqs in groups.items():
        out[name] = {}
        for p in positions:
            vals = [v for v in (repeat_frac_at(s, p, n, window) for s in seqs) if v is not None]
            out[name][p] = {
                "n_alive": len(vals),
                "mean": float(np.mean(vals)) if vals else None,
                "median": float(np.median(vals)) if vals else None,
            }
    return out


def matched_windows(
    trajs: list[Trajectory],
    lengths: list[int],
    window: int = 64,
    max_per_row: int = 4,
) -> list[dict]:
    """Contrast windows for direction estimation at equivalent token positions.

    For each verbatim-loop row, take up to `max_per_row` windows inside its loop
    (`label=loop`). For each such window, pick a control window at the *same
    absolute start* from a row that is not looping there (finished/progressing
    rows long enough, or a loop row before its onset). If none exists, fall back
    to the same row's pre-onset window ending at the onset. Returns
    [{row, start, end, label, pair}] where `pair` links loop/control windows.
    """
    out: list[dict] = []
    pair = 0
    for i, t in enumerate(trajs):
        if t.label != LOOP or t.loop_onset is None:
            continue
        starts = np.linspace(t.loop_onset, lengths[i] - window, num=max_per_row).astype(int)
        for s in sorted(set(int(x) for x in starts)):
            if s < t.loop_onset or s + window > lengths[i]:
                continue
            ctrl = None
            for j, tj in enumerate(trajs):
                if j == i:
                    continue
                not_looping_here = tj.label != LOOP or (tj.loop_onset is not None and s + window <= tj.loop_onset)
                if not_looping_here and lengths[j] >= s + window:
                    ctrl = (j, s)
                    break
            if ctrl is None:
                if t.loop_onset < window:
                    continue
                ctrl = (i, t.loop_onset - window)
            out.append({"row": i, "start": s, "end": s + window, "label": "loop", "pair": pair})
            out.append({"row": ctrl[0], "start": ctrl[1], "end": ctrl[1] + window, "label": "control", "pair": pair})
            pair += 1
    return out
