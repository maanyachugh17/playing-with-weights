"""Experimental conditions: targeted edits and matched controls.

Edit algebra (unchanged from loop_edit.edit): W' = W - α u (m ⊙ s)^T, s = W^T u.
Its Frobenius norm is |α|·||m ⊙ s||, so a random direction or random columns at
the same α would be a *smaller* perturbation and trivially "do nothing". Controls
are therefore norm-matched by default: α is rescaled so ||ΔW||_F equals the
targeted edit's at that layer. That isolates "which direction / which neurons"
from "how much weight moved".

Kinds
  targeted   u = measured loop direction, top-k writers along u
  rand_dir   u = random unit vector orthogonal to the loop direction, top-k writers along it
  rand_cols  u = loop direction, k uniformly random columns
  neg        targeted with -α (pushes *toward* the loop direction); a causal
             direction should move loop rate the other way
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np



def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / (np.linalg.norm(v) + 1e-12)


def select_top_writers(s: np.ndarray, k: int) -> np.ndarray:
    """Same rule as loop_edit.edit.select_top_writers (kept torch-free here)."""
    return np.sort(np.argsort(-np.asarray(s, dtype=np.float64))[:k].astype(np.int64))

KINDS = ("targeted", "rand_dir", "rand_cols", "neg")


@dataclass(frozen=True)
class Condition:
    kind: str
    layers: tuple[int, ...]
    alpha: float
    k: int
    ctrl_seed: int = 0
    norm_match: bool = True
    group: str = "layer_sweep"  # layer_sweep | strength | multi

    @property
    def tag(self) -> str:
        L = "-".join(map(str, self.layers))
        s = f"_s{self.ctrl_seed}" if self.kind in ("rand_dir", "rand_cols") else ""
        return f"{self.kind}_L{L}_a{self.alpha:g}_k{self.k}{s}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layers"] = list(self.layers)
        d["tag"] = self.tag
        return d


def build_conditions(
    layers: list[int],
    alpha: float,
    k: int,
    controls: list[str],
    n_ctrl_seeds: int = 2,
    strength_layers: list[int] | None = None,
    strength_alphas: list[float] | None = None,
) -> list[Condition]:
    """Identical-protocol single-layer sweep plus controls, then optional strength curves."""
    conds: list[Condition] = []
    for L in layers:
        conds.append(Condition("targeted", (L,), alpha, k))
        for kind in controls:
            if kind in ("rand_dir", "rand_cols"):
                for s in range(n_ctrl_seeds):
                    conds.append(Condition(kind, (L,), alpha, k, ctrl_seed=s))
            elif kind == "neg":
                conds.append(Condition("neg", (L,), alpha, k))
            else:
                raise ValueError(f"unknown control {kind}")
    for L in strength_layers or []:
        for a in strength_alphas or []:
            if a == alpha:
                continue
            conds.append(Condition("targeted", (L,), a, k, group="strength"))
            if "rand_dir" in controls:
                conds.append(Condition("rand_dir", (L,), a, k, ctrl_seed=0, group="strength"))
    return conds


def write_vector(W: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.asarray(W, dtype=np.float64).T @ unit(u)


def edit_norm(W: np.ndarray, u: np.ndarray, cols: np.ndarray, alpha: float) -> float:
    s = write_vector(W, u)
    return float(abs(alpha) * np.linalg.norm(s[np.asarray(cols, dtype=np.int64)]))


def random_orthogonal_unit(u: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = unit(u)
    r = rng.standard_normal(u.shape[0])
    r -= (r @ u) * u
    return unit(r)


def layer_edit(
    cond: Condition,
    layer: int,
    W: np.ndarray,
    u_true: np.ndarray,
    model_seed: int = 0,
) -> dict:
    """Return {layer, u, cols, alpha, meta} for one layer of a condition.

    W is down_proj.weight as numpy (d_model, d_ff).
    """
    W = np.asarray(W, dtype=np.float64)
    u_true = unit(u_true)
    s_true = W.T @ u_true
    cols_true = select_top_writers(s_true, cond.k)
    target_norm = edit_norm(W, u_true, cols_true, cond.alpha)
    rng = np.random.default_rng([model_seed, layer, cond.ctrl_seed, KINDS.index(cond.kind)])

    if cond.kind in ("targeted", "neg"):
        u, cols = u_true, cols_true
    elif cond.kind == "rand_dir":
        u = random_orthogonal_unit(u_true, rng)
        cols = select_top_writers(W.T @ u, cond.k)
    elif cond.kind == "rand_cols":
        u = u_true
        cols = np.sort(rng.choice(W.shape[1], size=cond.k, replace=False)).astype(np.int64)
    else:
        raise ValueError(cond.kind)

    alpha = cond.alpha
    if cond.kind in ("rand_dir", "rand_cols") and cond.norm_match:
        raw = edit_norm(W, u, cols, 1.0)
        alpha = target_norm / raw if raw > 0 else 0.0
    if cond.kind == "neg":
        alpha = -cond.alpha

    s = W.T @ u
    meta = {
        "edit_fro_norm": edit_norm(W, u, cols, alpha),
        "targeted_fro_norm": target_norm,
        "rel_fro_norm": edit_norm(W, u, cols, alpha) / (np.linalg.norm(W) + 1e-12),
        "cos_u_true": float(u @ u_true),
        "col_overlap_true": len(set(cols.tolist()) & set(cols_true.tolist())) / max(cond.k, 1),
        "s_topk_mass": float(np.maximum(s[cols], 0).sum()),
        "effective_alpha": float(alpha),
    }
    return {"layer": layer, "u": u, "cols": cols, "alpha": float(alpha), "meta": meta}


@dataclass
class ConditionResult:
    condition: dict
    edits_meta: list[dict]
    nll: dict | None = None
    rows: list[dict] = field(default_factory=list)
