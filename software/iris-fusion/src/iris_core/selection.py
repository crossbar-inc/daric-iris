"""Complementary frame-set selection (r3 §10; IRIS-013). Not top-N sharpness: sources are chosen for the local
appearances they add, each with a recorded reason."""

from __future__ import annotations

import numpy as np


def utility(q: np.ndarray) -> np.ndarray:
    """Non-negative per-cell utility from the bounded quality score (ineligible -> 0)."""
    return np.where(np.isfinite(q), np.clip(q, -0.45, 1.0) + 0.45, 0.0).astype(np.float32)


def select_frames(q: np.ndarray, slots: list[int], groups: dict[int, int], reference_slot: int, budget: int,
                  min_gain: float = 0.005, min_obs: int = 3) -> tuple[list[int], dict[int, str]]:
    u = utility(q)
    n = len(slots)
    idx = {s: i for i, s in enumerate(slots)}
    eligible = np.isfinite(q)
    reasons: dict[int, str] = {}
    chosen: list[int] = []

    def add(i: int, why: str) -> None:
        if i not in chosen and len(chosen) < budget:
            chosen.append(i)
            reasons[slots[i]] = why

    add(idx[reference_slot], "alignment reference")
    for g in sorted({groups.get(s, -1) for s in slots}):
        members = [i for i, s in enumerate(slots) if groups.get(s, -1) == g]
        best = max(members, key=lambda i: (float(u[i].mean()), -slots[i]))
        add(best, f"strongest representative of appearance group {g}")
    # sources that are the only useful observation for some cell
    cell_best = u.max(axis=0)
    useful = (u >= 0.5 * cell_best[None]) & (cell_best[None] > 0.45)
    only = useful.sum(axis=0) == 1
    for i in range(n):
        k = int((useful[i] & only).sum())
        if k:
            add(i, f"only useful source for {k} cell(s)")
    if n <= budget:
        # r3 §6.2/§10.1: for short recordings retain every useful DISTINCT observation. Each additional non-identical
        # observation can help the consensus even when it does not raise the per-cell maximum used by the composite.
        # Exact duplicates were collapsed upstream; geometry-ineligible frames never reach this point.
        for i in range(n):
            add(i, "additional distinct observation for the consensus (all eligible observations fit the budget)")
        return sorted(slots[i] for i in chosen), reasons
    # repeated observations so the consensus reaches min_obs where possible
    while len(chosen) < budget:
        have = eligible[chosen].sum(axis=0)
        need = (have < min_obs) & (eligible.sum(axis=0) >= min_obs)
        if not need.any():
            break
        gains = [(int((eligible[i] & need).sum()), -slots[i], i) for i in range(n) if i not in chosen]
        if not gains or gains and max(gains)[0] == 0:
            break
        g, _, i = max(gains)
        add(i, f"adds a repeated observation where {g} cell(s) had fewer than {min_obs}")
    # greedy coverage gain
    stall = 0
    total = float(u.max(axis=0).sum()) or 1.0
    while len(chosen) < budget:
        cur = u[chosen].max(axis=0)
        best_gain, best_i = -1.0, None
        for i in range(n):
            if i in chosen:
                continue
            gain = float(np.maximum(u[i] - cur, 0).sum()) / total
            if gain > best_gain or (gain == best_gain and best_i is not None and slots[i] < slots[best_i]):
                best_gain, best_i = gain, i
        if best_i is None:
            break
        if best_gain < min_gain:
            stall += 1
            if stall >= 2:
                break
        else:
            stall = 0
        add(best_i, f"marginal local-coverage gain {best_gain:.4f}")
    for s in slots:
        reasons.setdefault(s, "not selected: no material local gain within the budget")
    return sorted(slots[i] for i in chosen), reasons
