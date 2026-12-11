"""Observed order-statistic consensus with exact source identity (r3 §11; I02, I05, I06; IRIS-007).

For each output pixel with n >= min_observations eligible observations sorted v[0] <= ... <= v[n-1]:

    k = (n - 1) // 2          # lower observed median when n is even
    value = v[k]
    source = earliest decoded ordinal among eligible observations whose value == v[k]

The tie rule picks the earliest ordinal among *all* eligible sources holding the selected value, not the k-th entry
of a (value, ordinal) sort. The two differ when equal values straddle position k.

Implementation: per row block, each eligible observation becomes an int32 key ``value << 16 | slot``. Slots are
dense in ascending decoded ordinal, so key order is (value, ordinal). Ineligible entries get a sentinel above every
real key. After one sort along the observation axis, ``v[k]`` is read at position k and the earliest ordinal with
that value is read at the first position whose key reaches ``value << 16``. Only integer samples are moved; no
averaging can occur.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from .models import INVALID_SLOT, OutputGeometry
from .render_source import source_window

_SENTINEL = np.int32(np.iinfo(np.int32).max)
Rect = tuple[int, int, int, int]  # x0, y0, x1, y1 in output coordinates, half-open


@dataclasses.dataclass(frozen=True)
class ConsensusEligibility:
    """Which observations may vote (r3 §11.1). ``slots`` must already be exact-duplicate representatives."""

    slots: tuple[int, ...]
    offsets: dict[int, tuple[int, int]]
    excluded_rects: dict[int, tuple[Rect, ...]] = dataclasses.field(default_factory=dict)
    validated_slots: frozenset[int] = frozenset()
    appearance_groups: dict[int, int] = dataclasses.field(default_factory=dict)
    min_observations: int = 3

    def __post_init__(self) -> None:
        if list(self.slots) != sorted(set(self.slots)):
            raise ValueError("eligible slots must be unique and ascending (ascending decoded ordinal)")
        if self.min_observations < 3:
            raise ValueError("consensus requires at least three observations (r3 §11.1)")
        missing = [s for s in self.slots if s not in self.offsets]
        if missing:
            raise ValueError(f"eligible slots without applied offsets: {missing}")


@dataclasses.dataclass
class ConsensusResult:
    image: np.ndarray            # uint8; 0 where invalid
    slot_map: np.ndarray         # uint16; 65535 where invalid
    valid: np.ndarray            # bool
    sample_count: np.ndarray     # uint16 eligible observations per pixel
    validated_count: np.ndarray  # uint8 contributing validated/reference frames
    group_count: np.ndarray      # uint16 distinct appearance groups among eligible observations
    spread: np.ndarray           # float32 p90 - p10 (nearest rank) of eligible values; NaN where count < 3
    support_boundaries: np.ndarray  # bool: eligible count differs from a 4-neighbour


def _excluded_mask(rects: tuple[Rect, ...], row0: int, row1: int, width: int) -> np.ndarray | None:
    if not rects:
        return None
    m = np.zeros((row1 - row0, width), dtype=bool)
    for x0, y0, x1, y1 in rects:
        ya, yb = max(y0, row0), min(y1, row1)
        if ya < yb and x0 < x1:
            m[ya - row0:yb - row0, max(x0, 0):min(x1, width)] = True
    return m


def group_view_plan(elig: ConsensusEligibility) -> tuple[list[tuple[int, tuple[int, ...]]], list[dict]]:
    """Appearance-group consensus views (r3 §2.4, §10.3): one per appearance group with at least ``min_observations``
    eligible non-identical observations (eligible slots are exact-duplicate representatives already). A group holding
    every eligible source would repeat the main consensus and is skipped. Returns ([(group, slots)], skipped)."""
    members: dict[int, list[int]] = {}
    for s in elig.slots:
        g = elig.appearance_groups.get(s)
        if g is not None:
            members.setdefault(int(g), []).append(s)
    plan, skipped = [], []
    for g in sorted(members):
        slots = tuple(sorted(members[g]))
        if len(slots) < elig.min_observations:
            skipped.append({"group": g, "observations": len(slots),
                            "reason": f"fewer than {elig.min_observations} eligible observations"})
        elif len(slots) == len(elig.slots):
            skipped.append({"group": g, "observations": len(slots),
                            "reason": "the group holds every eligible source: the main consensus is this view"})
        else:
            plan.append((g, slots))
    return plan, skipped


def group_eligibility(elig: ConsensusEligibility, slots: tuple[int, ...]) -> ConsensusEligibility:
    """The main eligibility restricted to one appearance group's slots (same offsets, exclusions and support rule)."""
    keep = set(slots)
    return ConsensusEligibility(tuple(slots), {s: elig.offsets[s] for s in slots},
                                excluded_rects={s: r for s, r in elig.excluded_rects.items() if s in keep},
                                validated_slots=frozenset(s for s in elig.validated_slots if s in keep),
                                appearance_groups={s: elig.appearance_groups[s] for s in slots if s in elig.appearance_groups},
                                min_observations=elig.min_observations)


def count_boundaries(count: np.ndarray) -> np.ndarray:
    """True on both sides of every 4-neighbour change in the eligible count (r3 §11.3)."""
    b = np.zeros(count.shape, dtype=bool)
    dx = count[:, 1:] != count[:, :-1]
    b[:, 1:] |= dx
    b[:, :-1] |= dx
    dy = count[1:, :] != count[:-1, :]
    b[1:, :] |= dy
    b[:-1, :] |= dy
    return b


def compute_consensus(frames, geometry: OutputGeometry, elig: ConsensusEligibility,
                      block_rows: int = 48, cancel_check=None) -> ConsensusResult:
    h, w = geometry.height, geometry.width
    res = ConsensusResult(
        image=np.zeros((h, w), np.uint8), slot_map=np.full((h, w), INVALID_SLOT, np.uint16),
        valid=np.zeros((h, w), bool), sample_count=np.zeros((h, w), np.uint16),
        validated_count=np.zeros((h, w), np.uint8), group_count=np.zeros((h, w), np.uint16),
        spread=np.full((h, w), np.nan, np.float32), support_boundaries=np.zeros((h, w), bool),
    )
    slots = list(elig.slots)
    n_slots = len(slots)
    if n_slots == 0:
        res.support_boundaries = count_boundaries(res.sample_count)
        return res
    if max(slots) >= 1 << 16:
        raise ValueError("slot ids must fit in 16 bits")
    groups = sorted({elig.appearance_groups[s] for s in slots if s in elig.appearance_groups})
    for r0 in range(0, h, block_rows):
        if cancel_check is not None:
            cancel_check()
        r1 = min(r0 + block_rows, h)
        bh = r1 - r0
        keys = np.empty((n_slots, bh, w), dtype=np.int32)
        eligible = np.empty((n_slots, bh, w), dtype=bool)
        for i, s in enumerate(slots):
            dx, dy = elig.offsets[s]
            vals, inb = source_window(frames.frame(s), geometry, dx, dy, r0, r1)
            ex = _excluded_mask(elig.excluded_rects.get(s, ()), r0, r1, w)
            ok = inb if ex is None else (inb & ~ex)
            eligible[i] = ok
            keys[i] = np.where(ok, (vals.astype(np.int32) << 16) | np.int32(s), _SENTINEL)
        count = eligible.sum(axis=0, dtype=np.int32)
        keys.sort(axis=0)
        valid = count >= elig.min_observations
        k = np.where(valid, (count - 1) // 2, 0)
        med_key = np.take_along_axis(keys, k[None], axis=0)[0]
        value = med_key >> 16
        # Earliest ordinal holding the selected value = first sorted position whose key reaches value << 16.
        first = (keys < (value << 16)[None]).sum(axis=0, dtype=np.int32)
        first = np.minimum(first, n_slots - 1)
        first_key = np.take_along_axis(keys, first[None], axis=0)[0]
        slot = first_key & 0xFFFF
        res.image[r0:r1] = np.where(valid, value, 0).astype(np.uint8)
        res.slot_map[r0:r1] = np.where(valid, slot, INVALID_SLOT).astype(np.uint16)
        res.valid[r0:r1] = valid
        res.sample_count[r0:r1] = count.astype(np.uint16)
        vmask = np.array([s in elig.validated_slots for s in slots], dtype=bool)
        res.validated_count[r0:r1] = eligible[vmask].sum(axis=0).astype(np.uint8) if vmask.any() else 0
        if groups:
            gc = np.zeros((bh, w), np.uint16)
            for g in groups:
                idx = [i for i, s in enumerate(slots) if elig.appearance_groups.get(s) == g]
                gc += eligible[idx].any(axis=0)
            res.group_count[r0:r1] = gc
        # Nearest-rank p10/p90 over the eligible sorted values (documented definition; diagnostic only).
        enough = count >= 3
        lo = np.rint(0.1 * (count - 1)).astype(np.int32)
        hi = np.rint(0.9 * (count - 1)).astype(np.int32)
        v_lo = np.take_along_axis(keys, np.where(enough, lo, 0)[None], axis=0)[0] >> 16
        v_hi = np.take_along_axis(keys, np.where(enough, hi, 0)[None], axis=0)[0] >> 16
        res.spread[r0:r1] = np.where(enough, (v_hi - v_lo).astype(np.float32), np.nan)
    res.support_boundaries = count_boundaries(res.sample_count)
    return res
