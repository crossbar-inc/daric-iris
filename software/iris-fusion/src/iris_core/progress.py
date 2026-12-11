"""Estimate whole-run progress from stage costs and counts as they become available."""

from __future__ import annotations

import inspect
import threading
import time
from dataclasses import dataclass

STEPS: tuple[tuple[str, str], ...] = (
    ("read", "Reading every frame"),
    ("screen", "Setting aside unusable frames"),
    ("scene", "Finding the scene and the appearance groups"),
    ("cache", "Choosing and keeping candidate frames"),
    ("roi", "Proposing the region of interest"),
    ("reference", "Choosing the reference"),
    ("quality", "Scoring local quality"),
    ("select", "Selecting the sources and assigning the composite"),
    ("build", "Building the images and maps"),
    ("verify", "Verifying and publishing the package"),
    ("processed", "Building the processed fusion"),
)
STEP_INDEX = {key: i for i, (key, _) in enumerate(STEPS)}
DEFAULT_MP = 3840 * 2160 / 1e6     # frame size assumed until the decoder has reported it
EMIT_INTERVAL_S = 0.25             # fine-grained updates (ticks) are sent at most four times a second


@dataclass
class Facts:
    """What the run knows so far; None until known."""
    frames: int | None = None       # frames in the file (reported by the container, then the presented count)
    mp: float | None = None         # megapixels per frame
    candidates: int | None = None   # frames analysed in detail
    finalists: int | None = None    # reference finalists
    pool: int | None = None         # frames each finalist is measured against
    heavy: int | None = None        # parallel full-frame estimates (memory plan)
    quality_threads: int | None = None
    eligible: int | None = None     # frames scored for local quality
    selected: int | None = None     # source frames of the package
    products: int | None = None     # primary images written and verified
    out_mp: float | None = None     # output field, megapixels
    processed: bool = True          # the processed fusion is built after publication
    neighbours: int = 4             # appearance neighbours per frame in the validation graph
    max_candidates: int = 192
    max_finalists: int = 3
    max_selected: int = 48


def step_costs(f: Facts) -> dict[str, float]:
    """Expected relative cost of every step (seconds on the development PC), predicting counts not yet known."""
    mp = f.mp or DEFAULT_MP
    frames = max(1, f.frames or 100)
    # Until the reservoir has chosen them (r3 §7.5): a recording within the budget keeps every frame; a longer one keeps
    # the budget's sixth spread over time plus the cell and appearance-group quotas, far fewer than the budget.
    cand = f.candidates if f.candidates is not None else (
        frames if frames <= f.max_candidates else min(f.max_candidates, f.max_candidates // 6 + int(C["cand_quotas"])))
    fin = f.finalists if f.finalists is not None else max(1, min(f.max_finalists, cand))
    pool = f.pool if f.pool is not None else cand
    elig = f.eligible if f.eligible is not None else pool
    sel = f.selected if f.selected is not None else max(1, min(elig, f.max_selected))
    heavy = max(1, f.heavy or 4)
    qthreads = max(1, f.quality_threads or 3)
    out = f.out_mp if f.out_mp is not None else 0.55 * mp
    products = f.products if f.products is not None else 3
    return {
        "read": 0.8 + C["read_frame"] * frames * mp,
        "screen": 0.05,
        "scene": 0.2 + C["scene_frame"] * frames,
        "cache": C["cache_base"] + C["cache_candidate"] * cand * mp + C["cache_frame"] * frames * mp,
        "roi": C["roi_base"] * mp + C["roi_candidate"] * cand * mp,
        "reference": fin * (C["ref_finalist"] + C["ref_pair"] * pool / heavy) * mp,
        "quality": C["quality_frame"] * elig * out / qthreads ** 0.5,  # threads help less than linearly
        "select": 0.5 + C["select_frame"] * sel * mp,
        "build": C["build_frame"] * sel * mp + C["build_product"] * products * out,
        "verify": C["verify_frame"] * sel * mp + C["verify_product"] * products * out,
        "processed": C["processed_mp"] * out if f.processed else 0.0,
    }


def reference_tick_weight(kind: str) -> float:
    """The weight of one unit of reference-step work of this kind (see ``reference_units``)."""
    return C.get(f"tick_{kind}", 1.0)


def reference_units(f: Facts) -> dict[str, float]:
    """Expected weighted work of the reference step, for its fine-grained ticks: the direct estimates of every finalist
    against the pool, the pair estimates of the appearance-neighbour edges (shared by the finalists) and the validated
    edges (each finalist's own edges plus the shared neighbour edges)."""
    fin, pool = max(1, f.finalists or 1), max(1, f.pool or 1)
    shared = pool * max(1, f.neighbours) / 2.0
    units = {"estimate": C["tick_estimate"] * fin * pool, "pair": C["tick_pair"] * shared,
             "edge": C["tick_edge"] * (fin * (pool - 1) + shared)}
    share = C["ref_shortlist_share"]  # the shortlist and provisional scores, done before the finalists are known
    units["shortlist"] = share * sum(units.values()) / (1.0 - share)
    return units


# Fitted stage costs in seconds.
C: dict[str, float] = {  # refitted for IRIS-039 (PT-8) on five runs: the supplied movie (Standard, Deep), a variant, 20 s and
    # 60 s 4K clips; cand_quotas: candidates of a recording longer than the budget, beyond the budget's sixth
    "read_frame": 0.0099, "scene_frame": 0.0043, "cache_base": 0.5, "cache_candidate": 0.0196, "cache_frame": 0.0014,
    "roi_base": 0.011, "roi_candidate": 0.0061, "ref_finalist": 0.0, "ref_pair": 0.365, "quality_frame": 0.2297,
    "select_frame": 0.0097, "build_frame": 0.0397, "build_product": 0.0, "verify_frame": 0.038, "verify_product": 0.0,
    "processed_mp": 2.3125, "tick_estimate": 2.0, "tick_pair": 1.0, "tick_edge": 0.125, "ref_shortlist_share": 0.1,
    "cand_quotas": 59.0,
}


def _accepts_fields(fn) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


class RunProgress:
    """Turns step reports into whole-run progress and passes them on to ``progress(stage, done, total, **fields)``
    with the fields step, steps, step_key, step_name, overall and elapsed_s.

    A callback that takes no keyword fields receives ``(stage, done, total)`` as before. Thread-safe: the reference
    step reports from worker threads."""

    def __init__(self, progress=None, limits: dict | None = None, clock=time.monotonic):
        self._progress = progress
        self._fields = progress is not None and _accepts_fields(progress)
        self._clock = clock
        self._t0 = clock()
        self._lock = threading.Lock()
        self.facts = Facts(**(limits or {}))
        self._step = -1
        self._frac = 0.0
        self._best = 0.0
        self._stage: tuple = ("", None, None)
        self._last_emit = -1.0
        self._ticks: dict[str, float] = {}
        self._tick_total: dict[str, float] = {}

    # -- what the run tells us -----------------------------------------------------------------------------------------
    def know(self, **facts) -> None:
        with self._lock:
            for k, v in facts.items():
                if not hasattr(self.facts, k):
                    raise AttributeError(f"unknown progress fact {k!r}")
                setattr(self.facts, k, v)

    def update(self, key: str, stage: str, done: int | None = None, total: int | None = None,
               fraction: float | None = None) -> None:
        """The run is in step ``key``; ``stage`` (with ``done``/``total``) is the line shown under the bar. The fraction of
        the step done is ``fraction`` if given, else ``done / total`` if known, else what it was within this step."""
        with self._lock:
            i = STEP_INDEX[key]
            if i > self._step:
                self._step, self._frac = i, 0.0
                self._ticks, self._tick_total = {}, {}
            if fraction is not None:
                self._frac = max(self._frac, min(1.0, float(fraction))) if i == self._step else self._frac
            elif done is not None and total:
                self._frac = max(self._frac, min(1.0, done / total)) if i == self._step else self._frac
            self._stage = (stage, done, total)
            self._emit(force=True)

    def callback(self, key: str):
        """A ``progress(stage, done=None, total=None)`` callback for a sub-function, routed to step ``key``."""
        return lambda stage, done=None, total=None, *_, **__: self.update(key, stage, done, total)

    def expect(self, key: str, **units: float) -> None:
        """Weighted work units of step ``key`` for fine-grained ticks: {kind: expected count × weight}. A "shortlist"
        share is work already done when the units are known (the reference shortlist), credited at once."""
        with self._lock:
            if STEP_INDEX[key] == self._step:
                self._tick_total = dict(units)
                if "shortlist" in units:
                    self._ticks["shortlist"] = units["shortlist"]
                    self._frac = max(self._frac, min(0.99, units["shortlist"] / (sum(units.values()) or 1.0)))

    def tick(self, key: str, kind: str, weight: float = 1.0) -> None:
        """One unit of ``kind`` work done in step ``key`` (from any thread); moves the bar, not the stage line."""
        with self._lock:
            if STEP_INDEX[key] != self._step or not self._tick_total:
                return
            self._ticks[kind] = self._ticks.get(kind, 0.0) + weight
            total = sum(self._tick_total.values()) or 1.0
            done = sum(min(self._ticks.get(k, 0.0), v) for k, v in self._tick_total.items())
            self._frac = max(self._frac, min(0.99, done / total))
            self._emit(force=False)

    # -- what we report ------------------------------------------------------------------------------------------------
    def overall(self) -> float:
        with self._lock:
            return self._overall()

    def _overall(self) -> float:
        if self._step < 0:
            return 0.0
        costs = step_costs(self.facts)
        values = [costs[k] for k, _ in STEPS]
        total = sum(values) or 1.0
        f = (sum(values[:self._step]) + values[self._step] * self._frac) / total
        self._best = max(self._best, min(1.0, f))  # never moves backwards when a new count changes the weights
        return self._best

    def fields(self) -> dict:
        with self._lock:
            return self._fields_now()

    def _fields_now(self) -> dict:
        key, name = STEPS[max(0, self._step)]
        return {"step": self._step + 1, "steps": len(STEPS), "step_key": key, "step_name": name,
                "overall": round(self._overall(), 4), "elapsed_s": round(self._clock() - self._t0, 1)}

    def _emit(self, force: bool) -> None:
        now = self._clock()
        if not force and now - self._last_emit < EMIT_INTERVAL_S:
            return
        self._last_emit = now
        stage, done, total = self._stage
        fields = self._fields_now()
        if self._progress is None:
            return
        if self._fields:
            self._progress(stage, done, total, **fields)
        else:
            self._progress(stage, done, total)
