"""Render the primary products from explicit decisions and publish a verified package (r3 §2.3, §13.2; IRIS-016/017).

Decisions (geometry, translations, eligibility, composite assignment) come from the Auto pipeline or, in tests,
from synthetic or archived records. This module never makes selection decisions. It turns decisions into source
samples through the single renderer and the consensus order statistic, then publishes through independent
verification.
"""

from __future__ import annotations

import dataclasses
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from . import runtime
from .consensus import ConsensusEligibility, compute_consensus, count_boundaries, group_eligibility, group_view_plan
from .frame_store import FrameStore
from .imageio import atomic_write_bytes, encode_png
from .models import INVALID_SLOT, FrameRecord, OutputClass, OutputGeometry, TranslationRecord
from .package import RunWriter
from .render_source import render_assignment, render_reference
from .verify import verify_run


@dataclasses.dataclass
class PrimaryDecisions:
    geometry: OutputGeometry
    reference_slot: int
    translations: list[TranslationRecord]
    consensus: ConsensusEligibility
    composite_slot_map: np.ndarray | None = None  # uint16 (H, W); 65535 = invalid
    composite_maps: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)  # extra diagnostics by relpath


def write_package(out_root: str | Path, store: FrameStore, frame_records: list[FrameRecord], decisions: PrimaryDecisions,
                  manifest_fields: dict[str, Any], *, original_path: str | Path | None = None,
                  original_images=None,
                  extra_json: dict[str, Any] | None = None, extra_files: dict[str, bytes] | None = None,
                  cancel_check=None, progress=None, verify_progress=None) -> tuple[Path, dict[str, Any]]:
    """Write every primary product + maps + provenance, verify (scope A) and publish. Returns (path, report).
    ``progress(stage, done, total)`` counts the frames, images and records written; ``verify_progress`` is passed to
    the verifier (progress only)."""
    geom = decisions.geometry
    offsets = {t.source_slot: (t.applied_dx, t.applied_dy) for t in decisions.translations}
    if decisions.reference_slot not in offsets or offsets[decisions.reference_slot] != (0, 0):
        raise ValueError("the reference slot must have the identity translation")
    plan, skipped = group_view_plan(decisions.consensus)
    units = len(frame_records) + 2 + len(plan) + (decisions.composite_slot_map is not None) + 2
    written = 0

    def wrote() -> None:
        nonlocal written
        written += 1
        if progress is not None:
            progress("writing the package", written, units)

    if original_images is not None:
        folders = {s.path.parent for s in original_images.sources}
        source_name = next(iter(folders)).name if len(folders) == 1 else f"{len(original_images.sources)}-images"
    else:
        source_name = Path(original_path).name if original_path else manifest_fields.get("input", {}).get("filename")
    w = RunWriter(out_root, source_name=source_name)
    try:
        frames_json = []
        # The source frames are encoded on parallel threads and written in their order, as before (IRIS-037 P1.6):
        # PNG encoding is deterministic, so the files are the same bytes.
        with ThreadPoolExecutor(runtime.file_threads(len(frame_records)), thread_name_prefix="iris-png") as pool:
            encoded = pool.map(encode_png, (np.asarray(store.frame(rec.source_slot)) for rec in frame_records))
            for rec, data in zip(frame_records, encoded, strict=True):
                png = w.write_bytes(f"sources/selected/frame_{rec.decoded_ordinal:08d}.png", data)
                frames_json.append({**rec.to_json_dict(), "png": png})
                wrote()
        w.write_json("provenance/frames.json", {
            "schema": "iris.frames.v1", "conversion_id": frame_records[0].conversion_id,
            "raster": {"width": store.width, "height": store.height, "dtype": "uint8", "channels": 1},
            "frames": frames_json})
        w.write_json("provenance/registration.json", {
            "schema": "iris.registration.v1", "mapping_direction": "reference_to_source",
            "rounding_rule": "nearest_ties_away_from_zero", "output_geometry": geom.to_json_dict(),
            "reference_slot": decisions.reference_slot,
            "translations": [t.to_json_dict() for t in decisions.translations],
            "consensus": {"eligible_slots": list(decisions.consensus.slots),
                          "excluded_rects": {str(k): [list(r) for r in v] for k, v in decisions.consensus.excluded_rects.items()},
                          "min_observations": decisions.consensus.min_observations,
                          "validated_slots": sorted(decisions.consensus.validated_slots),
                          # r3 §10.3: supplementary within-appearance-group consensuses (never the main consensus)
                          "group_views": {str(g): {"eligible_slots": list(slots)} for g, slots in plan},
                          "group_views_skipped": skipped},
        })
        # SOURCE_REFERENCE
        img, valid, smap = render_reference(store, geom, decisions.reference_slot)
        w.add_product(name="reference", output_class=OutputClass.SOURCE_REFERENCE.value,
                      label=OutputClass.SOURCE_REFERENCE.user_label,
                      image=w.write_png("images/reference_source.png", img),
                      slot_map=w.write_npy("maps/reference_source_slot.npy", smap),
                      valid=w.write_mask("maps/reference_valid.png", valid))
        wrote()
        # SOURCE_COMPOSITE: conservative consensus
        cons = compute_consensus(store, geom, decisions.consensus, cancel_check=cancel_check)
        w.add_product(name="consensus", output_class=OutputClass.SOURCE_COMPOSITE.value,
                      label="Conservative consensus (observed median) — " + OutputClass.SOURCE_COMPOSITE.user_label,
                      image=w.write_png("images/consensus_source.png", cons.image),
                      slot_map=w.write_npy("maps/consensus_source_slot.npy", cons.slot_map),
                      valid=w.write_mask("maps/consensus_valid.png", cons.valid),
                      sample_count=w.write_npy("maps/consensus_sample_count.npy", cons.sample_count),
                      validated_count=w.write_npy("maps/consensus_validated_count.npy", cons.validated_count),
                      support_boundaries=w.write_mask("maps/consensus_support_boundaries.png", cons.support_boundaries),
                      appearance_group_count=w.write_npy("maps/appearance_group_count.npy", cons.group_count),
                      appearance_spread=w.write_npy("maps/appearance_spread.npy", cons.spread))
        wrote()
        # SOURCE_COMPOSITE: appearance-group consensus views (supplementary; labelled; same order statistic)
        for g, slots in plan:
            gc = compute_consensus(store, geom, group_eligibility(decisions.consensus, slots), cancel_check=cancel_check)
            name = f"group_consensus_g{g}"
            w.add_product(name=name, output_class=OutputClass.SOURCE_COMPOSITE.value,
                          label=(f"Appearance-group consensus, group {g} ({len(slots)} observations; supplementary, not the "
                                 "main consensus) — " + OutputClass.SOURCE_COMPOSITE.user_label),
                          appearance_group=g, group_slots=list(slots),
                          image=w.write_png(f"images/{name}.png", gc.image),
                          slot_map=w.write_npy(f"maps/{name}_slot.npy", gc.slot_map),
                          valid=w.write_mask(f"maps/{name}_valid.png", gc.valid),
                          sample_count=w.write_npy(f"maps/{name}_sample_count.npy", gc.sample_count),
                          support_boundaries=w.write_mask(f"maps/{name}_support_boundaries.png", gc.support_boundaries))
            wrote()
        # SOURCE_COMPOSITE: best-region source composite
        if decisions.composite_slot_map is not None:
            cimg, cvalid = render_assignment(store, geom, offsets, decisions.composite_slot_map)
            seams = count_boundaries(decisions.composite_slot_map.astype(np.int32))
            w.add_product(name="best_region", output_class=OutputClass.SOURCE_COMPOSITE.value,
                          label="Best-region source composite — " + OutputClass.SOURCE_COMPOSITE.user_label,
                          image=w.write_png("images/best_region_source.png", cimg),
                          slot_map=w.write_npy("maps/composite_source_slot.npy", decisions.composite_slot_map),
                          valid=w.write_mask("maps/composite_valid.png", cvalid),
                          source_boundaries=w.write_mask("maps/composite_source_boundaries.png",
                                                         seams & (decisions.composite_slot_map != INVALID_SLOT)))
            wrote()
        for rel, arr in decisions.composite_maps.items():
            if rel.endswith(".png"):
                w.write_png(rel, arr)
            else:
                w.write_npy(rel, arr)
        for rel, obj in (extra_json or {}).items():
            w.write_json(rel, obj)
        for rel, data in (extra_files or {}).items():
            atomic_write_bytes(w.path(rel), data)
        wrote()
        fields = dict(manifest_fields)
        if original_path is not None:
            fields.setdefault("input", {})["embedded_relpath"] = w.copy_file("sources/original_video" + Path(original_path).suffix.lower(),
                                                                              original_path)
        if original_images is not None:
            original_images.check(cancel_check)
            for source in original_images.sources:
                if cancel_check:
                    cancel_check()
                w.copy_file(source.record()["embedded_relpath"], source.path)
            original_images.check(cancel_check)
        wrote()
        def verify(p):
            report = verify_run(p, "canonical", progress=verify_progress)
            if original_images is not None:
                original_images.check(cancel_check)
            return report
        return w.publish(fields, verify)
    except BaseException:
        w.abandon()
        raise
