"""Synthetic GUI fixtures and strict gallery metadata (test-only, never bundled).

The small-package construction follows test_package_verify; these are explicit test decisions,
not claims that Auto estimated or validated a real recording. No private input is opened.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from iris_core import runtime
from iris_core.consensus import ConsensusEligibility
from iris_core.frame_store import FrameStore
from iris_core.models import INVALID_SLOT, FrameRecord, GeometryStatus, OutputGeometry, TranslationRecord
from iris_core.products import PrimaryDecisions, write_package
from iris_core.verify import verify_run

from .chipclip import chip_scene


@dataclass(frozen=True)
class Scenario:
    name: str
    state: str
    width: int
    height: int


BASELINE_SCENARIOS = (
    Scenario("empty-comfortable", "V01", 1600, 900),
    Scenario("populated-comfortable", "V04", 1600, 900),
    Scenario("populated-normal", "V04", 1280, 720),
    Scenario("populated-compact", "V04", 900, 480),
    Scenario("populated-compact-image", "V04", 900, 480),
    Scenario("populated-compact-inspector", "V11", 900, 480),
    Scenario("adjust-normal", "V07", 1280, 720),
    Scenario("advanced-compact", "V13", 900, 480),
)


def build_gallery_package(root: Path, seed: int = 40, *, viewer_asset: bytes | None = None,
                          display_rotation: int = 0) -> tuple[Path, dict]:
    """Publish genuine synthetic canonical samples, integer maps and two group consensuses.

    Deliberate invalid border and inferred geometry exercise the distinction between provenance
    and alignment. Input identity is a synthetic placeholder, so only canonical scope is claimed.
    """
    if display_rotation not in (0, 90, 180, 270):
        raise ValueError("display rotation must be a quarter turn")
    runtime.configure()
    scene = chip_scene(240, 400, seed, margin=(40, 24))
    raw = [np.clip(scene * 255 + i * 3, 0, 255).astype(np.uint8) for i in range(6)]
    ordinals = [2, 5, 8, 11, 14, 17]
    store = FrameStore.build(root / "frames", [(o, a, o * 500.0) for o, a in zip(ordinals, raw, strict=True)])
    geom = OutputGeometry(origin_x=20, origin_y=10, width=360, height=220)
    groups = {s: s // 3 for s in range(6)}
    trs = [TranslationRecord(s, 0.0, 0.0, 0, 0,
                             status=GeometryStatus.REFERENCE if s == 0 else GeometryStatus.INFERRED) for s in range(6)]
    comp = np.broadcast_to(np.arange(360, dtype=np.uint16) // 60, (220, 360)).copy()
    comp[:, :4] = INVALID_SLOT
    records = [FrameRecord(source_slot=r.slot, decoded_ordinal=r.ordinal, time_ms=r.time_ms,
                           timestamp_source="opencv_pos_msec", source_raster_width=400, source_raster_height=240,
                           canonical_raster_sha256=r.raster_sha256, original_input_sha256="0" * 64,
                           appearance_group=groups[r.slot]) for r in store.records]
    selection = [{"ordinal": o, "time_ms": o * 500.0, "selected": True, "role": "reference" if i == 0 else "source",
                  "geometry_status": "reference" if i == 0 else "inferred", "appearance_group": groups[i],
                  "selection_reason": "Explicit synthetic fixture decision; no real-data validation claim",
                  "composite_area_fraction": float(np.mean(comp == i))} for i, o in enumerate(ordinals)]
    decisions = {"scene": ordinals, "selected_ordinals": ordinals,
                 "reference": {"ordinal": 2, "time_ms": 1000.0, "reasons": ["Synthetic gallery reference"]},
                 "roi": {"used": [20, 10, 380, 230], "re_expressed_in_reference_raster": [20, 10, 380, 230],
                         "kind": "synthetic", "confidence": "fixture", "reasons": ["Generated chip texture only"]},
                 "coverage": {"validated": 0.0}}
    package, report = write_package(
        root / "packages", store, records,
        PrimaryDecisions(geom, 0, trs, ConsensusEligibility(tuple(range(6)), {s: (0, 0) for s in range(6)},
                                                           appearance_groups=groups), comp),
        {"input": {"filename": "synthetic-gallery.mp4", "sha256": "0" * 64},
         "decoder": {"backend": "synthetic_test_fixture", "orientation_meta_deg": float(display_rotation)},
         "status": {"alignment_status": "partially_validated", "selection_status": "automatic"}},
        extra_json={"decisions.json": decisions, "provenance/selection_report.json": {"frames": selection},
                    "provenance/seams.json": []},  # explicit zero-offset fixture has no contradictory seams
        extra_files={"viewer/viewer.html": viewer_asset} if viewer_asset is not None else None)
    if not report["passed"] or not verify_run(package, "canonical")["passed"]:
        raise RuntimeError("synthetic gallery package failed independent verification")
    return package, report


def validate_manifest(data: dict) -> None:
    """Reject unknown/missing keys and invalid evidence claims before saving JSON."""
    keys = {"schema", "source_state", "command", "seed", "fixture", "environment", "captures", "pending"}
    if set(data) != keys or data["schema"] != "iris.gui_gallery.v1":
        raise ValueError("invalid gallery schema or keys")
    if set(data["source_state"]) != {"git_commit", "git_dirty", "source"}:
        raise ValueError("invalid source state keys")
    if data["source_state"]["git_dirty"] is not False or not data["source_state"]["git_commit"]:
        raise ValueError("gallery evidence requires a known clean commit")
    if set(data["fixture"]) != {"kind", "canonical_verification", "original_verification", "package"}:
        raise ValueError("invalid fixture keys")
    env_keys = {"qt", "platform", "font", "palette", "screen_logical", "screen_available", "screen_physical",
                "device_pixel_ratio", "logical_dpi", "physical_dpi", "theme", "settings_isolated"}
    if set(data["environment"]) != env_keys or data["environment"]["settings_isolated"] is not True:
        raise ValueError("invalid environment keys or settings isolation")
    for row in data["captures"]:
        if set(row) != {"scenario", "path", "sha256", "client", "minimum_hint", "geometry", "review"}:
            raise ValueError("invalid capture keys")
        Scenario(**row["scenario"])
        if len(row["sha256"]) != 64 or row["review"] not in {"pending", "reviewed"}:
            raise ValueError("invalid capture hash or review")


def scenario_json(scenario: Scenario) -> dict:
    return asdict(scenario)


def component_gallery():
    """Actual reusable widgets, with inert changes; no worker or save action is connected."""
    from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

    from iris_gui.canvas import FlowLayout
    from iris_gui.controls import BoundedComboBox, WrappingCheckBox, choice_row
    from iris_gui.numeric import IntegerSpinBox, RealSpinBox
    from iris_gui.theme import badge, primary, role
    from iris_gui.viewing_aid import ViewingAidControls
    from iris_gui.widgets import heading

    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.addWidget(heading("IRIS presentation components", "Generated controls only; no analysis or save action."))
    buttons = FlowLayout()
    for title in ("Save view", "Disabled", "Checked"):
        b = primary(QPushButton(title))
        b.setEnabled(title != "Disabled")
        if title == "Checked":
            b.setCheckable(True)
            b.setChecked(True)
        buttons.addWidget(b)
    layout.addLayout(buttons)
    for kind, text in (("source", "Recorded source view"), ("processed", "Processed viewing aid"),
                       ("problem", "Parent files changed — review required")):
        label = QLabel(wordWrap=True)
        badge(label, text, kind)
        layout.addWidget(label)
    for name in ("secondary", "success", "warning", "error"):
        text = QLabel(f"{name.capitalize()}: readable text with an explicit meaning.", wordWrap=True)
        role(text, name)
        layout.addWidget(text)
    box = BoundedComboBox()
    box.addItem("A long saved view name: " + "group average, local contrast and deblurring " * 5)
    layout.addWidget(choice_row("View:", box))
    layout.addWidget(WrappingCheckBox("A long enabled option explains the choice and wraps without losing keyboard access"))
    numbers = FlowLayout()
    for spin in (IntegerSpinBox(), RealSpinBox()):
        spin.setRange(0, 12000 if isinstance(spin, IntegerSpinBox) else 1e7)
        if isinstance(spin, RealSpinBox):
            spin.setDecimals(3)
            spin.setSuffix(" s")
        spin.setValue(spin.maximum())
        numbers.addWidget(spin)
    layout.addLayout(numbers)
    controls = ViewingAidControls()
    controls.set_values({"gamma": 4.0, "clahe": {"clip_limit": 4.0, "tile_px": 512},
                         "unsharp": {"amount": 4.0, "sigma": 8.0, "threshold": 25 / 255}, "advanced": True})
    layout.addWidget(controls)
    layout.addStretch(1)
    return panel
