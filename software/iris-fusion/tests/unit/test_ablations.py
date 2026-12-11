"""r3 §19.3 ablations: benchmark-only switches that remove one Auto component. Product runs (GUI, worker, CLI) cannot
set them; the benchmark records which component was removed."""

import json

import pytest

from iris_core.config import ABLATIONS, ConfigError, resolve_config
from iris_core.orchestrator import run_auto
from iris_testkit.chipclip import chip_frames, write_clip

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


def test_product_configuration_refuses_ablations():
    assert resolve_config()["evaluation"] == {"ablations": []}
    with pytest.raises(ConfigError, match="benchmark-only"):
        resolve_config({"evaluation": {"ablations": ["noise_aware"]}})
    with pytest.raises(ConfigError, match="must be a list of"):
        resolve_config({"evaluation": {"ablations": ["no_such_component"]}}, allow_evaluation=True)


def test_ablation_settings():
    c = resolve_config({"evaluation": {"ablations": sorted(ABLATIONS)}}, allow_evaluation=True)
    assert c["evaluation"]["ablations"] == sorted(ABLATIONS)
    assert c["analysis"]["max_reference_finalists"] == 1 and c["analysis"]["max_reference_shortlist"] == 1
    assert c["registration"]["min_validation_anchors"] == 1 and c["registration"]["min_anchor_quadrants"] == 1
    full = resolve_config(allow_evaluation=True)
    assert full["analysis"]["max_reference_finalists"] == 3 and full["registration"]["min_validation_anchors"] == 6


def test_ablated_run_records_and_applies_the_removed_components(tmp_path):
    clip = write_clip(tmp_path / "chip.mp4", chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    req = {"evaluation": {"ablations": sorted(ABLATIONS)}}
    with pytest.raises(ConfigError):
        run_auto(clip, tmp_path / "product", req)  # a product call cannot ablate
    res = run_auto(clip, tmp_path / "bench", req, evaluation=True)
    assert res.status["job_status"] == "complete"
    cfg = json.loads((res.path / "config_resolved.json").read_text(encoding="utf-8"))
    assert cfg["evaluation"]["ablations"] == sorted(ABLATIONS)
    trials = json.loads((res.path / "provenance/reference_trials.json").read_text(encoding="utf-8"))
    assert len(trials["finalists"]) == 1 and len(trials["shortlist"]) == 1
    frames = json.loads((res.path / "provenance/selection_report.json").read_text(encoding="utf-8"))["frames"]
    assert {f["appearance_group"] for f in frames if f["appearance_group"] is not None} == {0}
