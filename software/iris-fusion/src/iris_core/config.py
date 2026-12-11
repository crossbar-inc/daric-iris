"""Versioned run configuration: defaults, Deep budget, validation (r3 §6.2, §16.1).

Rules:
* A requested configuration may be partial; missing keys take the versioned defaults.
* Unknown keys, wrong types, out-of-range values and unsafe combinations are rejected, never silently fixed.
* Safety-policy fields are *locked*: a request may restate the fixed value but cannot change it.
"""

from __future__ import annotations

import copy
import json
import math
from typing import Any

from . import ALGORITHM_ID
from .models import CANONICAL_CONVERSION_ID, INVALID_SLOT, ROUNDING_RULE

SCHEMA_VERSION = "1.2"  # 1.2: the processing section (r3 §14.5 [r3-D2])

STANDARD_DEFAULTS: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "algorithm_id": ALGORITHM_ID,
    "workflow": "auto",
    "budget": "standard",
    "input_policy": {
        "decoder_backend": "opencv_ffmpeg",
        "canonical_format": CANONICAL_CONVERSION_ID,
        "hardware_decode": False,
        "orientation_auto": False,
        "allowed_codec_pixel_formats": ["I420", "J420", "Y800", "GRAY", "NV12", "Y42B", "444P"],
        # r3 §2.1: H.264 is mandatory; other codecs only once individually exercised with the shipped decoder
        "allowed_codecs": ["h264", "hevc"],
        "allow_implicit_bit_depth_reduction": False,
        "duplicate_policy": "exact_collapse_near_group",
        "max_frame_pixels": 50_000_000,  # T33: refuse larger rasters (8K UHD is 33 MP) instead of exhausting memory
    },
    "analysis": {
        "screen_every_decoded_frame": True,
        "proxy_long_edge": 960,
        "max_detailed_candidates": 192,
        "max_reference_shortlist": 8,
        "max_reference_finalists": 3,
        "candidate_expansion_rounds": 1,
        "brightness_normalization": "analysis_only",
        "low_digital_level": 8,
        "high_digital_level": 247,
    },
    "selection": {
        "strategy": "complementary_cell_coverage",
        "max_selected_frames": 48,
        "min_consensus_observations": 3,
        "retain_unique_useful_appearances": True,
        "min_marginal_gain": 0.005,
    },
    "registration": {
        "primary_model": "translation",
        "estimate": "bandlimited_phase_correlation_ensemble",
        "bandpass_sigmas_native_px": [1.0, 4.0],
        "crosspower_band_cycles_per_px": [0.01, 0.25],
        "ensemble": ["E1_native_bandlimited_pc", "E2_proxy2x2_pc", "E3_ecc_dog2_8_diagnostic", "E4_fitting_anchor_median"],
        "fixed_pattern_lock_detector": True,
        "apply": "integer_source_lookup",
        "rounding": ROUNDING_RULE,
        "global_peak_ambiguity_ratio": 0.7,
        "patch_peak_ambiguity_ratio": 0.8,
        "disagreement_warn_px": 1.0,
        "disagreement_reject_px": 1.5,
        "validation_patch_px": 256,
        "reliable_patch_band_agreement_px": 0.75,
        "min_validation_anchors": 6,
        "min_anchor_quadrants": 3,
        "validation_graph_neighbours": 4,
        "validation_graph_max_path_edges": 4,
        "loop_closure_limit_px": 0.75,
        "initial_median_residual_limit_px": 0.75,
        "initial_p90_residual_limit_px": 1.25,
        "local_contradiction_residual_px": 2.0,
        "registration_region": "stable_scene_may_exceed_roi",
        "fallback_zero_shift": False,
    },
    "consensus": {
        "order_statistic": "lower_observed_median",
        "tie_break": "earliest_decoded_ordinal",
        "photometric_adjustment": "none",
    },
    "composite": {
        "source_assignment": "noise_aware_context_icm",
        "cell_size_native_px": 32,
        "context_sizes_native_px": [128, 384],
        "max_icm_sweeps": 5,
        # v1 calibration on development data (tools/composite_calibration.py; release_reports/m2_report.md):
        # lambda 0.25 + minimum region 9 cells cut label components 135 -> 31 at 99.2% retained local quality.
        "seam_penalty_initial": 0.25,
        "min_region_cells": 9,
        "island_keep_margin": 0.15,
        "pixel_blending": False,
    },
    "primary_policy": {
        "invalid_source_slot": INVALID_SLOT,
        "source_preservation_required": True,
        "verify_every_valid_pixel": True,
        "allow_generative_input_lineage": False,
    },
    "viewing": {
        "enabled_by_default": False,
        "unsharp_amount": 0.5,
        "unsharp_sigma_native_px": 1.0,
        "unsharp_threshold_normalized": 2.0 / 255.0,
        "suppress_seam_sharpening": True,
    },
    "export": {
        "embed_original_by_default": True,
        "embed_selected_canonical_frames": True,
        "portable_viewer": True,
    },
    # r3 §14.5 [r3-D2]: the processed fusion (NUMERICAL_VIEW derivatives) built after every published run, per preset.
    "processing": {
        "processed_fusion_on_run": True,
        "presets": ["standard"],
    },
    # r3 §19.3 ablations: benchmark-only switches that remove one Auto component. Empty in every product run;
    # resolve_config refuses them unless allow_evaluation=True (the benchmark tool), so the GUI, worker and CLI cannot set them.
    "evaluation": {"ablations": []},
}

# Auto Deep raises search budgets only; it never relaxes a safety rule (r3 §2.2, §6.2).
DEEP_OVERRIDES: dict[str, Any] = {
    "analysis": {
        "proxy_long_edge": 1280,
        "max_detailed_candidates": 384,
        "max_reference_shortlist": 12,
        "max_reference_finalists": 5,
        "candidate_expansion_rounds": 2,
    },
    "selection": {"max_selected_frames": 96},
    "registration": {"validation_graph_neighbours": 6},
}

# Fields whose value is fixed by the invariants. Restating the value is allowed; changing it is rejected.
LOCKED: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "algorithm_id": ALGORITHM_ID,
    "workflow": "auto",
    "input_policy.canonical_format": CANONICAL_CONVERSION_ID,
    "input_policy.hardware_decode": False,
    "input_policy.orientation_auto": False,
    "input_policy.allow_implicit_bit_depth_reduction": False,
    "analysis.brightness_normalization": "analysis_only",
    "registration.primary_model": "translation",
    "registration.apply": "integer_source_lookup",
    "registration.rounding": ROUNDING_RULE,
    "registration.fallback_zero_shift": False,
    "consensus.order_statistic": "lower_observed_median",
    "consensus.tie_break": "earliest_decoded_ordinal",
    "consensus.photometric_adjustment": "none",
    "composite.pixel_blending": False,
    "primary_policy.invalid_source_slot": INVALID_SLOT,
    "primary_policy.source_preservation_required": True,
    "primary_policy.verify_every_valid_pixel": True,
    "primary_policy.allow_generative_input_lineage": False,
}

ENUMS: dict[str, tuple[str, ...]] = {
    "budget": ("standard", "deep"),
    "input_policy.decoder_backend": ("opencv_ffmpeg", "pyav_test"),
    "input_policy.duplicate_policy": ("exact_collapse_near_group",),
    "selection.strategy": ("complementary_cell_coverage",),
    "registration.estimate": ("bandlimited_phase_correlation_ensemble",),
    "registration.registration_region": ("stable_scene_may_exceed_roi", "roi_only"),
    "composite.source_assignment": ("noise_aware_context_icm",),
}

ABLATIONS = {  # name -> what is removed (r3 §19.3)
    "multi_candidate": "multi-candidate reference validation (one finalist and a shortlist of one)",
    "distributed_anchors": "the distributed-anchor rule (one anchor, one quadrant per validation edge)",
    "noise_aware": "noise-aware quality (noise proxies withheld: every source noise-uncharacterized)",
    "appearance_diversity": "appearance diversity (all frames in one appearance group for candidates and selection)",
}

KNOWN_ENSEMBLE_MEMBERS = ("E1_native_bandlimited_pc", "E2_proxy2x2_pc", "E3_ecc_dog2_8_diagnostic", "E4_fitting_anchor_median")

# Inclusive numeric ranges for leaves that need more than "positive".
RANGES: dict[str, tuple[float, float]] = {
    "input_policy.max_frame_pixels": (10_000, 200_000_000),
    "analysis.low_digital_level": (0, 254),
    "analysis.high_digital_level": (1, 255),
    "selection.min_consensus_observations": (3, 1000),  # r3 §11.1: at least three observations
    "selection.min_marginal_gain": (0.0, 1.0),
    "registration.global_peak_ambiguity_ratio": (0.0, 1.0),
    "registration.patch_peak_ambiguity_ratio": (0.0, 1.0),
    "registration.min_validation_anchors": (1, 10000),
    "registration.min_anchor_quadrants": (1, 4),
    "composite.seam_penalty_initial": (0.0, 10.0),
    "composite.island_keep_margin": (0.0, 2.0),
    "viewing.unsharp_amount": (0.0, 1.5),
    "viewing.unsharp_sigma_native_px": (0.4, 3.0),
    "viewing.unsharp_threshold_normalized": (0.0, 0.25),
}


class ConfigError(ValueError):
    """Raised with every problem found, so a caller can report them all at once."""

    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def defaults_for(budget: str) -> dict[str, Any]:
    if budget == "standard":
        return copy.deepcopy(STANDARD_DEFAULTS)
    if budget == "deep":
        return _merge(STANDARD_DEFAULTS, DEEP_OVERRIDES) | {"budget": "deep"}
    raise ConfigError([f"budget must be one of {ENUMS['budget']}, got {budget!r}"])


def _type_ok(default: Any, value: Any) -> bool:
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(default, list):
        return isinstance(value, list) and all(_type_ok(default[0], v) for v in value) if default else isinstance(value, list)
    return False


def _walk_requested(requested: dict[str, Any], template: dict[str, Any], prefix: str, problems: list[str]) -> None:
    for key, value in requested.items():
        path = f"{prefix}{key}"
        if key not in template:
            problems.append(f"unknown key {path!r}")
            continue
        default = template[key]
        if isinstance(default, dict):
            if not isinstance(value, dict):
                problems.append(f"{path!r} must be an object")
            else:
                _walk_requested(value, default, path + ".", problems)
        elif not _type_ok(default, value):
            problems.append(f"{path!r} has wrong type {type(value).__name__}; expected {type(default).__name__}")


def _leaves(d: dict[str, Any], prefix: str = ""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from _leaves(v, f"{prefix}{k}.")
        else:
            yield f"{prefix}{k}", v


def _get(d: dict[str, Any], dotted: str) -> Any:
    cur: Any = d
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def resolve_config(requested: dict[str, Any] | None = None, *, allow_test_backends: bool = False,
                   allow_evaluation: bool = False) -> dict[str, Any]:
    """Return the fully resolved configuration or raise ConfigError listing every problem."""
    requested = copy.deepcopy(requested or {})
    problems: list[str] = []
    if not isinstance(requested, dict):
        raise ConfigError(["configuration must be a JSON object"])
    budget = requested.get("budget", "standard")
    if budget not in ENUMS["budget"]:
        raise ConfigError([f"budget must be one of {ENUMS['budget']}, got {budget!r}"])
    template = defaults_for(budget)
    ablations = (requested.get("evaluation") or {}).get("ablations", []) if isinstance(requested.get("evaluation"), dict) else []
    _walk_requested(requested, template, "", problems)
    if problems:
        raise ConfigError(problems)
    resolved = _merge(template, requested)
    # Coerce ints given for float leaves so the resolved record is typed consistently.
    for path, default in _leaves(template):
        if isinstance(default, float):
            parent = _get(resolved, path.rsplit(".", 1)[0]) if "." in path else resolved
            parent[path.rsplit(".", 1)[-1]] = float(_get(resolved, path))
    for path, fixed in LOCKED.items():
        if _get(resolved, path) != fixed:
            problems.append(f"{path!r} is a locked safety field and must be {fixed!r}")
    for path, allowed in ENUMS.items():
        if _get(resolved, path) not in allowed:
            problems.append(f"{path!r} must be one of {allowed}, got {_get(resolved, path)!r}")
    if not isinstance(ablations, list) or any(a not in ABLATIONS for a in ablations):
        problems.append(f"evaluation.ablations must be a list of {sorted(ABLATIONS)}")
    elif ablations and not allow_evaluation:
        problems.append("evaluation.ablations are benchmark-only (r3 §19.3) and cannot be used by the product")
    else:
        resolved["evaluation"]["ablations"] = sorted(set(ablations))
        if "multi_candidate" in ablations:
            resolved["analysis"].update(max_reference_finalists=1, max_reference_shortlist=1)
        if "distributed_anchors" in ablations:
            resolved["registration"].update(min_validation_anchors=1, min_anchor_quadrants=1)
    if resolved["input_policy"]["decoder_backend"] == "pyav_test" and not allow_test_backends:
        problems.append("decoder_backend 'pyav_test' is a test-only backend and cannot be used by the product")
    for path, (lo, hi) in RANGES.items():
        v = _get(resolved, path)
        if not (lo <= v <= hi):
            problems.append(f"{path!r}={v!r} outside [{lo}, {hi}]")
    for path, v in _leaves(resolved):
        if isinstance(v, (int, float)) and not isinstance(v, bool) and path not in RANGES and v <= 0:
            problems.append(f"{path!r} must be positive, got {v!r}")
    _check_combinations(resolved, problems)
    if problems:
        raise ConfigError(problems)
    return resolved


PROCESSED_PRESETS = ("standard", "gentle", "strong")  # standard bundle plus explicit legacy recipes


def _check_combinations(c: dict[str, Any], problems: list[str]) -> None:
    a, s, r, comp = c["analysis"], c["selection"], c["registration"], c["composite"]
    presets = c["processing"]["presets"]
    if any(p not in PROCESSED_PRESETS for p in presets) or len(set(presets)) != len(presets):
        problems.append(f"processing.presets must be distinct names from {PROCESSED_PRESETS}")
    if "standard" in presets and len(presets) != 1:
        problems.append("processing.presets standard cannot be combined with legacy presets")
    if a["low_digital_level"] >= a["high_digital_level"]:
        problems.append("analysis.low_digital_level must be below analysis.high_digital_level")
    if a["max_reference_finalists"] > a["max_reference_shortlist"]:
        problems.append("max_reference_finalists cannot exceed max_reference_shortlist")
    if s["max_selected_frames"] > a["max_detailed_candidates"]:
        problems.append("max_selected_frames cannot exceed max_detailed_candidates")
    if s["max_selected_frames"] < s["min_consensus_observations"]:
        problems.append("max_selected_frames must allow min_consensus_observations")
    lo, hi = r["crosspower_band_cycles_per_px"] if len(r["crosspower_band_cycles_per_px"]) == 2 else (1, 0)
    if not (0.0 < lo < hi <= 0.5):
        problems.append("registration.crosspower_band_cycles_per_px must be [lo, hi] with 0 < lo < hi <= 0.5")
    sig = r["bandpass_sigmas_native_px"]
    if len(sig) != 2 or not (0 < sig[0] < sig[1]):
        problems.append("registration.bandpass_sigmas_native_px must be [s_low, s_high] with 0 < s_low < s_high")
    if r["disagreement_warn_px"] >= r["disagreement_reject_px"]:
        problems.append("registration.disagreement_warn_px must be below disagreement_reject_px")
    ens = r["ensemble"]
    if "E1_native_bandlimited_pc" not in ens:
        problems.append("registration.ensemble must contain the primary estimator E1_native_bandlimited_pc")
    unknown = [m for m in ens if m not in KNOWN_ENSEMBLE_MEMBERS]
    if unknown:
        problems.append(f"registration.ensemble has unknown members {unknown}")
    if len(set(ens)) != len(ens):
        problems.append("registration.ensemble has duplicate members")
    if r["initial_median_residual_limit_px"] > r["initial_p90_residual_limit_px"]:
        problems.append("median residual limit cannot exceed the p90 residual limit")
    ctx = comp["context_sizes_native_px"]
    if not ctx or any(x < comp["cell_size_native_px"] for x in ctx) or ctx != sorted(ctx):
        problems.append("composite.context_sizes_native_px must be ascending and at least the cell size")
    codecs = c["input_policy"]["allowed_codecs"]
    if not codecs or "h264" not in codecs or any(not isinstance(x, str) or not x for x in codecs):
        problems.append("input_policy.allowed_codecs must be non-empty codec tags and include h264 (r3 §2.1)")
    fmts = c["input_policy"]["allowed_codec_pixel_formats"]
    if not fmts or any(len(f) != 4 and f not in ("GRAY",) for f in fmts):
        problems.append("input_policy.allowed_codec_pixel_formats must be non-empty FourCC strings")


def canonical_json(config: dict[str, Any]) -> str:
    """Stable serialisation used for identity hashing and for config_*.json files."""
    return json.dumps(config, sort_keys=True, indent=2, ensure_ascii=False)
