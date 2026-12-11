import math

import pytest

from iris_core.models import (
    INVALID_SLOT,
    ArtifactRecord,
    FrameRecord,
    GeometryStatus,
    OutputClass,
    OutputGeometry,
    TranslationRecord,
    quantize_score,
    round_half_away_from_zero,
)


@pytest.mark.parametrize(
    "value,expected",
    [(0.5, 1), (-0.5, -1), (1.5, 2), (-1.5, -2), (2.5, 3), (-2.5, -3), (0.4999999, 0), (-0.4999999, 0),
     (0.0, 0), (-0.0, 0), (3.2, 3), (-3.7, -4), (123456.5, 123457)],
)
def test_round_half_away_from_zero(value, expected):
    assert round_half_away_from_zero(value) == expected


def test_round_differs_from_python_and_numpy_bankers_rounding():
    import numpy as np

    assert round(2.5) == 2 and np.rint(2.5) == 2  # the rule we must NOT rely on (r3 §9.5)
    assert round_half_away_from_zero(2.5) == 3


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_round_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        round_half_away_from_zero(bad)


def test_quantize_score_is_deterministic():
    assert quantize_score(0.1234564) == pytest.approx(0.123456)
    assert quantize_score(0.1234565) == pytest.approx(0.123457)
    assert quantize_score(-0.1234565) == pytest.approx(-0.123457)


def test_output_class_primary_and_labels():
    assert OutputClass.SOURCE_COMPOSITE.is_primary and OutputClass.SOURCE_REFERENCE.is_primary
    assert not OutputClass.NUMERICAL_VIEW.is_primary and not OutputClass.GENERATIVE_ILLUSTRATION.is_primary
    assert OutputClass.NUMERICAL_VIEW.user_label == "Processed viewing aid"  # [r3-D5]: no "not unchanged ..." tail
    assert "may be altered or invented" in OutputClass.GENERATIVE_ILLUSTRATION.user_label


def test_geometry_status_eligibility():
    assert GeometryStatus.INFERRED.eligible and GeometryStatus.VALIDATED.eligible and GeometryStatus.REFERENCE.eligible
    assert not GeometryStatus.AMBIGUOUS.eligible and not GeometryStatus.REJECTED.eligible


def test_output_geometry_validation():
    g = OutputGeometry(10, 20, 30, 40)
    assert g.xyxy == (10, 20, 40, 60)
    with pytest.raises(ValueError):
        OutputGeometry(0, 0, 0, 5)
    with pytest.raises(TypeError):
        OutputGeometry(0.5, 0, 5, 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        OutputGeometry(0, 0, 5, 5, axis_permutation="transpose")


def _frame(**kw):
    base = dict(source_slot=0, decoded_ordinal=0, time_ms=0.0, timestamp_source="opencv_pos_msec",
                source_raster_width=4, source_raster_height=4, canonical_raster_sha256="0" * 64, original_input_sha256="1" * 64)
    base.update(kw)
    return FrameRecord(**base)


def test_frame_record_slot_bounds():
    _frame(source_slot=INVALID_SLOT - 1)
    with pytest.raises(ValueError):
        _frame(source_slot=INVALID_SLOT)
    with pytest.raises(ValueError):
        _frame(decoded_ordinal=-1)


def test_translation_record_requires_declared_rounding():
    TranslationRecord(source_slot=1, fitted_dx=0.5, fitted_dy=-0.5, applied_dx=1, applied_dy=-1)
    with pytest.raises(ValueError):
        TranslationRecord(source_slot=1, fitted_dx=0.5, fitted_dy=0.0, applied_dx=0, applied_dy=0)


def test_translation_record_json_has_no_nan():
    t = TranslationRecord(source_slot=2, fitted_dx=0.2, fitted_dy=0.1, applied_dx=0, applied_dy=0,
                          estimator_disagreement_px=math.nan, estimator_ensemble={"E1": (0.2, 0.1), "E3": None})
    d = t.to_json_dict()
    assert d["estimator_disagreement_px"] is None
    assert d["estimator_ensemble"]["E1"] == [0.2, 0.1]
    assert d["status"] == "inferred" and d["mapping_direction"] == "reference_to_source"


def test_artifact_record_paths_and_lineage():
    ArtifactRecord("images/consensus_source.png", "a" * 64, OutputClass.SOURCE_COMPOSITE)
    for bad in ("../x.png", "/abs.png", "images\\x.png"):
        with pytest.raises(ValueError):
            ArtifactRecord(bad, "a" * 64, OutputClass.SOURCE_COMPOSITE)
    with pytest.raises(ValueError):
        ArtifactRecord("views/v.png", "a" * 64, OutputClass.NUMERICAL_VIEW)  # I07: derivative needs a parent
    ArtifactRecord("views/v.png", "a" * 64, OutputClass.NUMERICAL_VIEW, parent_sha256=("b" * 64,))
