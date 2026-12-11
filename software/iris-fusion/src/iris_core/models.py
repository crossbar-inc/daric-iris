"""Typed records, status enums and conventions shared across the core (r3 §4.1, §6.3, §9.5, §13.1).

Records are frozen dataclasses so that decisions cannot be mutated after they are made; new decisions produce new
records. Serialisation goes through ``to_json_dict`` so enum values and tuples are written explicitly.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from typing import Any

# --- Fixed conventions -------------------------------------------------------------------------------------------

INVALID_SLOT = 65535  # I05: sentinel source slot for invalid output pixels
CANONICAL_CONVERSION_ID = "bgr24_to_opencv_gray8_v1"  # r3 §7.1
ROUNDING_RULE = "nearest_ties_away_from_zero"  # r3 §9.5
MAPPING_DIRECTION = "reference_to_source"  # source = origin + output + applied
PIXEL_COORDINATE_CONVENTION = "zero_based_xy_pixel_centers"
CROP_CONVENTION = "xyxy_half_open"
SCORE_QUANTUM = 1e-6  # r3 §16.2: decision scores are quantised before comparisons


class OutputClass(enum.StrEnum):
    """Artifact taxonomy (r3 §4.1). Never conflate source identity, geometry and physical correctness."""

    SOURCE_REFERENCE = "SOURCE_REFERENCE"
    SOURCE_COMPOSITE = "SOURCE_COMPOSITE"
    NUMERICAL_VIEW = "NUMERICAL_VIEW"
    GENERATIVE_ILLUSTRATION = "GENERATIVE_ILLUSTRATION"

    @property
    def user_label(self) -> str:
        return {
            OutputClass.SOURCE_REFERENCE: "Recorded source view",
            OutputClass.SOURCE_COMPOSITE: "Source-derived inspection composite",
            OutputClass.NUMERICAL_VIEW: "Processed viewing aid",
            OutputClass.GENERATIVE_ILLUSTRATION: "AI illustration — structures may be altered or invented",
        }[self]

    @property
    def is_primary(self) -> bool:
        """Primary outputs carry exact source samples (I02); derivatives never do."""
        return self in (OutputClass.SOURCE_REFERENCE, OutputClass.SOURCE_COMPOSITE)


class JobStatus(enum.StrEnum):
    RUNNING = "running"
    NEEDS_REVIEW = "needs_review"
    COMPLETE = "complete"
    CANCELLED = "cancelled"
    FAILED = "failed"


class SourceVerification(enum.StrEnum):
    NOT_RUN = "not_run"
    PASSED = "passed"
    FAILED = "failed"
    PARTIAL = "partial"


class AlignmentStatus(enum.StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_VALIDATED = "partially_validated"
    LOCAL_AMBIGUITY = "local_ambiguity"
    INSUFFICIENT = "insufficient"
    UNSUPPORTED_MOTION = "unsupported_motion"


class SelectionStatus(enum.StrEnum):
    AUTOMATIC = "automatic"
    USER_ADJUSTED = "user_adjusted"
    INSUFFICIENT_CANDIDATES = "insufficient_candidates"


class GeometryStatus(enum.StrEnum):
    """Per-frame geometry status (r3 §6.3). ``inferred`` frames are eligible but not locally validated."""

    REFERENCE = "reference"
    VALIDATED = "validated"
    INFERRED = "inferred"
    AMBIGUOUS = "ambiguous"
    REJECTED = "rejected"

    @property
    def eligible(self) -> bool:
        return self in (GeometryStatus.REFERENCE, GeometryStatus.VALIDATED, GeometryStatus.INFERRED)


class LocalAlignmentCode(enum.IntEnum):
    """Codes stored in maps/local_alignment_status.png (r3 §13.2.1)."""

    NO_DATA = 0
    MEASURED = 1
    INFERRED = 2
    CONTRADICTION = 3
    AMBIGUOUS = 4


# --- Deterministic arithmetic -----------------------------------------------------------------------------------


def round_half_away_from_zero(value: float) -> int:
    """Nearest integer with ties away from zero (r3 §9.5). Independent of Python/NumPy/OpenCV rounding modes."""
    if not math.isfinite(value):
        raise ValueError(f"cannot round non-finite value {value!r}")
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def quantize_score(value: float, quantum: float = SCORE_QUANTUM) -> float:
    """Quantise a decision score to a fixed grid so ties are decided by explicit rules, not float noise."""
    if not math.isfinite(value):
        raise ValueError(f"cannot quantise non-finite score {value!r}")
    return round_half_away_from_zero(value / quantum) * quantum


# --- Records -----------------------------------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None  # JSON has no NaN; absent measurements are null, never a fake zero
    return value


class Record:
    """Mixin giving frozen dataclasses an explicit JSON form."""

    def to_json_dict(self) -> dict[str, Any]:
        return _jsonable(self)


@dataclasses.dataclass(frozen=True)
class OutputGeometry(Record):
    """Output raster placement in the (unrotated) reference raster (r3 §13.1)."""

    origin_x: int
    origin_y: int
    width: int
    height: int
    axis_permutation: str = "identity"
    pixel_coordinate_convention: str = PIXEL_COORDINATE_CONVENTION
    crop_convention: str = CROP_CONVENTION

    def __post_init__(self) -> None:
        for name in ("origin_x", "origin_y", "width", "height"):
            if not isinstance(getattr(self, name), int):
                raise TypeError(f"OutputGeometry.{name} must be int")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("OutputGeometry width/height must be positive")
        if self.axis_permutation != "identity":
            raise ValueError("V1 keeps the coded raster orientation; only 'identity' is supported (r3 §7.1)")

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return (self.origin_x, self.origin_y, self.origin_x + self.width, self.origin_y + self.height)


@dataclasses.dataclass(frozen=True)
class FrameRecord(Record):
    """Identity of one decoded source frame (r3 §13.1)."""

    source_slot: int
    decoded_ordinal: int
    time_ms: float | None
    timestamp_source: str
    source_raster_width: int
    source_raster_height: int
    canonical_raster_sha256: str
    original_input_sha256: str
    canonical_dtype: str = "uint8"
    conversion_id: str = CANONICAL_CONVERSION_ID
    pts: int | None = None
    time_base_num: int | None = None
    time_base_den: int | None = None
    picture_type: str | None = None
    appearance_group: int = -1
    geometry_status: GeometryStatus = GeometryStatus.INFERRED

    def __post_init__(self) -> None:
        if not (0 <= self.source_slot < INVALID_SLOT):
            raise ValueError(f"source_slot {self.source_slot} outside [0, {INVALID_SLOT})")
        if self.decoded_ordinal < 0:
            raise ValueError("decoded_ordinal must be non-negative")


@dataclasses.dataclass(frozen=True)
class TranslationRecord(Record):
    """Reference→source translation for one source (r3 §9.3–§9.5, §13.1)."""

    source_slot: int
    fitted_dx: float
    fitted_dy: float
    applied_dx: int
    applied_dy: int
    estimator_ensemble: dict[str, tuple[float, float] | None] = dataclasses.field(default_factory=dict)
    estimator_disagreement_px: float | None = None
    integer_ambiguous: bool = False
    fixed_pattern_suspected: bool = False
    global_peak_ambiguity_ratio: float | None = None
    validation_path: tuple[int, ...] | None = None
    loop_closure_px: float | None = None
    status: GeometryStatus = GeometryStatus.INFERRED
    rejection_reasons: tuple[str, ...] = ()
    mapping_direction: str = MAPPING_DIRECTION
    rounding_rule: str = ROUNDING_RULE

    def __post_init__(self) -> None:
        if self.applied_dx != round_half_away_from_zero(self.fitted_dx) or self.applied_dy != round_half_away_from_zero(
            self.fitted_dy
        ):
            raise ValueError("applied offsets must equal round_half_away_from_zero(fitted) (r3 §9.5)")


@dataclasses.dataclass(frozen=True)
class ArtifactRecord(Record):
    """A persisted artifact and its lineage (r3 §13, I07, I12)."""

    relpath: str
    sha256: str
    output_class: OutputClass
    parent_sha256: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if "\\" in self.relpath or self.relpath.startswith("/") or ".." in self.relpath.split("/"):
            raise ValueError(f"artifact path must be a safe relative POSIX path: {self.relpath!r}")
        if self.output_class is OutputClass.NUMERICAL_VIEW and not self.parent_sha256:
            raise ValueError("a numerical view must reference its immutable parent by hash (I07)")
