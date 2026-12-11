"""Scan-independent app orchestration of the qualified offline GDS worker.

No GUI, scan input, raw geometry imports or alignment. Only complete checked packs
are published; unique attempt directories preserve failures and cancellations.
"""

from __future__ import annotations

import importlib.metadata
import math
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from . import gds_inspection as inspection
from .hashing import file_sha256
from .layout_backend import validate_request
from .layout_process import OfflineBudget, run_backend
from .layout_reference_pack import _save


@dataclass(frozen=True)
class RawLayout:
    path: Path
    sha256: str
    inventory: dict
    attempt: Path

    @property
    def layers(self) -> tuple[tuple[int, int], ...]:
        return tuple(sorted({(x["layer"], x["datatype"]) for x in self.inventory["layers"]
                             if x["kind"] in ("BOUNDARY", "PATH", "BOX")}))


@dataclass(frozen=True)
class PreparationSettings:
    cell: str
    layers: tuple[tuple[int, int], ...]
    pitch_um: float = 2.0

    def request(self, raw: RawLayout) -> dict:
        request = {"operation": "prepare_offline", "path": str(raw.path), "cell": self.cell,
                   "layers": [list(p) for p in self.layers], "pitch_um": self.pitch_um,
                   "extent_um": None, "resume_directories": []}
        validate_request(request)
        if self.cell not in raw.inventory["top_cells"]:
            raise ValueError("Choose a top cell listed in this GDS file")
        if any(p not in raw.layers for p in self.layers):
            raise ValueError("Choose geometry layers listed in this GDS file")
        unit = raw.inventory["units"]["db_meters"] * 1e6
        multiple = self.pitch_um / unit
        if multiple < 1 or not math.isclose(multiple, round(multiple), rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Layout pixel size must be a whole multiple of the GDS database unit ({unit:g} µm)")
        return request


def require_runtime() -> None:
    """Verify pinned metadata without loading geometry libraries in the GUI."""
    frozen = getattr(sys, "frozen", False)
    if sys.platform != "win32":
        raise ValueError("Raw GDS preparation requires Windows")
    if frozen and not Path(sys.executable).with_name("iris-gds.exe").is_file():
        raise ValueError("The GDS converter is missing. Reinstall IRIS Fusion using the current installer.")
    for name, expected in (("klayout", "0.30.9"), ("gdstk", "1.0.1"), ("iris-native", "0.1.0")):
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            version = None
        if version != expected:
            remedy = "Reinstall IRIS Fusion using the current installer." if frozen else "Run uv sync --locked."
            raise ValueError(f"Raw GDS preparation needs {name} {expected}. {remedy}")


def inspect_raw(path: Path, library: Path, *, cancel_check=None, progress=None) -> RawLayout:
    require_runtime()
    check, report = cancel_check or (lambda: None), progress or (lambda *_: None)
    check()
    source = Path(path).resolve(strict=True)
    if not source.is_file():
        raise ValueError("Choose a raw GDS file")
    library = Path(library).resolve()
    library.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(library).free < 4 * 2**30:
        raise ValueError("GDS preparation needs at least 4 GiB free in its output drive")
    attempt = library / (source.stem[:64] + "-" + uuid.uuid4().hex[:12])
    attempt.mkdir()
    record = {"schema": "iris.app-gds-preparation.v1", "source": str(source), "status": "inspecting"}
    started = time.monotonic()
    try:
        report("Checking original GDS identity", None, None)
        before = file_sha256(source, cancel_check=check)
        record["input_sha256"] = before
        work = attempt / "inspection"
        work.mkdir()
        result = run_backend({"operation": "inspect", "path": str(source), "cell": "", "layers": [[0, 0]],
                              "pitch_um": 2, "extent_um": None}, work, cancel_check=check, progress=report)
        if result["result"]["input_sha256"] != before or file_sha256(source, cancel_check=check) != before:
            raise ValueError("Original GDS changed during inspection; choose the file again")
        raw = RawLayout(source, before, result["result"]["inventory"], attempt)
        if not raw.inventory["top_cells"] or not raw.layers:
            raise ValueError("No renderable top cell and geometry layers in this GDS")
        check()
        record.update(status="awaiting_settings", inspection_resources=result["resources"])
        return raw
    except BaseException as exc:
        record.update(status="cancelled" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed", error=str(exc))
        raise
    finally:
        record["elapsed_s"] = time.monotonic() - started
        _save(attempt / "inspection.json", record)


def prepare_raw(raw: RawLayout, settings: PreparationSettings, *, cancel_check=None, progress=None) -> inspection.Reference:
    require_runtime()
    check, report = cancel_check or (lambda: None), progress or (lambda *_: None)
    request = settings.request(raw)
    attempt = raw.attempt.resolve(strict=True)
    record = {"schema": "iris.app-gds-preparation.v1", "status": "preparing", "request": request,
              "input_sha256": raw.sha256}
    # Exclusive work directory: retrying cannot overwrite a prior attempt.
    work = attempt / "preparation"
    work.mkdir()
    started = time.monotonic()
    _save(attempt / "preparation.json", record)
    try:
        report("Checking original GDS before preparation", None, None)
        if file_sha256(raw.path, cancel_check=check) != raw.sha256:
            raise ValueError("Original GDS changed since inspection; choose the file again")
        if shutil.disk_usage(attempt).free < 4 * 2**30:
            raise ValueError("GDS preparation needs at least 4 GiB free in its output drive")
        result = run_backend(request, work, cancel_check=check, progress=report, offline_budget=OfflineBudget())
        record["resources"] = result["resources"]
        if result["result"]["input_sha256"] != raw.sha256:
            raise ValueError("Preparation input identity changed; no reference published")
        report("Verifying finished GDS package", None, None)
        reference = inspection.load_reference(work / "reference.ready", cancel_check=check, progress=report)
        identity = reference.manifest["identity"]
        if (identity["source"]["sha256"] != raw.sha256 or identity["cell"] != settings.cell or
                identity["layers"] != request["layers"] or identity["grid"]["scope"] != "selected_cell_extent" or
                abs(identity["grid"]["pitch_dbu"] * identity["grid"]["dbu_um"] - settings.pitch_um) > 1e-10):
            raise ValueError("Prepared GDS identity/settings mismatch; no reference published")
        report("Final original-file integrity check", None, None)
        if file_sha256(raw.path, cancel_check=check) != raw.sha256:
            raise ValueError("Original GDS changed; no reference published")
        check()
        destination = attempt / "reference"
        reference.root.rename(destination)
        record.update(status="complete", reference="reference", verification=reference.manifest["verification"])
        return replace(reference, root=destination)
    except BaseException as exc:
        record.update(status="cancelled" if isinstance(exc, (InterruptedError, KeyboardInterrupt)) else "failed", error=str(exc))
        raise
    finally:
        record["elapsed_s"] = time.monotonic() - started
        _save(attempt / "preparation.json", record)
