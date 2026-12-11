"""Package publication and independent verification, including deliberate corruption (r3 §13.3–§13.5; T25–T27)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from iris_core.consensus import ConsensusEligibility
from iris_core.frame_store import FrameStore
from iris_core.hashing import file_sha256
from iris_core.imageio import read_png, write_png
from iris_core.models import INVALID_SLOT, FrameRecord, GeometryStatus, OutputGeometry, TranslationRecord
from iris_core.products import PrimaryDecisions, write_package
from iris_core.verify import verify_run

ORDINALS = [3, 5, 8, 11, 20]
SHIFTS = {0: (2, -1), 1: (-3, 2), 2: (0, 0), 3: (1, 3), 4: (-2, -2)}  # slot 2 is the reference


def _build(tmp_path: Path, seed: int = 0, extra_files: dict[str, bytes] | None = None,
           groups: dict[int, int] | None = None, decoder_extra: dict | None = None,
           contiguous_composite: bool = False) -> tuple[Path, dict]:
    """A small verified package; ``groups`` (slot -> appearance group) adds appearance-group consensus views;
    ``decoder_extra`` adds decoder facts to the manifest (e.g. orientation metadata)."""
    rng = np.random.default_rng(seed)
    h, w = 64, 80
    raw = {o: rng.integers(0, 8, (h, w), dtype=np.uint8) * 30 for o in ORDINALS}  # few levels -> ties exercised
    store = FrameStore.build(tmp_path / "scratch", [(o, raw[o], o * 900.0) for o in ORDINALS])
    geom = OutputGeometry(origin_x=4, origin_y=3, width=70, height=58)
    trs = [TranslationRecord(s, float(dx), float(dy), dx, dy, status=GeometryStatus.REFERENCE if s == 2 else GeometryStatus.INFERRED)
           for s, (dx, dy) in SHIFTS.items()]
    elig = ConsensusEligibility(tuple(range(5)), {s: SHIFTS[s] for s in range(5)}, excluded_rects={1: ((5, 5, 20, 15),)},
                                validated_slots=frozenset({2, 3}), appearance_groups=groups or {})
    # composite: random slot per pixel among sources whose coordinate is inside the raster, else invalid
    comp = np.full((geom.height, geom.width), INVALID_SLOT, np.uint16)
    choice = rng.integers(0, 5, comp.shape)
    if contiguous_composite:  # bounded seam-processing fixture: two regions instead of thousands of random islands
        choice[:, :geom.width // 2] = 0
        choice[:, geom.width // 2:] = 2
    for y in range(geom.height):
        for x in range(geom.width):
            for k in range(5):
                s = int((choice[y, x] + k) % 5)
                dx, dy = SHIFTS[s]
                if 0 <= geom.origin_x + x + dx < w and 0 <= geom.origin_y + y + dy < h:
                    comp[y, x] = s
                    break
    comp[:, :3] = INVALID_SLOT  # deliberate unsupported band: sentinel/mask/zero handling is always exercised
    recs = [FrameRecord(source_slot=r.slot, decoded_ordinal=r.ordinal, time_ms=r.time_ms, timestamp_source="opencv_pos_msec",
                        source_raster_width=w, source_raster_height=h, canonical_raster_sha256=r.raster_sha256,
                        original_input_sha256="0" * 64) for r in store.records]
    path, report = write_package(tmp_path / "out", store, recs, PrimaryDecisions(geom, 2, trs, elig, comp),
                                 {"input": {"filename": "synthetic.mp4", "sha256": "0" * 64},
                                  "decoder": {"backend": "opencv_ffmpeg", **(decoder_extra or {})}},
                                 extra_files=extra_files)
    return path, report


@pytest.fixture(scope="module")
def package(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("pkg"))


def _copy(pkg: Path, tmp_path: Path) -> Path:
    dst = tmp_path / pkg.name
    shutil.copytree(pkg, dst)
    return dst


def _rehash(pkg: Path) -> None:
    """Simulate a buggy writer that recomputes hashes after corrupting content (hash checks then pass)."""
    idx_path = pkg / "provenance/file_hashes.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    for e in idx["files"]:
        e["sha256"] = file_sha256(pkg / e["path"])
    idx_path.write_text(json.dumps(idx), encoding="utf-8")
    man = json.loads((pkg / "manifest.json").read_text(encoding="utf-8"))
    man["file_hash_index_sha256"] = file_sha256(idx_path)
    (pkg / "manifest.json").write_text(json.dumps(man), encoding="utf-8")


def _failed(report, needle):
    return [c for c in report["checks"] if not c["passed"] and needle in c["check"]]


def test_published_package_passes_and_is_complete(package):
    path, report = package
    assert report["passed"] and report["status"] == "passed" and len(path.name) <= 25 and not path.name.endswith("FAILED")
    man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"]["source_verification"] == "passed" and man["status"]["job_status"] == "complete"
    assert {p["name"] for p in man["products"]} == {"reference", "consensus", "best_region"}
    for name in ("reference", "consensus", "best_region"):
        c = report["counts"][name]
        assert c["pixels_checked"] == c["valid_pixels"] > 0 and c["source_mismatches"] == 0 == c["coordinate_failures"]
    assert not list(path.parent.glob(".partial-*"))  # no partial folder left
    assert verify_run(path)["passed"]  # re-verification from disk is repeatable


def test_t25_changed_file_fails_hash_check(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    img = read_png(pkg / "images/best_region_source.png")
    img[10, 10] ^= 1
    write_png(pkg / "images/best_region_source.png", img)
    rep = verify_run(pkg)
    assert not rep["passed"] and _failed(rep, "file hashes match")


def test_t27_corrupted_pixel_found_at_exact_coordinate_even_with_consistent_hashes(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    img = read_png(pkg / "images/best_region_source.png")
    img[17, 23] = (int(img[17, 23]) + 1) % 256
    write_png(pkg / "images/best_region_source.png", img)
    _rehash(pkg)
    rep = verify_run(pkg)
    bad = _failed(rep, "best_region: every valid pixel equals")
    assert not rep["passed"] and bad and bad[0]["first_failures"][0]["x"] == 23 and bad[0]["first_failures"][0]["y"] == 17
    assert rep["counts"]["best_region"]["source_mismatches"] == 1


def test_t27_corrupted_slot_map_detected(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    smap = np.load(pkg / "maps/composite_source_slot.npy")
    img = read_png(pkg / "images/best_region_source.png")
    reg = json.loads((pkg / "provenance/registration.json").read_text(encoding="utf-8"))
    g = reg["output_geometry"]
    frames = {r["source_slot"]: read_png(pkg / r["png"]) for r in json.loads((pkg / "provenance/frames.json").read_text())["frames"]}
    # find a pixel where pointing at another slot would give a different (in-raster) value
    for y, x in zip(*np.nonzero(smap != INVALID_SLOT), strict=False):
        for s in range(5):
            dx, dy = SHIFTS[s]
            sx, sy = g["origin_x"] + x + dx, g["origin_y"] + y + dy
            if s != smap[y, x] and 0 <= sx < 80 and 0 <= sy < 64 and frames[s][sy, sx] != img[y, x]:
                smap[y, x] = s
                break
        else:
            continue
        break
    np.save(pkg / "maps/composite_source_slot.npy", smap)
    _rehash(pkg)
    rep = verify_run(pkg)
    assert not rep["passed"] and rep["counts"]["best_region"]["source_mismatches"] == 1


def test_t27_translation_record_corruption_and_negative_index_coordinates(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    reg_path = pkg / "provenance/registration.json"
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    for t in reg["translations"]:
        if t["source_slot"] == 4:
            t["applied_dx"], t["applied_dy"] = -40, -30  # maps many pixels to negative source coordinates
    reg_path.write_text(json.dumps(reg), encoding="utf-8")
    _rehash(pkg)
    rep = verify_run(pkg)
    assert not rep["passed"]
    assert rep["counts"]["best_region"]["coordinate_failures"] > 0  # explicit bounds check, no silent wrap-around


def test_t25_canonical_frame_change_detected(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    fpath = pkg / "sources/selected/frame_00000008.png"
    f = read_png(fpath)
    f[0, 0] ^= 0xFF
    write_png(fpath, f)
    _rehash(pkg)
    rep = verify_run(pkg)
    assert not rep["passed"] and _failed(rep, "canonical frame rasters match")


def test_t27_tie_rule_violation_detected_even_though_value_is_correct(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    smap = np.load(pkg / "maps/consensus_source_slot.npy")
    img = read_png(pkg / "images/consensus_source.png")
    reg = json.loads((pkg / "provenance/registration.json").read_text(encoding="utf-8"))
    g = reg["output_geometry"]
    frames = {r["source_slot"]: read_png(pkg / r["png"]) for r in json.loads((pkg / "provenance/frames.json").read_text())["frames"]}
    done = False
    for y, x in zip(*np.nonzero(smap != INVALID_SLOT), strict=False):
        cur = int(smap[y, x])
        for s in range(cur + 1, 5):  # a LATER ordinal holding the same value: provenance wrong, value right
            dx, dy = SHIFTS[s]
            sx, sy = g["origin_x"] + x + dx, g["origin_y"] + y + dy
            in_excl = s == 1 and 5 <= x < 20 and 5 <= y < 15
            if 0 <= sx < 80 and 0 <= sy < 64 and not in_excl and frames[s][sy, sx] == img[y, x]:
                smap[y, x] = s
                done = True
                break
        if done:
            break
    assert done
    np.save(pkg / "maps/consensus_source_slot.npy", smap)
    _rehash(pkg)
    rep = verify_run(pkg)
    assert rep["counts"]["consensus"]["source_mismatches"] == 0  # sample identity alone would not catch it
    assert not rep["passed"] and _failed(rep, "earliest-ordinal tie rule")


def test_invalid_pixel_must_be_zero_and_masks_must_agree(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    smap = np.load(pkg / "maps/composite_source_slot.npy")
    ys, xs = np.nonzero(smap == INVALID_SLOT)
    assert len(ys)
    img = read_png(pkg / "images/best_region_source.png")
    img[ys[0], xs[0]] = 7
    write_png(pkg / "images/best_region_source.png", img)
    _rehash(pkg)
    rep = verify_run(pkg)
    assert not rep["passed"] and _failed(rep, "invalid pixels store 0")


def test_missing_mask_makes_report_partial_not_passed(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    (pkg / "maps/consensus_valid.png").unlink()
    rep = verify_run(pkg)
    assert rep["passed"] is False and rep["status"] in ("partial", "failed")


def test_pickled_or_object_maps_are_rejected(package, tmp_path):
    pkg = _copy(package[0], tmp_path)
    np.save(pkg / "maps/composite_source_slot.npy", np.array([{"evil": 1}], dtype=object), allow_pickle=True)
    _rehash(pkg)
    rep = verify_run(pkg)
    assert rep["passed"] is False and rep["incomplete"] is True


def test_failed_verification_is_published_as_failed(tmp_path, monkeypatch):
    import iris_core.products as products

    monkeypatch.setattr(products, "verify_run", lambda p, scope, progress=None: {"passed": False, "status": "failed",
                                                                                "checks": []})
    path, report = _build(tmp_path)
    assert path.name.endswith(".FAILED")
    man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    assert man["status"]["job_status"] == "failed" and man["status"]["source_verification"] == "failed"


def _without_time(report: dict) -> dict:
    return {k: v for k, v in report.items() if k != "elapsed_s"}


def test_parallel_package_writing_gives_the_same_bytes(tmp_path, monkeypatch):
    """IRIS-037 P1.6: the source frames are encoded on parallel threads and written in order. Every file is byte for
    byte that of a one-thread run, except those carrying the run's identity and timing."""
    from iris_core import runtime

    def files(root: Path) -> dict[str, bytes]:
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    built = {}
    for n in (1, 8):
        monkeypatch.setattr(runtime, "FILE_THREADS_MAX", n)
        built[n] = files(_build(tmp_path / f"threads{n}", groups={0: 0, 1: 0, 2: 0, 3: 1, 4: 1})[0])
    assert built[1].keys() == built[8].keys() and any(k.startswith("sources/selected/") for k in built[1])
    differ = {k for k in built[1] if built[1][k] != built[8][k]}
    assert differ <= {"manifest.json", "provenance/file_hashes.json", "provenance/verification.json"}, differ
    reports = [_without_time(json.loads(built[n]["provenance/verification.json"])) for n in (1, 8)]
    assert reports[0] == reports[1]


@pytest.mark.parametrize("damage", ["none", "pixel", "missing_mask"])
def test_parallel_verification_reports_exactly_what_sequential_verification_does(package, tmp_path, monkeypatch, damage):
    """IRIS-037 P1.6: files, frames and products are checked on parallel threads; the checks, counts and their order are
    those of a sequential verification, also when a check fails or a missing file stops it part way."""
    import iris_core.verify as verify

    pkg = _copy(package[0], tmp_path)
    if damage == "pixel":
        img = read_png(pkg / "images/best_region_source.png")
        img[17, 23] = (int(img[17, 23]) + 1) % 256
        write_png(pkg / "images/best_region_source.png", img)
        _rehash(pkg)
    elif damage == "missing_mask":
        (pkg / "maps/consensus_valid.png").unlink()  # the second product raises; later products' checks are not reported
    reports = {}
    for n in (1, 8):
        monkeypatch.setattr(verify, "THREADS", n)
        reports[n] = _without_time(verify_run(pkg))
    assert json.dumps(reports[1]) == json.dumps(reports[8])  # same content and key order: verification.json is compared
    assert reports[1]["passed"] is (damage == "none")
    if damage == "missing_mask":
        assert reports[1]["incomplete"] and not any(c["check"].startswith("best_region:") for c in reports[1]["checks"])
