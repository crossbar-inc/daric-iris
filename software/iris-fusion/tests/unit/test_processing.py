"""Processed derivative tier (owner request 2026-10-06; r3 §14.5 [r3-D2]; I07, I12).

Unit level: group averaging is exact, uses the integer applied offsets and the consensus eligibility, and never mixes
appearance groups; harmonization recovers known gains and offsets, blends with nonnegative normalised weights only near
seams, and leaves incompatible seams hard; the blur estimate recovers known radii; deconvolution sharpens without
changing flat brightness. Package level: views are NUMERICAL_VIEW records naming every parent by hash, the verifier
checks them and rejects tampering, primaries never change, previews are adopted only onto an unchanged package, and a
cancelled or failed processed step never fails the published run.
"""

import json
import shutil

import cv2
import numpy as np
import pytest

from iris_core import processing as P
from iris_core.config import ConfigError, resolve_config
from iris_core.imageio import read_png, write_png
from iris_core.orchestrator import run_auto
from iris_core.verify import verify_run
from iris_testkit.chipclip import black, chip_frames, write_clip

SHIFTS = [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4), (5, 2)]


# -- unit level ---------------------------------------------------------------------------------------------------------
def _fake_pkg(tmp_path, frames: dict[int, np.ndarray], offsets, groups, excluded=None, geom=None) -> P._Pkg:
    recs = {}
    for s, arr in frames.items():
        write_png(tmp_path / f"f{s}.png", arr)
        recs[s] = {"png": f"f{s}.png", "decoded_ordinal": 10 + s}
    geom = geom or {"origin_x": 6, "origin_y": 4, "width": 48, "height": 36}
    return P._Pkg(tmp_path, {}, geom, recs, offsets, sorted(frames), excluded or {}, groups, 0)


def test_group_mean_is_exact_aligned_and_never_crosses_groups(tmp_path):
    rng = np.random.default_rng(3)
    f = {s: rng.integers(0, 256, (48, 64), dtype=np.uint8) for s in range(3)}
    f[2][:] = 255  # another appearance group: must never enter group 0's mean
    pkg = _fake_pkg(tmp_path, f, {0: (0, 0), 1: (2, -1), 2: (0, 0)}, {0: 0, 1: 0, 2: 1}, excluded={1: [(0, 0, 10, 8)]})
    mean, count = P._layer(pkg, P._group_slots(pkg, 0))
    ox, oy = 6, 4
    for y, x in ((20, 30), (0, 47), (35, 12), (3, 4)):
        a = int(f[0][oy + y, ox + x])
        if x < 10 and y < 8:  # slot 1 is inside its recorded contradiction rectangle here: left out (r3 §11.1)
            assert count[y, x] == 1 and mean[y, x] == a
        else:
            b = int(f[1][oy + y - 1, ox + x + 2])  # integer applied offset (2, -1): source = origin + output + applied
            assert count[y, x] == 2 and mean[y, x] == pytest.approx((a + b) / 2)
    assert set(np.unique(count).tolist()) <= {1, 2} and mean.max() <= max(f[0].max(), f[1].max())


def test_harmonize_matches_brightness_keeps_contrast_and_blends_convexly_near_seams():
    rng = np.random.default_rng(5)
    tex = cv2.GaussianBlur(rng.uniform(40, 160, (96, 96)).astype(np.float32), (0, 0), 1.0)
    labels = np.zeros((96, 96), np.int32)
    labels[:, 48:] = 1
    regions = [{"id": 0, "slot": 0, "pixels": 96 * 48, "bbox": [0, 0, 48, 96]},
               {"id": 1, "slot": 1, "pixels": 96 * 48, "bbox": [48, 0, 96, 96]}]
    layers = {0: tex, 1: 1.25 * tex + 20.0}  # the same scene under other lighting: brighter, more contrast
    ok = np.ones((96, 96), bool)
    out, own_w, rec = P.harmonize(labels, regions, lambda r: (layers[r["id"]], ok), {"feather_px": 6, "fit_band_px": 16},
                                  lambda *_: None, anchors={0})
    g = {r["id"]: (r["gain"], r["offset_dn"]) for r in rec["regions"]}
    assert g[0] == pytest.approx((1.0, 0.0), abs=1e-3)  # anchored
    h0, h1 = layers[0], g[1][0] * layers[1] + g[1][1]
    band = slice(32, 64)
    assert abs(float(h1[:, band].mean() - h0[:, band].mean())) < 2.5  # brightness matched on the overlap (weak priors)
    assert 0.8 <= g[1][0] < 1.0  # contrast pulled toward the neighbour, kept near 1 by the prior (detail preserved)
    assert np.all(out >= np.minimum(h0, h1) - 1e-3) and np.all(out <= np.maximum(h0, h1) + 1e-3)  # convex blend
    assert np.allclose(out[:, :41], h0[:, :41], atol=1e-3) and np.allclose(out[:, 55:], h1[:, 55:], atol=1e-3)  # own value
    assert np.all(own_w[:, :41] == 1.0) and np.all(own_w[:, 55:] == 1.0)  # beyond the feather nothing is blended
    assert rec["blended_pixels"] > 0 and np.all((own_w >= 0) & (own_w <= 1))
    step_before = np.abs(layers[1][:, 48] - layers[0][:, 47]).mean()
    step_after = np.abs(out[:, 48] - out[:, 47]).mean()
    assert step_after < 0.25 * step_before


def test_incompatible_seam_is_neither_fitted_nor_feathered():
    labels = np.zeros((40, 40), np.int32)
    labels[:, 20:] = 1
    regions = [{"id": 0, "slot": 0, "pixels": 800, "bbox": [0, 0, 20, 40]},
               {"id": 1, "slot": 1, "pixels": 800, "bbox": [20, 0, 40, 40]}]
    layers = {0: np.full((40, 40), 50.0, np.float32), 1: np.full((40, 40), 150.0, np.float32)}
    ok = np.ones((40, 40), bool)
    out, _, rec = P.harmonize(labels, regions, lambda r: (layers[r["id"]], ok), {"feather_px": 6},
                              lambda *_: "relative offset 1.40 px > 1.0 px", anchors={0})
    assert rec["pairs_rejected"] and rec["pairs_rejected"][0]["reason"].startswith("relative offset")
    assert not rec["pairs_fitted"] and rec["blended_pixels"] == 0
    assert np.array_equal(out[:, :20], layers[0][:, :20]) and np.array_equal(out[:, 20:], layers[1][:, 20:])  # hard seam


def _scene(n=512, seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((n, n), 90.0, np.float32)
    for _ in range(90):
        x0, y0 = rng.integers(0, n - 60, 2)
        w, h = rng.integers(8, 100, 2)
        img[y0:y0 + h, x0:x0 + w] = float(rng.integers(30, 220))
    return img


@pytest.mark.parametrize("sigma", [0.8, 1.3, 2.0])
def test_blur_estimate_recovers_known_radii(sigma):
    x = cv2.GaussianBlur(_scene(), (0, 0), sigma) + np.random.default_rng(7).normal(0, 0.7, (512, 512)).astype(np.float32)
    est, info = P.estimate_blur_sigma((np.clip(np.rint(x), 0, 255) / 255.0).astype(np.float32), np.ones((512, 512), bool))
    assert est == pytest.approx(sigma, abs=0.25) and info["edge_samples"] >= P.MIN_EDGE_SAMPLES


def test_blur_estimate_is_unavailable_without_edges():
    flat = np.full((128, 128), 0.5, np.float32)
    est, info = P.estimate_blur_sigma(flat, np.ones(flat.shape, bool))
    assert est is None and info["edge_samples"] < P.MIN_EDGE_SAMPLES
    _, dinfo = P.deconvolve(flat, np.ones(flat.shape, bool), {"method": "wiener", "sigma": None, "k": 0.05})
    assert dinfo["sigma_px"] == P.DEFAULT_SIGMA and "unavailable" in dinfo["sigma_source"]


@pytest.mark.parametrize("cfg", [{"method": "wiener", "sigma": 1.5, "k": 0.01},
                                 {"method": "richardson_lucy", "sigma": 1.5, "iterations": 30}])
def test_deconvolution_sharpens_and_keeps_flat_brightness(cfg):
    sharp = _scene() / 255.0
    blurred = cv2.GaussianBlur(sharp, (0, 0), 1.5)
    valid = np.ones(sharp.shape, bool)
    valid[200:230, 300:340] = False
    out, info = P.deconvolve(blurred.astype(np.float32), valid, cfg)
    inner = (slice(20, -20), slice(20, -20))
    m = valid[inner]
    rmse = lambda a: float(np.sqrt(np.mean((a[inner][m] - sharp[inner][m]) ** 2)))  # noqa: E731
    assert rmse(out) < 0.8 * rmse(blurred)
    assert np.all(out[~valid] == 0)  # invalid stays invalid
    flat = (slice(5, 15), slice(5, 15))  # background far from any edge keeps its brightness
    if np.ptp(sharp[flat]) == 0:
        assert abs(float(out[flat].mean()) - float(sharp[flat].mean())) < 0.5 / 255
    assert info["sigma_source"] == "set"


def test_params_are_validated_and_scoped_to_products():
    with pytest.raises(P.ProcessError, match="never across groups"):
        P.ProcessParams(group_mean=True).validate("consensus")
    with pytest.raises(P.ProcessError, match="best-region composite only"):
        P.ProcessParams(harmonize={"feather_px": 8}).validate("reference")
    with pytest.raises(P.ProcessError, match="no processing stage"):
        P.ProcessParams(unsharp={"amount": 0.5, "sigma": 1.0, "threshold": 0.01}).validate("best_region")
    with pytest.raises(P.ProcessError, match="unknown keys"):
        P.ProcessParams(nlm={"h": 3, "radius": 2}).validate("best_region")
    with pytest.raises(P.ProcessError, match="outside the allowed range"):
        P.ProcessParams(deconvolve={"method": "wiener", "sigma": 9.0}).validate("best_region")
    with pytest.raises(P.ProcessError, match="malformed"):
        P.ProcessParams(nlm={"h": "strong"}).validate("best_region")
    with pytest.raises(P.ProcessError, match="unknown processing parameters"):
        P.ProcessParams.from_json({"group_mean": True, "sharpen_more": 1})
    for name in P.PRESETS:
        P.ProcessParams.preset(name).validate("best_region")
    assert P.ProcessParams.preset("gentle").view_id("best_region", "gentle") != P.ProcessParams.preset("strong").view_id(
        "best_region", "strong")


def test_config_names_only_known_presets():
    assert resolve_config()["processing"] == {"processed_fusion_on_run": True, "presets": ["standard"]}
    with pytest.raises(ConfigError, match="processing.presets"):
        resolve_config({"processing": {"presets": ["dramatic"]}})


# -- package level --------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pkg(tmp_path_factory):
    d = tmp_path_factory.mktemp("processing")
    clip = write_clip(d / "chip.mp4", [black()] + chip_frames(SHIFTS, gains=[1.0, 0.9, 1.1, 0.95, 1.05, 0.85]))
    res = run_auto(clip, d / "auto", requested={"processing": {"presets": ["gentle", "strong"]}})
    assert res.status["job_status"] == "complete" and res.status["source_verification"] == "passed"
    return res


def _copy(res, tmp_path):
    out = tmp_path / res.path.name
    shutil.copytree(res.path, out)
    return out


def test_every_run_builds_the_processed_fusion_after_publication(pkg):
    views = pkg.summary["processed_views"]
    assert [v["preset"] for v in views] == ["gentle", "strong"] and "processed_views_error" not in pkg.summary
    assert pkg.timings["processed_views"] > 0
    recs = P.processed_fusion_views(pkg.path)
    assert set(recs) == {"gentle", "strong"}
    index = {e["path"] for e in json.loads((pkg.path / "provenance/file_hashes.json").read_text(encoding="utf-8"))["files"]}
    for preset, rec in recs.items():
        assert rec["schema"] == "iris.view.v2" and rec["class"] == "NUMERICAL_VIEW" and rec["kind"] == "processed_fusion"
        assert rec["label"] == P.view_label(rec["operation_order"], preset)  # [r3-D5]: no "not unchanged ..." tail
        assert rec["label"].startswith(f"Processed fusion ({preset}) — group-averaged") and "unchanged" not in rec["label"]
        assert rec["operation_order"][:1] == ["group_mean"] and "harmonize" in rec["operation_order"]
        roles = {p["role"] for p in rec["parents"]}
        assert {"parent_image", "source_map", "registration", "frame_records", "seams", "source_frame"} <= roles
        frames = {p["slot"] for p in rec["parents"] if p["role"] == "source_frame"}
        assert frames == {s for g in rec["groups"].values() for s in g["slots"]}
        for o in rec["outputs"].values():
            assert o["path"].startswith("views/") and o["path"] not in index  # outside the primary hash index
        img = read_png(pkg.path / rec["outputs"]["image"]["path"])
        valid = read_png(pkg.path / "maps/composite_valid.png") > 0
        assert np.all(img[~valid] == 0)
        frames_map = read_png(pkg.path / rec["outputs"]["frames_averaged"]["path"])
        assert np.all(frames_map[valid] >= 1)
    rep = verify_run(pkg.path)
    assert rep["passed"], [c for c in rep["checks"] if not c["passed"]]
    assert sum(1 for c in rep["checks"] if "processed view" in c["check"]) == 2


def test_views_never_change_primary_bytes_and_creation_is_idempotent(pkg):
    index = json.loads((pkg.path / "provenance/file_hashes.json").read_text(encoding="utf-8"))
    before = {p.name: p.stat().st_mtime_ns for p in (pkg.path / "views").iterdir()}
    recs = P.create_processed_fusion(pkg.path, ("gentle", "strong"))
    assert [r["preset"] for r in recs] == ["gentle", "strong"]
    assert {p.name: p.stat().st_mtime_ns for p in (pkg.path / "views").iterdir()} == before  # nothing rewritten
    from iris_core.hashing import file_sha256

    assert all(file_sha256(pkg.path / e["path"]) == e["sha256"] for e in index["files"])  # I07: primaries unchanged
    assert not list((pkg.path / "views").glob(".staging-*"))


def test_named_presets_are_exact_copies_with_lineage_and_export(pkg, tmp_path):
    from iris_core.export import export_zip, safe_extract
    from iris_core.hashing import file_sha256

    for preset, stem in (("gentle", "gentle_processed"), ("strong", "medium_processed")):
        rec = P.processed_fusion_views(pkg.path)[preset]
        named = json.loads((pkg.path / f"images/{stem}.json").read_text(encoding="utf-8"))
        assert named["class"] == "NUMERICAL_VIEW" and named["parents"] == rec["parents"]
        assert named["output"]["path"] == f"images/{stem}.png"
        assert file_sha256(pkg.path / named["output"]["path"]) == rec["output"]["sha256"]
        assert named["parameters"] == rec["parameters"]
    assert export_zip(pkg.path, tmp_path / "named.zip")["passed"]
    extracted = safe_extract(tmp_path / "named.zip", tmp_path / "unpacked") / "IRIS"
    assert verify_run(extracted)["passed"]


def test_cached_presets_backfill_without_rendering_or_rewriting_package(pkg, tmp_path, monkeypatch):
    from iris_core.hashing import file_sha256

    run = _copy(pkg, tmp_path)
    for p in (run / "images").glob("*_processed.*"):
        p.unlink()
    assert verify_run(run)["passed"]  # earlier packages remain supported
    before = {p.relative_to(run): (file_sha256(p), p.stat().st_mtime_ns) for p in run.rglob("*") if p.is_file()}

    def no_render(*args, **kwargs):
        pytest.fail("valid cached presets must not be rendered again")

    monkeypatch.setattr(P, "create_processed_view", no_render)
    P.create_processed_fusion(run, ("gentle", "strong"))
    assert all((file_sha256(run / p), (run / p).stat().st_mtime_ns) == state for p, state in before.items())
    after = {p.relative_to(run): (file_sha256(p), p.stat().st_mtime_ns) for p in run.rglob("*") if p.is_file()}
    assert len(after) == len(before) + 4
    P.create_processed_fusion(run, ("gentle", "strong"))
    assert all((file_sha256(run / p), (run / p).stat().st_mtime_ns) == state for p, state in after.items())
    assert verify_run(run)["passed"]


@pytest.mark.parametrize("tamper", ["pixels", "missing_image", "missing_metadata", "malformed", "unknown_key",
                                  "class", "preset", "parent", "output", "view_id", "unlisted_image"])
def test_folder_and_zip_reject_invalid_named_presets(pkg, tmp_path, tamper):
    import zipfile

    from iris_core.export import export_zip, verify_zip

    run = _copy(pkg, tmp_path)
    image, meta = run / "images/gentle_processed.png", run / "images/gentle_processed.json"
    named = json.loads(meta.read_text(encoding="utf-8"))
    if tamper == "pixels":
        image.write_bytes(image.read_bytes() + b"tampered")
    elif tamper == "missing_image":
        image.unlink()
    elif tamper == "missing_metadata":
        meta.unlink()
    elif tamper == "malformed":
        meta.write_text("{", encoding="utf-8")
    elif tamper == "unlisted_image":
        (run / "images/unlisted.png").write_bytes(image.read_bytes())
    else:
        if tamper == "unknown_key":
            named["unexpected"] = True
        elif tamper == "class":
            named["class"] = "SOURCE_COMPOSITE"
        elif tamper == "preset":
            named["preset"] = "strong"
        elif tamper == "parent":
            named["parents"][0]["sha256"] = "0" * 64
        elif tamper == "output":
            named["output"]["path"] = "../outside.png"
        elif tamper == "view_id":
            named["view_id"] = "../outside"
        meta.write_text(json.dumps(named), encoding="utf-8")
    assert not verify_run(run)["passed"]
    target = tmp_path / "invalid.zip"
    with pytest.raises(ValueError, match="archive verification failed"):
        export_zip(run, target)
    assert not target.exists() and not list(tmp_path.glob("*.partial"))
    # Construct an adversarial input directly: publication must never create it.
    with zipfile.ZipFile(target, "x") as z:
        for path in run.rglob("*"):
            if path.is_file():
                z.write(path, f"{run.name}/{path.relative_to(run).as_posix()}")
    assert not verify_zip(target)["passed"]


@pytest.mark.parametrize("collision", ["png", "json"])
def test_named_presets_do_not_overwrite_unrelated_files(pkg, tmp_path, collision):
    run = _copy(pkg, tmp_path)
    for p in (run / "images").glob("gentle_processed.*"):
        p.unlink()
    path = run / f"images/gentle_processed.{collision}"
    path.write_bytes(b"unrelated user file")
    with pytest.raises(P.ProcessError, match="unrelated file"):
        P.create_processed_fusion(run, ["gentle"])
    assert path.read_bytes() == b"unrelated user file"


def test_named_presets_repair_owned_image_but_refuse_changed_parent(pkg, tmp_path):
    run = _copy(pkg, tmp_path)
    image = run / "images/gentle_processed.png"
    image.write_bytes(b"interrupted copy")
    P.create_processed_fusion(run, ["gentle"])
    assert verify_run(run)["passed"]
    rec = P.processed_fusion_views(run)["gentle"]
    parent = run / rec["parents"][0]["path"]
    parent.write_bytes(parent.read_bytes() + b"changed")
    image.unlink()
    with pytest.raises(P.ProcessError, match="preset file changed"):
        P.create_processed_fusion(run, ["gentle"])
    assert not image.exists()


def test_interrupted_named_save_can_resume_from_cached_image(pkg, tmp_path, monkeypatch):
    run = _copy(pkg, tmp_path)
    for p in (run / "images").glob("gentle_processed.*"):
        p.unlink()
    write = P.atomic_write_bytes

    def interrupted(path, data):
        if path.name == "gentle_processed.json":
            raise OSError("simulated storage failure")
        write(path, data)

    monkeypatch.setattr(P, "atomic_write_bytes", interrupted)
    with pytest.raises(OSError, match="storage failure"):
        P.create_processed_fusion(run, ["gentle"])
    assert not verify_run(run)["passed"]
    monkeypatch.setattr(P, "atomic_write_bytes", write)
    P.create_processed_fusion(run, ["gentle"])
    assert verify_run(run)["passed"]


def test_cancelled_cached_backfill_writes_no_named_files(pkg, tmp_path):
    run = _copy(pkg, tmp_path)
    for p in (run / "images").glob("*_processed.*"):
        p.unlink()

    def cancelled():
        raise P.ProcessError("cancelled")

    with pytest.raises(P.ProcessError, match="cancelled"):
        P.create_processed_fusion(run, cancel_check=cancelled)
    assert not list((run / "images").glob("*_processed.*"))
    assert verify_run(run)["passed"]


def test_the_strong_preset_is_visibly_crisper_than_the_gentle_one(pkg):
    """Owner finding R3-8 (2026-10-08): the presets looked the same. Strong's edges were 2 % steeper than gentle's, as
    its denoising undid its sharpening; with the wider, stronger sharpening of [r3-D5] they are clearly steeper."""
    recs = P.processed_fusion_views(pkg.path)
    valid = read_png(pkg.path / "maps/composite_valid.png") > 0
    comp = read_png(pkg.path / "images/best_region_source.png")
    sob = np.hypot(cv2.Sobel(comp, cv2.CV_32F, 1, 0), cv2.Sobel(comp, cv2.CV_32F, 0, 1))
    edges = (sob > np.percentile(sob[valid], 90)) & valid  # the composite's strongest edges
    grad = {p: float(np.hypot(*np.gradient(read_png(pkg.path / r["output"]["path"]).astype(np.float32)))[edges].mean())
            for p, r in recs.items()}
    assert grad["strong"] >= 1.2 * grad["gentle"], grad


def test_a_label_written_before_r3_d5_still_verifies_and_is_shown_without_its_old_tail(pkg, tmp_path):
    run = _copy(pkg, tmp_path)
    rec_path = next((run / "views").glob("best_region-gentle-*.json"))
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    label = rec["label"]
    rec["label"] = label + "; not unchanged source pixels"  # the wording of packages made before [r3-D5]
    rec_path.write_text(json.dumps(rec), encoding="utf-8")
    assert verify_run(run)["passed"]
    assert P.shown_label(rec["label"]) == label
    assert P.shown_label("Processed viewing aid — not unchanged source pixels") == "Processed viewing aid"
    assert P.shown_label(label) == label


@pytest.mark.parametrize("tamper", ["output", "class", "label", "orphan", "parent_hash", "escape"])
def test_verifier_rejects_tampered_processed_views(pkg, tmp_path, tamper):
    run = _copy(pkg, tmp_path)
    rec_path = next((run / "views").glob("best_region-gentle-*.json"))
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    if tamper == "output":
        p = run / rec["outputs"]["frames_averaged"]["path"]
        a = read_png(p)
        a[0, 0] ^= 1
        write_png(p, a)
    elif tamper == "class":
        rec["class"] = "SOURCE_COMPOSITE"  # I12: a derivative never claims a primary class
    elif tamper == "label":
        rec["label"] = "Best-region source composite"  # I12: its label must say it is processed
    elif tamper == "orphan":
        write_png(run / "views/unlisted.png", np.zeros((4, 4), np.uint8))
    elif tamper == "parent_hash":
        frame = next(p for p in rec["parents"] if p["role"] == "source_frame")
        frame["sha256"] = "0" * 64
    elif tamper == "escape":
        rec["parents"][0]["path"] = "../outside.png"
    if tamper in ("class", "label", "parent_hash", "escape"):
        rec_path.write_text(json.dumps(rec), encoding="utf-8")
    rep = verify_run(run)
    assert not rep["passed"]
    failed = " ".join(c["check"] for c in rep["checks"] if not c["passed"])
    assert ("lineage metadata" in failed) if tamper == "orphan" else ("processed view" in failed)


def test_presets_share_group_layers_without_changing_any_output(pkg, tmp_path):
    """create_processed_fusion averages each group once for both presets: outputs and lineage are those of separate runs."""
    run = _copy(pkg, tmp_path)
    shutil.rmtree(run / "views")
    shared = {r["preset"]: r for r in P.create_processed_fusion(run, ("gentle", "strong"))}
    for preset in ("gentle", "strong"):
        img, fields, _, separate = P.render_processed(run, "best_region", P.ProcessParams.preset(preset))
        assert np.array_equal(read_png(run / shared[preset]["output"]["path"]), img)
        assert {q["path"] for q in shared[preset]["parents"]} == set(separate.parents)
    cache: dict = {}
    pkg_obj = P._load(run)
    mean, count = P._layer(pkg_obj, sorted(pkg_obj.eligible)[:2], cache=cache)
    assert not mean.flags.writeable and not count.flags.writeable  # shared layers are never modified in place
    again = P._layer(P._load(run), sorted(pkg_obj.eligible)[:2], cache=cache)
    assert again[0] is mean


def test_other_products_and_previews_with_adoption(pkg, tmp_path):
    run = _copy(pkg, tmp_path)
    rec = P.create_processed_view(run, "reference", P.ProcessParams(group_mean=True, deconvolve={
        "method": "wiener", "sigma": 1.0, "k": 0.05}))
    assert rec["kind"] == "processed" and rec["groups"] and rec["operation_order"] == ["group_mean", "deconvolve"]
    assert rec["deconvolution"]["sigma_source"] == "set" and rec["label"].startswith("Processed view")
    cons = P.create_processed_view(run, "consensus", P.ProcessParams(nlm={"h": 3.0}))
    assert cons["operation_order"] == ["nlm"] and "groups" not in cons
    staged = tmp_path / "preview"
    prev = P.create_processed_view(run, "best_region", P.ProcessParams(group_mean=True, harmonize={"feather_px": 4}),
                                   out_dir=staged)
    assert (staged / prev["output"]["path"]).is_file() and not (run / prev["output"]["path"]).exists()
    P.adopt_view(run, staged, prev["view_id"])
    assert (run / prev["output"]["path"]).is_file()
    assert verify_run(run)["passed"]
    rec2 = json.loads((staged / "views" / f"{prev['view_id']}.json").read_text(encoding="utf-8"))
    rec2["parents"][0]["sha256"] = "f" * 64  # the package no longer matches what the preview was made from
    (staged / "views" / f"{prev['view_id']}.json").write_text(json.dumps(rec2), encoding="utf-8")
    with pytest.raises(P.ProcessError, match="changed since the preview"):
        P.adopt_view(run, staged, prev["view_id"])


def test_display_steps_on_a_previews_stored_base_equal_the_full_computation(pkg, tmp_path):
    """[r3-D4]: a preview keeps its image before the display steps; other display settings applied to it give exactly
    what the full computation gives, so display changes are instant. The base never enters a package."""
    run = _copy(pkg, tmp_path)
    staged = tmp_path / "preview"
    proc = {"group_mean": True, "harmonize": {"feather_px": 8, "fit_band_px": 16, "max_relative_offset_px": 1.0},
            "deconvolve": {"method": "wiener", "sigma": None, "k": 0.05}}
    shown = P.ProcessParams(**proc, unsharp={"amount": 0.2, "sigma": 1.0, "threshold": 3.0 / 255.0})
    rec = P.create_processed_view(run, "best_region", shown, out_dir=staged, keep_base=True)
    base = np.load(staged / "views" / f"{rec['view_id']}.base.npy", allow_pickle=False)
    same, _ = P.display_on_base(run, "best_region", base, shown.view())
    assert np.array_equal(same, read_png(staged / rec["output"]["path"]))
    other = P.ProcessParams(**proc, gamma=1.3, unsharp={"amount": 0.8, "sigma": 1.5, "threshold": 2.0 / 255.0})
    out, stats = P.display_on_base(run, "best_region", base, other.view())
    full, fields, _, _ = P.render_processed(run, "best_region", other)
    assert np.array_equal(out, full) and not np.array_equal(out, same)
    assert stats == {k: v for k, v in fields["statistics"].items() if k != "frames_averaged"}
    plain, _ = P.display_on_base(run, "best_region", base, None)
    assert np.array_equal(plain, P.render_processed(run, "best_region", P.ProcessParams(**proc))[0])
    P.adopt_view(run, staged, rec["view_id"])  # the base is not part of the record: never adopted
    P.create_processed_view(run, "best_region", other, keep_base=True)  # nor written into a package
    assert not list((run / "views").glob("*.npy")) and verify_run(run)["passed"]


def test_a_cancelled_processed_step_keeps_the_verified_package(tmp_path):
    clip = write_clip(tmp_path / "c.mp4", [black()] + chip_frames(SHIFTS[:4], gains=[1.0, 0.9, 1.1, 0.95]))
    state = {"processing": False}

    class Stop(Exception):
        pass

    def progress(stage, done=None, total=None):
        state["processing"] |= stage.startswith(("building the processed fusion", "processing:"))

    def cancel():
        if state["processing"]:
            raise Stop()

    res = run_auto(clip, tmp_path / "out", progress=progress, cancel_check=cancel)
    assert res.status["job_status"] == "complete" and res.status["source_verification"] == "passed"
    assert "Stop" in res.summary["processed_views_error"] and "processed_views" not in res.summary
    assert verify_run(res.path)["passed"]
    assert not list((res.path / "views").glob("*.json")) if (res.path / "views").is_dir() else True
    assert not list((res.path / "views").glob(".staging-*")) if (res.path / "views").is_dir() else True


def test_the_processed_step_can_be_switched_off(tmp_path):
    clip = write_clip(tmp_path / "c.mp4", [black()] + chip_frames(SHIFTS[:4], gains=[1.0, 0.9, 1.1, 0.95]))
    published = []
    res = run_auto(clip, tmp_path / "out", {"processing": {"processed_fusion_on_run": False}},
                   on_published=lambda r, processed_next: published.append(processed_next))
    assert res.status["job_status"] == "complete" and "processed_views" not in res.summary
    assert not (res.path / "views").exists()
    assert published == [False]


def test_the_package_is_announced_verified_before_its_processed_fusion(tmp_path):
    """IRIS-039 P2.1: ``on_published`` comes once, when the package is complete and verified and before any processed
    view exists, so the primary images can be shown while the derivative views are built."""
    clip = write_clip(tmp_path / "c.mp4", [black()] + chip_frames(SHIFTS[:4], gains=[1.0, 0.9, 1.1, 0.95]))
    seen = []

    def published(r, processed_next):
        views = sorted(p.name for p in (r.path / "views").iterdir()) if (r.path / "views").is_dir() else []
        seen.append({"verified": verify_run(r.path)["passed"], "views": views, "next": processed_next,
                     "status": r.status["source_verification"]})

    res = run_auto(clip, tmp_path / "out", on_published=published)
    assert seen == [{"verified": True, "views": [], "next": True, "status": "passed"}]
    assert set(P.processed_fusion_views(res.path)) == {"strong"}
    assert len(P.list_views(res.path)) == 3


def test_parallel_presets_compute_each_layer_once_and_progress_never_goes_back(pkg, tmp_path, monkeypatch):
    """IRIS-037 P1.6: the presets run on parallel threads; a group layer is computed by one of them and reused by the
    other, and the reported progress (units of both presets together) only moves forward."""
    run = _copy(pkg, tmp_path)
    shutil.rmtree(run / "views")
    computed: list[tuple[int, ...]] = []
    compute = P._compute_layer
    monkeypatch.setattr(P, "_compute_layer", lambda pkg_, slots, *a: (computed.append(tuple(slots)), compute(pkg_, slots, *a))[1])
    seen: list[tuple[int, int]] = []
    recs = P.create_processed_fusion(run, ("gentle", "strong"), progress=lambda m, d=None, t=None: seen.append((d, t)) if t else None)
    assert [r["preset"] for r in recs] == ["gentle", "strong"]
    assert computed and len(computed) == len(set(computed))  # each layer once, for both presets
    done = [d for d, _ in seen]
    assert done == sorted(done) and all(0 <= d <= t for d, t in seen) and len({t for _, t in seen}) == 1
    assert verify_run(run)["passed"]


def test_non_local_means_around_the_needed_pixels_equals_the_whole_box():
    """IRIS-039: a group layer is denoised only around the pixels used afterwards (its regions and the harmonization
    margin); those pixels get exactly the values of denoising the whole box, including at the box's edges and next to
    invalid pixels."""
    import cv2

    rng = np.random.default_rng(39)
    layer = (cv2.GaussianBlur(rng.random((300, 420)).astype(np.float32), (0, 0), 1.2) * 255).astype(np.float32)
    layer += rng.normal(0, 6, layer.shape).astype(np.float32)
    valid = np.ones(layer.shape, bool)
    valid[120:140, 200:260] = False
    need = np.zeros(layer.shape, bool)
    need[5:40, 10:60] = True        # near the box's top edge
    need[150:170, 30:90] = True     # a separate part
    need[100:160, 180:280] = True   # around invalid pixels
    need[260:300, 380:420] = True   # touches the bottom-right corner of the box
    cfg = {"h": 3.0, "template_px": 7, "search_px": 21}
    bbox = (0, 0, 420, 300)
    whole = P._nlm(layer, valid, cfg, bbox)
    parts = P._nlm(layer, valid, cfg, bbox, need)
    assert np.array_equal(whole[need], parts[need])
    assert np.array_equal(parts[~need & ~valid], layer[~need & ~valid])  # invalid pixels stay as they were
    inner = (8, 4, 412, 296)  # a box that does not start at the layer's edge
    assert np.array_equal(P._nlm(layer, valid, cfg, inner)[need & _box_mask(layer.shape, inner)],
                          P._nlm(layer, valid, cfg, inner, need)[need & _box_mask(layer.shape, inner)])


def _box_mask(shape, box):
    m = np.zeros(shape, bool)
    m[box[1]:box[3], box[0]:box[2]] = True
    return m


def test_the_processed_fusion_is_pixel_identical_to_denoising_whole_boxes(pkg, tmp_path, monkeypatch):
    """The views made with non-local means around the needed pixels equal those made with it over each group's whole
    box (the formulation before IRIS-039)."""
    run = _copy(pkg, tmp_path)
    shutil.rmtree(run / "views")
    P.create_processed_fusion(run, ("strong",))
    fast = {k: read_png(run / o["path"]) for k, o in P.processed_fusion_views(run)["strong"]["outputs"].items()}
    shutil.rmtree(run / "views")
    nlm = P._nlm
    monkeypatch.setattr(P, "_nlm", lambda layer, valid, cfg, bbox, need=None: nlm(layer, valid, cfg, bbox, None))
    P.create_processed_fusion(run, ("strong",))
    whole = {k: read_png(run / o["path"]) for k, o in P.processed_fusion_views(run)["strong"]["outputs"].items()}
    assert fast.keys() == whole.keys() and all(np.array_equal(fast[k], whole[k]) for k in fast)
