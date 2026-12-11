"""Strong derivatives can change structure; test their explicit boundaries and controls."""

from dataclasses import asdict

import cv2
import numpy as np
import pytest

from iris_core.strong_enhancement import StrongConfig, configurations, render


def fixture():
    rng = np.random.default_rng(4)
    base = np.clip(70 + rng.normal(0, 7, (128, 144)), 0, 255).astype(np.uint8)
    base[28:34, 15:130] = 190
    layout = np.zeros_like(base)
    layout[25:30, 12:135] = 255
    layout[60:100, 45:50] = 255  # explicitly unobserved structure
    valid = np.ones_like(base, bool)
    valid[:3] = False
    covered = np.ones_like(valid)
    covered[:, :18] = False
    return base, valid, layout, covered


@pytest.mark.parametrize("config", list(configurations().values()))
def test_full_grid_repeatable_bounded_and_inputs_immutable(config):
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    base, valid, layout, covered = fixture()
    before = [a.copy() for a in (base, valid, layout, covered)]
    result = render(base, valid, config, layout, covered)
    assert result.dtype == np.uint8 and result.shape == base.shape
    assert np.array_equal(result, render(base, valid, config, layout, covered))
    assert not result[~valid].any()
    for actual, original in zip((base, valid, layout, covered), before, strict=True):
        np.testing.assert_array_equal(actual, original)
    scan = render(base, valid, StrongConfig(config.recipe))
    np.testing.assert_array_equal(scan[~covered], result[~covered])
    if config.guided:
        assert np.abs(result.astype(float) - scan).max() > 20  # old weak-guidance caps do not apply
        np.testing.assert_array_equal(render(base, valid, config, layout, np.zeros_like(valid)), scan)


def test_layout_dominant_can_introduce_unsupported_structure_and_attenuate_scan_response():
    base, valid, layout, covered = fixture()
    scan = render(base, valid, StrongConfig("R-dominant"))
    guided = render(base, valid, StrongConfig("R-dominant", True), layout, covered)
    assert guided[65:95, 46:49].mean() > scan[65:95, 46:49].mean() + 30
    altered = base.copy()
    altered[80:83, 80:120] = 220
    scan_delta = np.abs(render(altered, valid, StrongConfig("R-dominant")).astype(float) - scan)
    guided_delta = np.abs(render(altered, valid, StrongConfig("R-dominant", True), layout, covered).astype(float) - guided)
    assert guided_delta[80:83, 80:120].mean() < scan_delta[80:83, 80:120].mean()


def test_strict_config_inputs_and_cancellation():
    base, valid, layout, covered = fixture()
    for record in ({}, {"recipe": "R-other", "guided": True}, {"recipe": "D-strong", "guided": 1},
                   {**asdict(StrongConfig()), "extra": 1}):
        with pytest.raises(ValueError):
            StrongConfig.parse(record)
    with pytest.raises(ValueError, match="reference"):
        render(base, valid, StrongConfig(guided=True))
    with pytest.raises(ValueError, match="gray8"):
        render(base.astype(float), valid, StrongConfig())
    with pytest.raises(ValueError, match="validity"):
        render(base, valid.astype(np.uint8), StrongConfig())
    calls = []

    def cancel():
        calls.append(1)
        if len(calls) == 4:
            raise InterruptedError("cancelled during iterative restoration")

    with pytest.raises(InterruptedError, match="restoration"):
        render(base, valid, StrongConfig("R-strong", True), layout, covered, cancel_check=cancel)
