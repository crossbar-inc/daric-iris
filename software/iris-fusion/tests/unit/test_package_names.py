"""Readable input identities with safe, bounded, unique run/ZIP components."""

import re

import pytest

from iris_core.archive_paths import relative_path
from iris_core.package import new_run_id


@pytest.mark.parametrize("name,label", [("0042_exp946ms_gain457pct_20261102_024319", "0042"),
                                        ("chip.capture.mp4", "chip.capture"), ("칩 사진", "칩 사진"),
                                        ("CON", "iris"), ("LPT1.txt", "iris"), ("CON.capture.mp4", "iris")])
def test_short_input_identity_with_unique_suffix(name, label):
    first, second = new_run_id(name), new_run_id(name)
    assert first.startswith(f"{label}-") and first != second
    assert re.search(r"-[0-9a-f]{8}$", first)
    assert relative_path(first + "-compact.zip")


@pytest.mark.parametrize("name", [None, "", "..", " . ", 'bad/:\\<>\"|?*\x00\x1f input', "x" * 500])
def test_unsafe_and_long_names_still_form_safe_bounded_archives(name):
    result = new_run_id(name)
    assert relative_path(result + "-full.zip") and len(result) <= 25
