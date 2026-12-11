import copy
import json

import pytest

from iris_core.config import LOCKED, STANDARD_DEFAULTS, ConfigError, canonical_json, resolve_config


def test_defaults_resolve_and_match_r3_values():
    c = resolve_config()
    assert c["schema_version"] == "1.2" and c["budget"] == "standard"
    assert c["input_policy"]["decoder_backend"] == "opencv_ffmpeg"
    assert c["registration"]["crosspower_band_cycles_per_px"] == [0.01, 0.25]
    assert c["registration"]["fallback_zero_shift"] is False
    assert c["consensus"]["order_statistic"] == "lower_observed_median"
    assert c["primary_policy"]["invalid_source_slot"] == 65535


def test_deep_raises_budgets_only():
    std, deep = resolve_config(), resolve_config({"budget": "deep"})
    assert deep["analysis"]["max_detailed_candidates"] == 384 and deep["selection"]["max_selected_frames"] == 96
    assert deep["analysis"]["proxy_long_edge"] == 1280 and deep["registration"]["validation_graph_neighbours"] == 6
    for path in LOCKED:
        a, b = std, deep
        for part in path.split("."):
            a, b = a[part], b[part]
        assert a == b, f"Deep must not change locked field {path}"


@pytest.mark.parametrize("req,needle", [
    ({"surprise": 1}, "unknown key 'surprise'"),
    ({"registration": {"subpixel_magic": True}}, "unknown key 'registration.subpixel_magic'"),
    ({"analysis": {"proxy_long_edge": "960"}}, "wrong type"),
    ({"analysis": {"proxy_long_edge": True}}, "wrong type"),
    ({"registration": "x"}, "must be an object"),
    ({"budget": "turbo"}, "budget must be one of"),
])
def test_rejects_unknown_and_mistyped(req, needle):
    with pytest.raises(ConfigError) as e:
        resolve_config(req)
    assert any(needle in p for p in e.value.problems), e.value.problems


@pytest.mark.parametrize("path", sorted(LOCKED))
def test_every_locked_field_rejects_changes(path):
    req: dict = {}
    cur = req
    parts = path.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    fixed = LOCKED[path]
    if isinstance(fixed, bool):
        changed = not fixed
    elif isinstance(fixed, int):
        changed = fixed - 1
    else:
        changed = fixed + "_changed"
    cur[parts[-1]] = changed
    with pytest.raises(ConfigError) as e:
        resolve_config(req)
    assert any("locked safety field" in p or "must be one of" in p for p in e.value.problems)


def test_restating_locked_values_is_allowed():
    req = {"composite": {"pixel_blending": False}, "registration": {"fallback_zero_shift": False}}
    assert resolve_config(req)["composite"]["pixel_blending"] is False


def test_test_backend_is_not_available_to_the_product():
    with pytest.raises(ConfigError):
        resolve_config({"input_policy": {"decoder_backend": "pyav_test"}})
    assert resolve_config({"input_policy": {"decoder_backend": "pyav_test"}}, allow_test_backends=True)


@pytest.mark.parametrize("req", [
    {"analysis": {"low_digital_level": 250, "high_digital_level": 200}},
    {"analysis": {"max_reference_finalists": 9}},
    {"selection": {"max_selected_frames": 500}},
    {"selection": {"min_consensus_observations": 2}},
    {"registration": {"crosspower_band_cycles_per_px": [0.3, 0.2]}},
    {"registration": {"crosspower_band_cycles_per_px": [0.0, 0.25]}},
    {"registration": {"bandpass_sigmas_native_px": [4.0, 1.0]}},
    {"registration": {"disagreement_warn_px": 2.0}},
    {"registration": {"ensemble": ["E2_proxy2x2_pc"]}},
    {"registration": {"ensemble": ["E1_native_bandlimited_pc", "E9"]}},
    {"composite": {"context_sizes_native_px": [384, 128]}},
    {"viewing": {"unsharp_amount": 3.0}},
    {"analysis": {"proxy_long_edge": 0}},
])
def test_rejects_unsafe_combinations(req):
    with pytest.raises(ConfigError):
        resolve_config(req)


def test_int_given_for_float_leaf_is_coerced():
    c = resolve_config({"registration": {"loop_closure_limit_px": 1}})
    assert isinstance(c["registration"]["loop_closure_limit_px"], float)


def test_requested_config_is_not_mutated_and_json_is_stable():
    req = {"analysis": {"proxy_long_edge": 1024}}
    before = copy.deepcopy(req)
    c = resolve_config(req)
    assert req == before
    assert json.loads(canonical_json(c)) == c
    assert canonical_json(c) == canonical_json(resolve_config(before))
    assert STANDARD_DEFAULTS["analysis"]["proxy_long_edge"] == 960  # defaults untouched
