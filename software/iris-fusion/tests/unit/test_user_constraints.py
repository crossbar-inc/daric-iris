"""Validate operator constraints for a full rerun."""

import io
import json

import pytest

from iris_core import protocol
from iris_core.orchestrator import validate_user_constraints
from iris_worker.main import run_job


@pytest.mark.parametrize("uc", [None, {}, {"exclude": [0, 5, 16]}, {"roi": [10, 20, 300, 400]}, {"reference": 7},
                                {"exclude": [], "roi": (0, 0, 1, 1), "reference": 0},
                                {"roi": [0, 0, 10, 10], "roi_frame": 4}, {"time_interval_ms": [0, 1500.5]},
                                {"time_interval_ms": (250, 251)}])
def test_valid_constraints_pass_unchanged(uc):
    assert validate_user_constraints(uc) is uc


@pytest.mark.parametrize("uc, phrase", [
    ({"excluded": [1]}, "unknown user_constraints keys ['excluded']"),
    ({"time_interval": [0, 5]}, "unknown user_constraints keys ['time_interval']"),  # the key is time_interval_ms
    ({"exclude": "1,2"}, "exclude must be a list"),
    ({"exclude": [1.5]}, "exclude must be a list"),
    ({"exclude": [True]}, "exclude must be a list"),
    ({"exclude": [-1]}, "exclude must be a list"),
    ({"roi": [0, 0, 0, 10]}, "roi must be [x0, y0, x1, y1]"),
    ({"roi": [5, 5, 4, 10]}, "roi must be [x0, y0, x1, y1]"),
    ({"roi": [-1, 0, 5, 5]}, "roi must be [x0, y0, x1, y1]"),
    ({"roi": [0, 0, 5]}, "roi must be [x0, y0, x1, y1]"),
    ({"reference": "3"}, "reference must be a decoded frame ordinal"),
    ({"roi_frame": 2}, "roi_frame must be a decoded frame ordinal and needs user_constraints.roi"),
    ({"roi": [0, 0, 5, 5], "roi_frame": -1}, "roi_frame must be a decoded frame ordinal"),
    ({"time_interval_ms": [500, 500]}, "time_interval_ms must be [start, end]"),
    ({"time_interval_ms": [-1, 500]}, "time_interval_ms must be [start, end]"),
    ({"time_interval_ms": ["0", "5"]}, "time_interval_ms must be [start, end]"),
    ({"time_interval_ms": [0, float("inf")]}, "time_interval_ms must be [start, end]"),
    ({"time_interval_ms": [0]}, "time_interval_ms must be [start, end]"),
    ([1, 2], "must be an object"),
])
def test_malformed_constraints_are_refused(uc, phrase):
    with pytest.raises(ValueError) as exc:
        validate_user_constraints(uc)
    assert phrase in str(exc.value)


def test_worker_refuses_bad_constraints_before_any_run(tmp_path):
    job = protocol.new_job("analyze", str(tmp_path / "movie.mp4"), str(tmp_path / "out"), budget="standard",
                           user_constraints={"excluded": [3]})
    out = io.StringIO()
    assert run_job(job, out) == protocol.EXIT_FAILED
    events = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    err = next(e for e in events if e["event"] == "error")
    assert err["code"] == "bad_parameter" and "excluded" in err["message"]
    assert next(e for e in events if e["event"] == "result")["status"] == "failed"
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").glob("*/manifest.json"))
