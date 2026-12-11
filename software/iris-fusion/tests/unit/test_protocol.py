import json
from pathlib import Path

import pytest

from iris_core import protocol


def test_new_job_round_trip(tmp_path):
    job = protocol.new_job("probe", str(tmp_path / "in.mp4"), str(tmp_path / "out"), audit_modules=True)
    assert protocol.validate_job(json.loads(json.dumps(job))) == job
    p = tmp_path / "job.json"
    p.write_text(json.dumps(job), encoding="utf-8")
    assert protocol.read_job(p)["job_id"] == job["job_id"]


@pytest.mark.parametrize("mutate,needle", [
    (lambda j: j.update(extra=1), "unknown job keys"),
    (lambda j: j.update(kind="repro"), "unknown job kind"),
    (lambda j: j.update(output_dir="relative/out"), "absolute"),
    (lambda j: j.update(input="relative.mp4"), "absolute"),
    (lambda j: j.update(job_id="../x"), "alphanumeric"),
    (lambda j: j.update(protocol=2), "protocol"),
])
def test_invalid_jobs_rejected(tmp_path, mutate, needle):
    job = protocol.new_job("probe", str(tmp_path / "in.mp4"), str(tmp_path / "out"))
    mutate(job)
    with pytest.raises(protocol.JobError, match=needle):
        protocol.validate_job(job)


def test_job_file_path_must_be_absolute():
    with pytest.raises(protocol.JobError):
        protocol.read_job(Path("relative.json"))


def test_events_are_ascii_on_the_wire_and_decode_back():
    line = protocol.encode_event("artifact", "abc123", path="C:/영상/칩 ü.png", kind="preview")
    assert line.isascii()
    ev = protocol.decode_event(line + "\n")
    assert ev["path"] == "C:/영상/칩 ü.png" and ev["kind"] == "preview" and ev["event"] == "artifact"


def test_reserved_event_fields_rejected():
    with pytest.raises(ValueError):
        protocol.encode_event("log", "abc", job_id="spoof")
    with pytest.raises(ValueError):
        protocol.encode_event("nonsense", "abc")


@pytest.mark.parametrize("noise", ["", "OpenCV warning: x", "{not json", '{"event": "bogus", "job_id": "a"}', "[1,2]"])
def test_non_protocol_lines_are_ignored(noise):
    assert protocol.decode_event(noise) is None
