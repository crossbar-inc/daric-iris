"""Worker job files and newline-delimited JSON events (r3 §16.3).

The GUI never runs algorithms: it writes a validated job file, launches the bundled worker executable, reads one JSON
event per stdout line and sends control commands (``{"command": "cancel"}``) on stdin. Image arrays are never sent
over the pipe; events carry artifact paths only.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

JOB_KINDS = ("probe", "analyze", "verify", "enhance", "export", "layout_align", "layout_open")
EVENT_KINDS = ("started", "progress", "warning", "artifact", "result", "error", "log")

# Worker process exit codes.
EXIT_COMPLETE = 0
EXIT_FAILED = 1
EXIT_NEEDS_REVIEW = 2
EXIT_CANCELLED = 3
EXIT_BAD_JOB = 4


class JobError(ValueError):
    pass


def new_job(kind: str, input_path: str | None, output_dir: str, **params: Any) -> dict[str, Any]:
    if kind not in JOB_KINDS:
        raise JobError(f"unknown job kind {kind!r}")
    return {
        "protocol": 1,
        "job_id": uuid.uuid4().hex[:12],
        "kind": kind,
        "input": None if input_path is None else str(Path(input_path).resolve()),
        "output_dir": str(Path(output_dir).resolve()),
        "params": params,
        "created_unix": time.time(),
    }


def validate_job(job: Any) -> dict[str, Any]:
    if not isinstance(job, dict):
        raise JobError("job must be a JSON object")
    allowed = {"protocol", "job_id", "kind", "input", "output_dir", "params", "created_unix"}
    unknown = set(job) - allowed
    if unknown:
        raise JobError(f"unknown job keys {sorted(unknown)}")
    if job.get("protocol") != 1:
        raise JobError("unsupported job protocol")
    if job.get("kind") not in JOB_KINDS:
        raise JobError(f"unknown job kind {job.get('kind')!r}")
    if not isinstance(job.get("job_id"), str) or not job["job_id"].isalnum():
        raise JobError("job_id must be alphanumeric")
    for key in ("output_dir",) + (("input",) if job["kind"] in ("probe", "analyze") else ()):
        value = job.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute():
            raise JobError(f"{key} must be an absolute path")
    if not isinstance(job.get("params", {}), dict):
        raise JobError("params must be an object")
    images = job.get("params", {}).get("image_paths")
    if images is not None:
        if (job["kind"] not in ("probe", "analyze") or not isinstance(images, list) or not 1 <= len(images) < 10000
                or any(not isinstance(p, str) or not Path(p).is_absolute() for p in images)
                or job["params"].get("latest_video") or job["params"].get("latest_images")):
            raise JobError("image_paths requires an explicit nonempty PNG path list, without automatic folder selection")
    params = job.get("params", {})
    if "image_gallery" in params:
        if (job["kind"] != "probe" or type(params["image_gallery"]) is not bool or not images
                or "frame_ordinal" in params):
            raise JobError("image_gallery requires a PNG probe without a requested frame")
    if "preview_image_sha256" in params:
        digest = params["preview_image_sha256"]
        if (job["kind"] != "probe" or not images or len(images) != 1 or not isinstance(digest, str)
                or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
            raise JobError("preview_image_sha256 requires one PNG and a SHA-256 digest")
    return job


def read_job(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        raise JobError("job file path must be absolute")
    with open(p, encoding="utf-8") as f:
        return validate_job(json.load(f))


def encode_event(event: str, job_id: str, /, **fields: Any) -> str:
    if event not in EVENT_KINDS:
        raise ValueError(f"unknown event kind {event!r}")
    reserved = {"event", "job_id", "t"} & set(fields)
    if reserved:
        raise ValueError(f"event fields may not use reserved names {sorted(reserved)}")
    # ASCII-only on the wire: the pipe must not depend on the console code page (e.g. cp949 on Korean Windows).
    return json.dumps({"event": event, "job_id": job_id, "t": round(time.time(), 3), **fields}, ensure_ascii=True)


def decode_event(line: str) -> dict[str, Any] | None:
    """Parse one stdout line; returns None for anything that is not a protocol event (e.g. library noise)."""
    line = line.strip()
    if not line.startswith("{"):
        return None
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None
    if isinstance(obj, dict) and obj.get("event") in EVENT_KINDS and "job_id" in obj:
        return obj
    return None
