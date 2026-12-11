"""Session-only verification receipts; never trust a receipt read from a package.

The producing worker issues the manifest hash after verify-before-publish. The GUI
accepts it only on that job's publication event. Reuse still checks all indexed
bytes; it avoids decoding sources and recomputing every coordinate/order statistic.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .hashing import file_sha256
from .verify import check_package_files

SCHEMA = "iris.live-verification.v1"


@dataclass(frozen=True)
class VerifiedPublication:
    root: Path
    manifest_sha256: str

    def check(self, root: Path, *, cancel_check=None) -> None:
        def bound():
            if root.resolve() != self.root or file_sha256(root / "manifest.json", cancel_check) != self.manifest_sha256:
                raise ValueError("changed verified package manifest; reopen the run")

        bound()
        check_package_files(root, cancel_check=cancel_check)
        bound()

    def wire(self) -> dict:
        return {"schema": SCHEMA, "root": str(self.root), "manifest_sha256": self.manifest_sha256}


def publication_receipt(path: str | Path) -> dict | None:
    """Worker-only: call immediately after its own successful publication."""
    root = Path(path).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads((root / "provenance/verification.json").read_text(encoding="utf-8"))
    if (manifest["status"].get("source_verification") != "passed" or report.get("passed") is not True
            or report.get("incomplete") is not False or report.get("status") != "passed"):
        return None
    return VerifiedPublication(root, file_sha256(root / "manifest.json")).wire()


def from_publication_event(event: dict, job: dict | None) -> VerifiedPublication | None:
    """Accept only the live analysis job, exact output parent and strict receipt schema."""
    if (not job or job.get("kind") != "analyze" or event.get("job_id") != job["job_id"]
            or not ((event.get("event") == "artifact" and event.get("role") == "run_package")
                    or (event.get("event") == "result" and event.get("live_package")))):
        return None
    rec = event.get("verification_receipt")
    if (not isinstance(rec, dict) or set(rec) != {"schema", "root", "manifest_sha256"}
            or rec["schema"] != SCHEMA or not isinstance(rec["root"], str)
            or not isinstance(rec["manifest_sha256"], str)
            or re.fullmatch("[0-9a-f]{64}", rec["manifest_sha256"]) is None):
        return None
    root = Path(rec["root"])
    storage = job.get("params", {}).get("working_storage") if event.get("event") == "result" else None
    parent = Path(storage["path"]) / "work" if storage else Path(job["output_dir"])
    if (not root.is_absolute() or root.resolve() != Path(event.get("live_package") or event.get("path", "")).resolve()
            or root.resolve().parent != parent.resolve()):
        return None
    return VerifiedPublication(root.resolve(), rec["manifest_sha256"])
