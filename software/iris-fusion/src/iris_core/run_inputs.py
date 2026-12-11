"""Persistent run choices and worker-side latest recording readiness (r3 §21.4w)."""

from __future__ import annotations

import dataclasses
import json
import stat
import time
from pathlib import Path

from . import runtime
from .config import STANDARD_DEFAULTS
from .decoders import OpenCVDecoder, UnsupportedInputError
from .hashing import file_sha256

MOVIE_SUFFIXES = frozenset({".mp4", ".mov", ".m4v"})


@dataclasses.dataclass(frozen=True)
class RunPreferences:
    latest_video: bool = False
    video_folder: str = ""
    default_gds: bool = False
    gds_folder: str = ""
    output_mode: str = "compact"
    latest_images: bool = False
    images_folder: str = ""

    def to_json(self) -> str:
        return json.dumps({"schema": "iris.run_preferences.v3", **dataclasses.asdict(self)}, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> RunPreferences:
        obj = json.loads(text)
        keys = {"schema", *(f.name for f in dataclasses.fields(cls))}
        old_keys = keys - {"latest_images", "images_folder"}
        if isinstance(obj, dict) and obj.get("schema") == "iris.run_preferences.v1" and set(obj) == old_keys - {"output_mode"}:
            obj = {**obj, "schema": "iris.run_preferences.v2", "output_mode": "compact"}
        if isinstance(obj, dict) and obj.get("schema") == "iris.run_preferences.v2" and set(obj) == old_keys:
            obj = {**obj, "schema": "iris.run_preferences.v3", "latest_images": False, "images_folder": ""}
        if not isinstance(obj, dict) or set(obj) != keys or obj["schema"] != "iris.run_preferences.v3":
            raise ValueError("Unrecognized run settings. Choose and save the folders again.")
        if obj["output_mode"] not in ("full", "compact"):
            raise ValueError("Unrecognized output mode.")
        for flag, folder in (("latest_video", "video_folder"), ("latest_images", "images_folder"), ("default_gds", "gds_folder")):
            if type(obj[flag]) is not bool or not isinstance(obj[folder], str):
                raise ValueError("Run settings have invalid field types.")
            path = obj[folder]
            if "\0" in path or (path and not Path(path).is_absolute()) or (obj[flag] and not path):
                raise ValueError("Enabled folder settings require an absolute folder path.")
        if obj["latest_video"] and obj["latest_images"]:
            raise ValueError("Choose either latest video or latest PNG capture, not both.")
        return cls(**{k: v for k, v in obj.items() if k != "schema"})


@dataclasses.dataclass(frozen=True)
class FileSnapshot:
    size: int
    mtime_ns: int
    device: int
    inode: int

    @classmethod
    def read(cls, path: Path) -> FileSnapshot:
        s = path.stat(follow_symlinks=False)
        if not stat.S_ISREG(s.st_mode):
            raise OSError("The selected recording is not a regular file.")
        return cls(s.st_size, s.st_mtime_ns, s.st_dev, s.st_ino)


@dataclasses.dataclass(frozen=True)
class ReadyVideo:
    path: Path
    sha256: str
    snapshot: FileSnapshot


def newest_video(folder: str | Path, *, cancel_check=lambda: None) -> tuple[Path, FileSnapshot]:
    """One nonrecursive scan; timestamp then filename determine the candidate, even if empty."""
    best = None
    try:
        root = Path(folder).resolve(strict=True)
        for path in root.iterdir():
            cancel_check()
            if path.suffix.lower() not in MOVIE_SUFFIXES or path.is_symlink():
                continue
            if path.is_dir():
                continue
            snapshot = FileSnapshot.read(path)
            key = (snapshot.mtime_ns, path.name.casefold(), path.name)
            if best is None or key > best[0]:
                best = key, path, snapshot
    except OSError as exc:
        raise UnsupportedInputError("video_folder_unavailable", f"Cannot read the video folder: {exc}") from exc
    if best is None:
        raise UnsupportedInputError("no_video", "No MP4, MOV or M4V recording was found in the selected folder.")
    return best[1], best[2]


def prepare_latest_video(folder: str | Path, *, cancel_check=lambda: None, progress=lambda stage: None,
                         stable_seconds: float = 2.0, timeout_seconds: float = 15.0) -> ReadyVideo:
    """Pin one candidate, wait for quiescence, hash and probe with the shipped decoder.

    A paused writer can look stable. The expected hash and the pipeline's source-change checks
    remain necessary; acquisition should ideally rename a temporary file only when finished.
    """
    runtime.configure()
    path, initial = newest_video(folder, cancel_check=cancel_check)
    progress(f"Waiting for newest recording to finish: {path.name}")
    previous = initial
    since = started = time.monotonic()
    while True:
        cancel_check()
        try:
            current = FileSnapshot.read(path)
        except OSError as exc:
            raise UnsupportedInputError("video_unavailable", f"The newest recording is unavailable: {exc}") from exc
        if (current.device, current.inode) != (initial.device, initial.inode):
            raise UnsupportedInputError("input_changed", "The newest recording was replaced. Start again after recording finishes.")
        now = time.monotonic()
        if current != previous:
            previous, since = current, now
        if current.size > 0 and now - since >= stable_seconds:
            break
        if now - started >= timeout_seconds:
            raise UnsupportedInputError("video_not_ready", "The newest recording is empty or still changing. "
                                        "Finish recording, then click Analyze & Fuse again.")
        time.sleep(min(.1, max(0.0, timeout_seconds - (now - started))))
    progress(f"Checking newest recording: {path.name}")
    try:
        digest = file_sha256(path, cancel_check=cancel_check)
        if FileSnapshot.read(path) != current:
            raise UnsupportedInputError("input_changed", "The newest recording changed while being hashed. Finish recording first.")
        with OpenCVDecoder(path) as decoder:
            if decoder.info.width * decoder.info.height > STANDARD_DEFAULTS["input_policy"]["max_frame_pixels"]:
                raise UnsupportedInputError("frame_too_large", "The newest recording exceeds the supported frame size.")
            if next(decoder.frames(cancel_check), None) is None:
                raise UnsupportedInputError("video_not_ready", "The newest recording has no decodable frames. Finish recording first.")
        if FileSnapshot.read(path) != current:
            raise UnsupportedInputError("input_changed", "The newest recording changed while being checked. Finish recording first.")
    except OSError as exc:
        raise UnsupportedInputError("video_unavailable", f"Cannot read the newest recording: {exc}") from exc
    return ReadyVideo(path, digest, current)
