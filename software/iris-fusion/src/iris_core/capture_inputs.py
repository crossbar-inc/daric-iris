"""Bounded selection of one PNG capture directory; all fusion stays in the shared pipeline."""

from __future__ import annotations

import re
import stat
import time
from dataclasses import dataclass
from pathlib import Path

from .decoders import UnsupportedInputError
from .image_inputs import PinnedImages
from .run_inputs import FileSnapshot


def _linked(info) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _identity(path: Path) -> tuple[int, int]:
    info = path.stat(follow_symlinks=False)
    if _linked(info) or not stat.S_ISDIR(info.st_mode):
        raise OSError("The capture must be a regular directory, not a link.")
    return info.st_dev, info.st_ino


def newest_capture(folder: str | Path, *, cancel_check=lambda: None) -> tuple[Path, tuple[int, int], int]:
    """Pin the highest numbered NNNN_ directory even when empty; never fall back."""
    best = None
    try:
        root = Path(folder).resolve(strict=True)
        for path in root.iterdir():
            cancel_check()
            prefix = re.match(r"^([0-9]{4})_", path.name)
            if prefix is None:
                continue
            info = path.stat(follow_symlinks=False)
            if _linked(info) or not stat.S_ISDIR(info.st_mode):
                continue
            key = (int(prefix[1]), path.name.casefold(), path.name)
            if best is None or key > best[0]:
                best = key, path, (info.st_dev, info.st_ino), info.st_mtime_ns
    except OSError as exc:
        raise UnsupportedInputError("capture_folder_unavailable", f"Cannot read the PNG capture parent folder: {exc}") from exc
    if best is None:
        raise UnsupportedInputError("no_capture", "No numbered capture subfolders were found. Choose the parent containing "
                                    "IRIS run folders beginning with four digits and an underscore, such as 0002_capture.")
    return best[1], best[2], best[3]


def _png_snapshot(folder: Path, identity: tuple[int, int], check) -> tuple[tuple[Path, FileSnapshot], ...]:
    try:
        if _identity(folder) != identity:
            raise OSError("The selected capture directory was replaced.")
        files = []
        for path in folder.iterdir():
            check()
            if path.suffix.lower() != ".png":
                continue
            info = path.stat(follow_symlinks=False)
            if _linked(info):
                raise OSError(f"Linked PNG files are unsupported: {path.name}")
            if stat.S_ISDIR(info.st_mode):
                continue
            files.append((path, FileSnapshot.read(path)))
        if _identity(folder) != identity:
            raise OSError("The selected capture directory was replaced.")
        return tuple(sorted(files, key=lambda pair: pair[0].name))
    except OSError as exc:
        raise UnsupportedInputError("capture_unavailable", f"Cannot read the selected PNG capture: {exc}") from exc


@dataclass(frozen=True)
class PinnedCaptureImages(PinnedImages):
    """Extra acquisition checks, without changing the existing image-set package schema."""

    folder: Path
    folder_identity: tuple[int, int]
    snapshot: tuple[tuple[Path, FileSnapshot], ...]

    def check(self, cancel_check=None):
        check = cancel_check or (lambda: None)
        for before_hashing in (True, False):
            if _png_snapshot(self.folder, self.folder_identity, check) != self.snapshot:
                raise UnsupportedInputError("input_changed", "The selected capture's PNG files changed during the run. "
                                            "Finish capture, then click Analyze & Fuse again.")
            if before_hashing:
                super().check(check)


@dataclass(frozen=True)
class ReadyImages:
    images: PinnedCaptureImages
    mtime_ns: int


def prepare_latest_images(folder: str | Path, *, cancel_check=lambda: None, progress=lambda stage: None,
                          stable_seconds: float = 2.0, timeout_seconds: float = 15.0) -> ReadyImages:
    path, identity, stamp = newest_capture(folder, cancel_check=cancel_check)
    progress(f"Waiting for highest-numbered PNG capture to finish: {path.name}")
    previous = _png_snapshot(path, identity, cancel_check)
    since = started = time.monotonic()
    while True:
        cancel_check()
        current = _png_snapshot(path, identity, cancel_check)
        now = time.monotonic()
        if current != previous:
            previous, since = current, now
        if current and all(snapshot.size > 0 for _, snapshot in current) and now - since >= stable_seconds:
            break
        if now - started >= timeout_seconds:
            raise UnsupportedInputError(
                "capture_not_ready", f"Highest-numbered capture '{path.name}' has no ready PNG set or is still changing. "
                "Finish capture, then click Analyze & Fuse again. Older captures were not selected.")
        time.sleep(min(.1, max(0., timeout_seconds - (now - started))))
    progress(f"Checking {len(current)} PNG images in {path.name}")
    pinned = PinnedImages.pin([p for p, _ in current], cancel_check)
    images = PinnedCaptureImages(pinned.sources, path, identity, current)
    images.check(cancel_check)
    return ReadyImages(images, stamp)
