#!/usr/bin/env python3
"""Build metadata.jsonl for the DevCon8 IRIS images dataset on Hugging Face.

Reads every capture in a local copy of the dataset's captures/ folder and writes one
JSON line per image: run settings from the folder name, lighting position from the
tag, and the capture settings from the image's .json sidecar.

Put the output at captures/metadata.jsonl. Hugging Face then shows every image with
these columns in the dataset viewer, and `datasets.load_dataset` returns them.
`file_name` points at the _view.png preview so the viewer can display it; `tif` is
the raw 12-bit file to use for analysis.

Usage:
    # metadata only needs the .json sidecars, not the 37 GB of images
    python -c "from huggingface_hub import snapshot_download as s; s(repo_id='MarkDavisCBCB/DevCon8_IRIS_images', repo_type='dataset', allow_patterns='captures/*/*.json', local_dir='iris_data')"
    python tools/build_hf_metadata.py iris_data/captures > metadata.jsonl
"""

import json
import re
import sys
from pathlib import Path

RUN_RE = re.compile(r"(?P<run>\d{4})_exp(?P<exp_ms>[\d.]+)ms_gain(?P<gain>\d+)pct_(?P<date>\d{8})_(?P<time>\d{6})$")
IMG_RE = re.compile(r"(?P<idx>\d{4})_(?P<date>\d{8})_(?P<time>\d{6})_(?P<ms>\d{3})_(?P<tag>.+)$")
TAG_RE = re.compile(r"CR(?P<cr>\d+)_(?:(?P<led>L[12])_(?P<arm>\d+)|(?P<dark>dark))$")


def rows(captures: Path):
    for run_dir in sorted(p for p in captures.iterdir() if p.is_dir()):
        run = RUN_RE.match(run_dir.name)
        if not run:
            print(f"skipping folder {run_dir.name}", file=sys.stderr)
            continue
        run = run.groupdict()
        for meta_path in sorted(run_dir.glob("*.json")):
            img = IMG_RE.match(meta_path.stem)
            if not img:
                print(f"skipping file {meta_path.name}", file=sys.stderr)
                continue
            img = img.groupdict()
            meta = json.loads(meta_path.read_text())
            tag = TAG_RE.match(img["tag"])
            tag = tag.groupdict() if tag else {}
            base = f"{run_dir.name}/{meta_path.stem}"
            raw = f"{base}_avg.tif" if meta.get("frames", 1) > 1 else f"{base}.tif"
            yield {
                "file_name": f"{base}_view.png",
                "tif": raw,
                "run": run["run"],
                "run_started": f"{run['date']}_{run['time']}",
                "image_index": int(img["idx"]),
                "saved_at": f"{img['date']}_{img['time']}_{img['ms']}",
                "tag": img["tag"],
                "light": "dark" if tag.get("dark") else (tag.get("led") or "manual"),
                "cr_ms": int(tag["cr"]) if tag.get("cr") and not tag.get("dark") else None,
                "arm_value": int(tag["arm"]) if tag.get("arm") else None,
                "exposure_us": meta.get("exposure_us"),
                "gain_pct": meta.get("gain_pct"),
                "frames": meta.get("frames"),
                "black_level": meta.get("black_level"),
                "max_value": meta.get("max_value"),
                "saturated_pct": meta.get("saturated_pct"),
            }


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for row in rows(Path(sys.argv[1])):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
