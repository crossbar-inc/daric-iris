"""Create an explicit companion descriptor for an existing experimental derivative.

Example: uv run python tools/inspection_image.py --run RUN --image IMAGE --lineage LINEAGE
         --label LABEL --same-grid --output NEW_DESCRIPTOR.json
For a crop/resample use --image-to-run with a JSON 3x3 pixel-center affine instead.
This asserts a known coordinate mapping; matching dimensions are not evidence of it.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from iris_core.gds_inspection import load_scan, write_descriptor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "image", "lineage", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--label", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--same-grid", action="store_true", help="explicitly assert image uses exactly the faithful run pixel grid")
    group.add_argument("--image-to-run", help="JSON 3x3 affine mapping integer image pixel centers to run output pixel centers")
    args = parser.parse_args()
    matrix = np.eye(3) if args.same_grid else json.loads(args.image_to_run)
    scan = load_scan(args.run)
    write_descriptor(args.output, scan, args.image, args.lineage, args.label, matrix)
    print(args.output)


if __name__ == "__main__":
    main()
