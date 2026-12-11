"""Generate five grayscale PNGs of a synthetic field for the IRIS Fusion tutorial."""

import argparse
from pathlib import Path

from iris_core.imageio import write_png
from iris_testkit.chipclip import chip_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new folder for the five PNGs")
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=False)
    frames = chip_frames(
        [(0, 0), (3, -2), (-4, 1), (2, 3), (-1, -4)],
        seed=11,
        gains=[1.0, 0.95, 1.05, 0.98, 1.02],
    )
    for number, frame in enumerate(frames):
        write_png(folder / f"frame{number}.png", frame)


if __name__ == "__main__":
    main()
