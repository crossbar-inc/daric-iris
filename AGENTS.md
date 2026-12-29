# AGENTS.md

Context for AI coding agents working in this repository. Humans: start with [README.md](README.md).

## What this repo is

Three parts of CrossBar's IRIS (Infra-Red, In Situ) chip inspection work, introduced at Devcon 8 in November 2026. `docs/manual-setup.md` separately describes Bunnie Huang's low-cost manual setup, which does not use the rig's camera or software:

1. **The automated capture rig** (`hardware/`, `software/firmware/`, `software/capture/`): printed parts, PCB, parts lists, Arduino sketch and camera capture program.
2. **IRIS Fusion** (`software/iris-fusion/`): Python + Rust application that fuses a capture, verifies pixel provenance and overlays the layout reference.
3. **The Daric layout reference** (`gds/daric-gds.zip`): processed layout masks with a fixed SHA-256.

The captured images are **not** here. They are in the Hugging Face dataset [MarkDavisCBCB/DevCon8_IRIS_images](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images) (CC0, about 37.6 GB, ~220 runs). Run `0160` is the reference example.

## Map

| Path | What it is | Notes |
|---|---|---|
| `hardware/printed-parts/` | `.stl` / `.3mf` files | Each file is described in `hardware/bom/printed-parts.csv`. |
| `hardware/pcb/` | Relay interface PCB Gerbers + `design-prompt.md` | No KiCad source is published. |
| `hardware/bom/*.csv` | Parts lists | **Master copy.** Change the CSV first, then the tables in `docs/rig/`. |
| `software/firmware/iris_capture/iris_capture.ino` | Arduino Nano sketch | Folder and `.ino` names must match (Arduino rule). |
| `software/capture/ir_capture.py` | Camera live view and capture (Windows) | Needs the vendor SDK files `miicam.py` and `miicam.dll`, which are **not** in the repo and must not be committed. |
| `software/iris-fusion/` | IRIS Fusion | Has its own README, `pyproject.toml`, `uv.lock`, Rust crate in `native/`, and tests. |
| `gds/` | Layout reference ZIP + checksum | Allow-listed by path **and** SHA-256 in the hygiene check. Don't modify. |
| `docs/` | Docs site source (MkDocs Material) | Published to crossbar-inc.github.io/daric-iris/. Nav in `mkdocs.yml`. |
| `tutorials/`, `examples/` | IRIS Fusion walkthrough and synthetic example | Linked from the docs site as GitHub pages. |
| `tools/build_hf_metadata.py` | Builds the dataset's `metadata.jsonl` | |
| `tools/mkdocs_hooks.py` | Docs build hook | Rewrites links that leave `docs/` to GitHub URLs. |
| `overrides/` | Docs theme override | Adds the crossbar-inc.com navigation bar. |

## How the rig's programs talk

The Arduino and `ir_capture.py` use a line protocol over USB serial at 115200 baud:

| Arduino sends | PC replies | Meaning |
|---|---|---|
| `HELLO` (repeated) | `READY` | Handshake |
| `RUN` | `OK RUN` / `ERR RUN` | Start a new numbered run folder |
| `CAP <tag>` | `OK <tag>` / `ERR <tag>` | Take and save one picture labelled `<tag>` |

Tags are `CR<c>_L1_<n>`, `CR<c>_L2_<n>` or `CR<c>_dark`; see `docs/dataset.md`. Run folders are `NNNN_exp<ms>ms_gain<pct>pct_<date>_<time>/`, each picture saved as `.tif` (raw 12-bit), `_view.png` (per-image contrast stretch) and `.json`. IRIS Fusion's automatic mode reads the PNGs in the newest such folder.

## Commands

```sh
# docs site
pip install -r requirements-docs.txt
mkdocs serve                 # preview at http://127.0.0.1:8000
mkdocs build --strict        # what CI runs; must pass with no warnings

# IRIS Fusion (Windows x64; Python 3.12, uv, Rust MSVC toolchain)
cd software/iris-fusion
uv sync --frozen
uv run python -m pytest -q
uv run iris-fusion

# repo hygiene (run before committing)
python software/iris-fusion/tools/check_repo_hygiene.py --staged

# capture program (Windows, camera connected)
cd software/capture && py -m pip install -r requirements.txt && py ir_capture.py

# dataset metadata
python tools/build_hf_metadata.py path/to/captures > metadata.jsonl
```

The firmware is built and flashed with the Arduino IDE (board: Arduino Nano).

## Rules

- **Repo hygiene is enforced.** `software/iris-fusion/tools/check_repo_hygiene.py` rejects videos, archives, executables, keys, files over 2 MB, and any image not on its `IMAGE_ALLOW` list. To add a docs image: resize it (1600 px max, about 200–300 KB), put it in `docs/img/`, and add its exact path to `IMAGE_ALLOW`.
- Large data goes to Hugging Face or GitHub Releases, never git: raw captures, layout PNGs, slides, videos.
- In IRIS Fusion, preserve exact source reconstruction, validity masks, verification scope and the separation between primary images and processed views. Add a regression test for changes that affect these (see `CONTRIBUTING.md`).
- Don't change pin numbers, servo values or timing constants in the firmware without updating `docs/rig/capture.md`; the dataset's tags depend on them.
- Docs pages start with a `#` title and keep `mkdocs.yml` nav in sync. Links from `docs/` to files elsewhere in the repo are fine; the build hook turns them into GitHub links.
- Don't invent part numbers, values or file names. If something is unknown, leave a `<!-- TODO -->` comment.
