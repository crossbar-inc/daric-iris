# Daric IRIS

**[Docs](https://crossbar-inc.github.io/daric-iris/) · [Devcon 8 images (Hugging Face)](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images) · [Devcon 8 talk](https://www.youtube.com/watch?v=eNBqDjiDfSc) · [CrossBar](https://crossbar-inc.com)**

Infra-Red, In Situ (IRIS) inspection uses infrared light to image structures through a chip's silicon without opening it. CrossBar uses it to inspect Daric, its first Secure Processing Unit. This repository covers:

- **A manual setup:** the low-cost way to check a chip, based on Bunnie Huang's home setup. You need a camera without its infrared filter and an infrared LED. [Guide](docs/manual-setup.md)
- **The automated rig:** a fixed camera looks at the chip while 1050 nm LEDs on servo arms step through a fixed sequence of lighting angles. Arduino firmware, capture software, 3D-printed parts, PCB and parts lists.
- **IRIS Fusion:** software that fuses a capture into composite images, traces every fused pixel back to the picture it came from, and overlays the design layout.
- **The Daric layout reference:** a processed layout of the chip for comparison.

About 220 runs from the rig are public on [Hugging Face](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images) under CC0. They include our trial runs and participants' own chips from Devcon 8, the Ethereum developer conference where we introduced the rig in November 2026. [Run 0160](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images/tree/main/captures/0160_exp946ms_gain457pct_20261104_202256) is a complete 15-picture run and a good first input.

![The automated IRIS rig: camera on a pillar stand above the rotating LED plate, with the control box beside it](docs/img/full-setup.jpg)

## Start here

- **Build a manual setup:** [docs: Manual setup](docs/manual-setup.md).
- **Build the automated rig:** [docs: overview](docs/automated-rig.md) → [3D-printed parts](https://crossbar-inc.github.io/daric-iris/rig/printed-parts/) → hardware → electronics → setup.
- **Capture with the automated rig:** flash [`software/firmware`](software/firmware/README.md) to an Arduino Nano and run [`software/capture/ir_capture.py`](software/capture/README.md) on a Windows PC.
- **Analyze:** install [IRIS Fusion](software/iris-fusion/README.md) and follow the first inspection below, using example run 0160 or the [synthetic example](examples/README.md).
- **Understand the results:** [Why the images look this way](https://crossbar-inc.github.io/daric-iris/why-images/) and [known limitations](docs/limitations.md).

## First inspection with IRIS Fusion

**IRIS Fusion** processes imagery acquired on an IR setup such as the rig above. You can try the entire software workflow with generated imagery before acquiring a chip. [Chip background and publications](docs/daric-chip-overview.md)

1. On Windows x64, clone or extract this repository. From its root, run the following in PowerShell after installing x64 Python 3.12.10, uv, Rust and the MSVC C++ build tools. [Installation and build instructions](software/iris-fusion/README.md)
   ```powershell
   cd software/iris-fusion
   uv sync --frozen
   uv run iris-fusion
   ```
2. Verify the checksum and extract the ZIP using the [reference package instructions](gds/README.md). Keep its `processed-gds` folder intact.
3. Record one field under changing illumination, download [run 0160](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images/tree/main/captures/0160_exp946ms_gain457pct_20261104_202256), or generate the [synthetic example](examples/README.md). Select **Movie…** or **PNG images…** in the application.
4. Choose **Output folder…** and select **Full package (ZIP)** in **Settings** for a reviewable source record. Click **Analyze & Fuse**.
5. Inspect a feature in the consensus and best-region images. Use the source map and pixel inspector to identify the contributing samples. In **GDS overlay**, open the prepared layout and check the placement against visible landmarks.
6. Record which features agree, disagree or cannot be resolved. Save the output ZIP and reference checksum with your observations. A successful source check establishes how the image was produced. The physical interpretation still requires evidence. [Guided inspection](tutorials/README.md)

## Repository guide

| Location | What it contains |
| --- | --- |
| [hardware/printed-parts](hardware/printed-parts/README.md) | 3D-printable parts for the rig and an optional handheld IR flashlight |
| [hardware/pcb](hardware/pcb/README.md) | Relay interface PCB: Gerber files and the prompt used to design it |
| [hardware/bom](hardware/bom/README.md) | Parts lists as CSV: printed parts, bought hardware, fasteners |
| [software/firmware](software/firmware/README.md) | Arduino Nano sketch: moves the plate and LED arms and triggers each capture |
| [software/capture](software/capture/README.md) | `ir_capture.py`: live view and raw 12-bit capture from the camera, triggered by the Arduino (Windows) |
| [software/iris-fusion](software/iris-fusion/README.md) | Desktop application, CLI, Rust kernels, tests, packaging and source provenance |
| [gds](gds/README.md) | Daric reference ZIP, layer and coordinate conventions, checksum |
| [docs](docs/index.md) | Source of the [docs site](https://crossbar-inc.github.io/daric-iris/): rig build guide, [inspection method](docs/iris-methodology.md), [chip background](docs/daric-chip-overview.md), [limitations](docs/limitations.md) |
| [tutorials](tutorials/README.md) | Acquisition through evidence export and interpretation |
| [examples](examples/README.md) | Reproducible five-image synthetic capture and expected verification result |
| [tools](tools/) | `build_hf_metadata.py` for the dataset viewer; docs build hook |

AI coding agents: see [AGENTS.md](AGENTS.md).

## Distribution and attribution

IRIS Fusion and its associated software documentation are available under the [MIT License](LICENSE). The Daric layout data has separate [usage terms](gds/README.md#usage-terms). The license for the rig's hardware files (`hardware/`) and its firmware and capture software (`software/firmware`, `software/capture`) is still being chosen. <!-- TODO: e.g. CERN-OHL-P-2.0 for hardware/, and confirm MIT covers software/firmware and software/capture -->
The Devcon 8 images on Hugging Face are CC0. CrossBar branding is outside the software license. Bundled third-party components retain their own [licenses and notices](software/iris-fusion/packaging/THIRD_PARTY_NOTICES.txt).

See the [contribution guide](CONTRIBUTING.md), [citation metadata](CITATION.cff) and [changelog](CHANGELOG.md).
