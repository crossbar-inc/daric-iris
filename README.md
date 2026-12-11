# Daric IRIS

Daric IRIS brings three pieces of an inspection together: a recording of a physical Daric chip, software that traces fused image pixels back to that recording, and a processed layout reference for the same chip family. Use it to investigate a visible feature, revisit its source under different lighting, and compare its position with selected design layers.

Daric is CrossBar's first Secure Processing Unit. Infra-Red, In Situ (IRIS) inspection uses infrared light to image structures through accessible silicon. **IRIS Fusion** processes imagery acquired on a separate optical setup. The repository includes the software and the reference data. You can try the entire software workflow with generated imagery before acquiring a chip. [Chip background and publications](docs/daric-chip-overview.md)

## First inspection

1. On Windows x64, clone or extract this repository. From its root, run the following in PowerShell after installing x64 Python 3.12.10, uv, Rust and the MSVC C++ build tools. [Installation and build instructions](software/iris-fusion/README.md)
   ```powershell
   cd software/iris-fusion
   uv sync --frozen
   uv run iris-fusion
   ```
2. Verify the checksum and extract the ZIP using the [reference package instructions](gds/README.md). Keep its `processed-gds` folder intact.
3. Record one field under changing illumination, or generate the [synthetic example](examples/README.md). Select **Movie…** or **PNG images…** in the application.
4. Choose **Output folder…** and select **Full package (ZIP)** in **Settings** for a reviewable source record. Click **Analyze & Fuse**.
5. Inspect a feature in the consensus and best-region images. Use the source map and pixel inspector to identify the contributing samples. In **GDS overlay**, open the prepared layout and check the placement against visible landmarks.
6. Record which features agree, disagree or cannot be resolved. Save the output ZIP and reference checksum with your observations. A successful source check establishes how the image was produced. The physical interpretation still requires evidence. [Guided inspection](tutorials/README.md)

## Repository guide

| Location | What it contains |
| --- | --- |
| [software/iris-fusion](software/iris-fusion/README.md) | Desktop application, CLI, Rust kernels, tests, packaging and source provenance |
| [gds](gds/README.md) | Daric reference ZIP, layer and coordinate conventions, checksum |
| [docs](docs/iris-methodology.md) | Inspection method, [chip background](docs/daric-chip-overview.md), [limitations and troubleshooting](docs/limitations.md) |
| [tutorials](tutorials/README.md) | Acquisition through evidence export and interpretation |
| [examples](examples/README.md) | Reproducible five-image synthetic capture and expected verification result |
| [assets/screenshots](assets/screenshots/processed-fusion.png) | Application view from the synthetic example |

## Distribution and attribution

IRIS Fusion and its associated software documentation are available under the [MIT License](LICENSE). The Daric layout data has separate [usage terms](gds/README.md#usage-terms). CrossBar branding is outside the software license. Bundled third-party components retain their own [licenses and notices](software/iris-fusion/packaging/THIRD_PARTY_NOTICES.txt).

See the [contribution guide](CONTRIBUTING.md), [citation metadata](CITATION.cff) and [changelog](CHANGELOG.md).
