# Known limitations and troubleshooting

- **Operating systems. The program has only been tested on Windows.** The packaging target is x64 Windows 10 22H2 or Windows 11. This repository does not establish compatibility with every Windows configuration, macOS, Linux, Windows on Arm or 32-bit Windows.
- **Acquisition sets the optical limit.** Exposure, focus, package accessibility, lighting angle and camera sampling affect what is visible. Digital enhancement can amplify noise and add halos. This workflow cannot resolve every transistor, electrical connection, hidden layer or functional modification.
- **Source reconstruction has a narrow meaning.** A verified primary pixel matches a particular decoded grayscale sample. Camera processing and video compression are already present in that sample. Checksums establish byte identity relative to a recorded digest. They cannot authenticate the physical sample or its acquisition history.
- **Geometry is approximate.** Integer registration, different lighting states, repeated structures and inferred placement can leave a feature misregistered. Mask pitch is a design-grid property. Coarse alignment supplies no certified physical error bound.
- **Coverage is partial.** The reference contains two selected layers and has no declared chip revision. Similarity in one field cannot establish whole-chip equivalence, functionality or the absence of modifications.
- **Review scope depends on the archive.** A reopened minimum ZIP lacks the canonical frames and detailed maps needed to repeat full pixel-level verification. Preserve a full ZIP for independent review. The original inputs and filenames may be sensitive in either format.
- **Reproduction depends on the environment.** Record the software commit, component versions and input hashes. Decoder versions, numerical libraries and platform differences can affect results. The synthetic example exercises software behavior. Physical performance needs independent captures and expert interpretation.

## When a workflow stops

| Symptom | Check |
| --- | --- |
| `uv sync` cannot build `iris-native` | Use x64 Python 3.12, the MSVC Rust toolchain, Microsoft C++ Build Tools and Windows SDK. Run from `software/iris-fusion`. |
| A PNG is rejected | Use equal-sized 8-bit grayscale or RGB PNGs without transparency. Preserve originals if preparing a separate compatible input set. |
| The latest capture is empty or changes during the run | Finish acquisition before selecting the folder. Select the PNGs explicitly if more than one capture is plausible. |
| A movie produces little usable detail | Check the decoded preview, focus and exposure. Record the same field under several stable illumination settings. |
| The reference folder is rejected | Check the ZIP checksum, extract into a fresh directory, and select the folder containing both JSON files and the tiles. |
| Auto-align retains the current position | Check the selected layer, field, orientation and multiple landmarks. Record ambiguity where a unique placement is unavailable. |
| Verification fails or an export is denied | Preserve the originals and diagnostics. Check the verification scope, available space and output permissions. Retry in a short local path using a new ZIP filename. |
