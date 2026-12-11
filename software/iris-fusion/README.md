# IRIS Fusion 0.1.11

IRIS Fusion turns changing-illumination video or a set of PNGs from one field into a reference image, a consensus image and a best-region composite. It records where each valid primary pixel came from and can independently check the saved result against the original inputs. Processed views help readers explore detail. A separate overlay compares the scan to a prepared GDS reference.

## Install and launch on Windows

**The program has only been tested on Windows.** The installer targets x64 Windows 10 22H2 and Windows 11. Plan for at least 16 GB of RAM and free local disk space for the originals, intermediate files and output. Large captures and raw GDS preparation can require substantially more.

This checkout distributes source. Install Git, x64 CPython 3.12.10 (the checkout's default), uv, stable Rust for `x86_64-pc-windows-msvc`, and Microsoft's C++ Build Tools with the Windows SDK. The first build needs network access to obtain dependencies. Use [Python for Windows](https://www.python.org/downloads/windows/), [uv installation](https://docs.astral.sh/uv/getting-started/installation/) and [Rust for Windows](https://www.rust-lang.org/tools/install).

Open PowerShell in **this directory** (`software/iris-fusion`). uv creates a local environment, installs the application with Hatchling, and builds the pinned native kernels from `native/` using maturin and Cargo.

```powershell
uv sync --frozen
uv run iris-cli version
uv run iris-fusion
```

If you use uv-managed Python instead of a separately installed interpreter, run `uv sync --frozen --python 3.12 --managed-python` for initial setup. Keep using the same environment for the following commands.

The desktop application has **Movie…**, **PNG images…** and **Output folder…** controls. Choose **Full package (ZIP)** under **Settings** to retain the data needed for later source inspection. Use the [inspection tutorial](../../tutorials/README.md) for the rest of the workflow.

## Command line

```powershell
uv run iris-cli --help
uv run iris-cli analyze --help
```

`analyze` accepts a movie (`--input`), a list of PNGs (`--images`), or a parent capture directory (`--latest-images-folder`). Without `--output-mode` it writes a run directory for the CLI's `verify`, `process` and `export` commands. With `--output-mode full` or `compact` it writes a permanent ZIP. The [worked example](../../examples/README.md) analyzes, verifies and exports a synthetic run.

## Develop and package

`src/iris_core` contains the algorithms, package formats and verifier. `iris_worker` runs jobs outside the GUI process. `iris_cli` and `iris_gui` are the user entry points. `src/iris_testkit` provides synthetic inputs for development. Python dependencies are pinned in `uv.lock` and native dependencies in `native/Cargo.lock`.

```powershell
uv run python -m pytest -q
uv run python tools/native_licenses.py --check
uv build --wheel
```

The test suite includes unit, synthetic integration and viewer tests. Viewer tests use locally installed Edge and Chrome. Two display-rotation tests require the FFmpeg CLI on PATH. Some native-window checks require an interactive desktop. Tests generate their own data. The Python wheel needs the matching locally built `iris-native` dependency; the checkout and lockfile are the source installation path.

To build an installer, start from a clean local checkout at a release tag, use a system-installed x64 Python 3.12 and install Inno Setup 6 in its standard per-user location. In this directory, run:

```powershell
.\packaging\build_windows.ps1
```

For a portable Inno Setup 6 installation, pass its ISCC.exe path with `-InnoCompiler`. The script builds the shared PyInstaller runtime, GUI, CLI and GDS worker, checks the bundled libraries and license material, then invokes Inno Setup. It produces the installer and checksum under `dist/release-<version>-<commit>/installer/`. Use a fresh output location for a new build. The script generates unsigned installers. A future approved binary distribution can supply the installer and checksum together as release assets.

If the toolchain, input reader, reference loader or verification fails, see [known limitations and troubleshooting](../../docs/limitations.md). For package contents and pixel interpretation see the [methodology](../../docs/iris-methodology.md).

## Source and attribution

| Field | Snapshot |
| --- | --- |
| Upstream | [shjo-dev/iris-fusion](https://github.com/shjo-dev/iris-fusion) |
| Branch and commit | `dev` at `d62c11d5267117cf8f47bf9245c9ad7fee69c51b` |
| Application / native extension | 0.1.11 / 0.1.0 |
| Imported | 2026-12-11 |
| Upstream contributor credits | SH Jo and SHJo, as recorded in the source history |
| Distribution terms | IRIS Fusion and its native extension use the [MIT License](../../LICENSE). Bundled dependencies retain their [third-party licenses](packaging/THIRD_PARTY_NOTICES.txt). |

This import retains the application, native implementation, dependency pins, synthetic fixtures, public tests, packaging and verification tools. It omits private-fixture tests, internal plans, audit evidence, agent handoffs and workstation reports. Distribution-specific changes cover documentation, installer text and branding labels, repository paths and the hygiene hook, and acceptance of both SHA-1 and SHA-256 Git identities in alignment records. Archive test fixtures and the processed-image review tool use the exported `IRIS/` root. The build script accepts a portable Inno compiler path. The movie diagnostics isolate settings and package storage so the supplied movie takes precedence over saved automatic capture preferences. The analysis diagnostic waits for the GUI to open its result before checking source pixels. The Daric checkout's commit is the build identity reported by the application.
