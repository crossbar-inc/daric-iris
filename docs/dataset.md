---
description: Where the Devcon 8 IRIS images are, how the files are named, and how to load them.
---

# Dataset

About 220 runs captured with our automated rig, from Devcon 8 participants' chips in Mumbai and from trial runs in the weeks before, are on Hugging Face under CC0 (public domain):

**[MarkDavisCBCB/DevCon8_IRIS_images](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images)** (about 37.6 GB)

The dataset card there is the full guide to the files. This page is a summary.

!!! tip "Were you at Devcon 8?"
    If we gave you a run number, your board's images are in the folder under `captures/` that starts with that number.

## Example run 0160

Run `0160`, captured on 4 November 2026 during Devcon 8, is a complete sweep with the sketch in this repo: 15 pictures.

| Image | Tag | Light |
|---|---|---|
| 1 | `CR2_dark` | Both LEDs off |
| 2–4 | `CR2400_L1_100`, `_110`, `_120` | Upper LED, plate position 2400 |
| 5–8 | `CR2400_L2_126`, `_130`, `_134`, `_138` | Lower LED, plate position 2400 |
| 9–11 | `CR2600_L1_100`, `_110`, `_120` | Upper LED, plate position 2600 |
| 12–15 | `CR2600_L2_126`, `_130`, `_134`, `_138` | Lower LED, plate position 2600 |

Exposure 946 ms, gain 457%. About 18% of the pixels in the lit frames are at 4095, mostly on the circuit board around the chip.

[:octicons-arrow-right-24: Browse run 0160 on Hugging Face](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images/tree/main/captures/0160_exp946ms_gain457pct_20261104_202256)

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="MarkDavisCBCB/DevCon8_IRIS_images",
    repo_type="dataset",
    allow_patterns="captures/0160_*/*",
    local_dir="iris_data",
)
```

Then open the `_view.png` files in IRIS Fusion with **PNG images…**, or analyze the `.tif` files yourself.

## Layout

```
captures/
  <run>_exp<ms>ms_gain<pct>pct_<YYYYMMDD>_<HHMMSS>/     one folder per run
    <image>_<YYYYMMDD>_<HHMMSS>_<ms>_<tag>.tif          raw image, 12-bit values in 16-bit words
    <image>_<YYYYMMDD>_<HHMMSS>_<ms>_<tag>_view.png     preview, contrast stretched per image
    <image>_<YYYYMMDD>_<HHMMSS>_<ms>_<tag>.json         exposure, gain, black level, saturation
```

A new run folder starts when the start button is pressed, when N is pressed in the capture program, or when exposure or gain change. So a folder isn't always one complete sweep.

## Tags: where the light was

| Tag | Meaning |
|---|---|
| `CR<c>_L1_<n>` | Upper LED on, arm at value `n` |
| `CR<c>_L2_<n>` | Lower LED on, arm at value `n` |
| `CR<c>_dark` | Both LEDs off. Here `c` is a loop counter, not a position. |
| `manual` | Taken with the space bar |

- **`c`** is how long, in milliseconds, the plate has spun counter-clockwise since leaving the limit switch. Treat it as an approximate position. In late-October runs every tag reads `CR0`: those used a single plate position.
- **`n`** is the value passed to `Servo.write()`, not an angle. With the 900–2100 µs range, the pulse width is `900 + n × 1200/180` µs. Larger values lift the arm further from the plate; the arms park at 90.

## Using the files

- Use the **`.tif`** files for analysis: 3840 × 2160, one channel, the raw Bayer mosaic with no processing. At 1050 nm the colour filters pass light about equally, so treat it as monochrome or bin 2 × 2. Values run 0–4095, so most viewers show them almost black.
- Use the **`_view.png`** files only for browsing: each one is stretched differently, so brightness can't be compared between them.
- Subtract the run's dark frame from each lit image, in floating point, to remove the background.

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="MarkDavisCBCB/DevCon8_IRIS_images",
    repo_type="dataset",
    allow_patterns="captures/0009_*/*",   # one run; "captures/*/*.json" fetches metadata only
    local_dir="iris_data",
)
```

The dataset card has a complete example that parses folder names, tags and metadata, reads the TIFFs with `tifffile`, and subtracts the dark frame.

## Metadata table

[`tools/build_hf_metadata.py`](https://github.com/crossbar-inc/daric-iris/blob/main/tools/build_hf_metadata.py) turns the file names and JSON files into one `metadata.jsonl` with a row per image: run, plate position, LED, arm value, exposure, gain and saturation. Uploaded to the dataset's `captures/` folder, it makes these columns browsable in the Hugging Face dataset viewer and available through `datasets.load_dataset`.
