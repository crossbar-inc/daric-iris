---
title: IRIS
description: Build notes, code and data for the IRIS rig Crossbar used at DevCon8 to look inside unopened chips with 1050 nm light.
hide:
  - navigation
---

# IRIS: DevCon8 inspection rig

<p class="iris-lead">Look inside an unopened chip with 1050 nm light. Build notes, code and data for the rig Crossbar used at DevCon8.</p>

[Get the code](https://github.com/crossbar-inc/daric-iris){ .md-button .md-button--primary } [Browse the images](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images){ .md-button } [Watch the talk](https://www.youtube.com/watch?v=eNBqDjiDfSc){ .md-button }

![The DevCon8 IRIS rig: camera on a pillar stand above the rotating LED plate, with the control box beside it](img/full-setup.jpg){ .iris-hero }

<!-- TODO: add a hero pair here: one IR composite next to the matching region of the chip layout -->

Silicon is transparent at about 1050 nm. A camera fitted with a longpass filter looks at the chip while 1050 nm LEDs light it from the side. Internal features only light up from specific angles, so the rig steps the LEDs through a fixed sequence of positions and takes a picture at each. IRIS was developed by [Bunnie Huang](https://www.bunniestudios.com/blog/2023/infra-red-in-situ-iris-inspection-of-silicon/); these docs cover our version.

Why it matters: for Daric, Crossbar publishes the chip's design alongside reference images, so you can check that the chip on your board is the one we released, without opening it. New to IRIS? [Start with the story](https://crossbar-inc.com/pages/iris), or read [Bunnie's IRIS project](https://bunnie.org/iris/).

<div class="grid cards" markdown>

-   :material-wrench-outline:{ .lg .middle } **Build the rig**

    ---

    Printed parts, hardware, wiring and alignment.

    [:octicons-arrow-right-24: 3D-printed parts](rig/printed-parts.md)

-   :material-camera-outline:{ .lg .middle } **Run a capture**

    ---

    The Arduino sketch, the capture program and the start script.

    [:octicons-arrow-right-24: Software](rig/capture.md)

-   :material-database-outline:{ .lg .middle } **Browse the images**

    ---

    Every DevCon8 capture, with a guide to the file names.

    [:octicons-arrow-right-24: Dataset](dataset.md)

-   :material-layers-search-outline:{ .lg .middle } **Analyze with IRIS Fusion**

    ---

    Fuse a run, trace pixels to their source and overlay the Daric layout.

    [:octicons-arrow-right-24: Method](iris-methodology.md)

-   :material-telescope:{ .lg .middle } **Understand the optics**

    ---

    Resolution, depth of field, and why the images look the way they do.

    [:octicons-arrow-right-24: Optics](rig/optics.md)

</div>

```sh
git clone https://github.com/crossbar-inc/daric-iris
```

## How a capture works

1. **Swap the filter.** Remove the camera's IR-cut filter and fit an 850 nm longpass, so visible reflections are blocked and infrared passes.
2. **Press start.** The capture program opens a new numbered run folder. The rotating plate spins to its limit switch, then turns back to the first position.
3. **Dark frame.** One picture with both LEDs off, for background subtraction.
4. **Sweep the arms.** At each plate position, the upper LED's arm steps through its positions with a picture at each, then the lower LED's arm does the same.
5. **Next position.** The plate turns a little further and the sweep repeats.

Each picture is saved as a raw 12-bit TIFF, a contrast-stretched PNG preview and a JSON file of settings. See [Software](rig/capture.md).

!!! warning "Don't drop the filter into the camera"
    With the IR-cut filter removed, nothing stops the longpass from threading too far and falling into the camera body. Nothing locks it in place either, so take it out before you travel.

## Which build is this?

There are two quite different ways to build an IRIS system. These docs cover the first.

| | DevCon8 rig (this repo) | Microscope rig ([bunnie/iris-hw](https://github.com/bunnie/iris-hw)) |
|---|---|---|
| Imaging | Whole chip in one frame | High-NA objective lens, stitched tiles |
| Swapping boards | Drop it in the jig and go | Slower; needs refocusing |
| Depth of field | Large; no Z adjustment needed | Very small; needs a piezo Z stage |
| Resolution | About one pixel per 2 µm | Near the wavelength (about 1 µm) |
| Portability | Fits in a bag | Large and heavy |

[Optics](rig/optics.md) explains the trade-offs.

!!! info "Were you at DevCon8?"
    If we gave you a run number, your board's images are in the dataset folder that starts with that number, under `captures/`, for example `captures/0160_exp946ms_gain457pct_20261104_202256/`.

    [:octicons-arrow-right-24: Open the dataset](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images/tree/main/captures)

## Try it on real data

Run [0160](dataset.md#example-run-0160) is a complete 15-picture sweep of a participant's chip from DevCon8, a good first input for IRIS Fusion.

## Status

The DevCon8 rig is complete and was used at the show, and IRIS Fusion 0.1.11 is published with the Daric layout reference. A Jubilee-based microscope rig is being assembled. See [Lessons and next steps](lessons.md).
