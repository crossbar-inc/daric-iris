---
title: IRIS
description: Build an IRIS setup and look inside an unopened chip with infrared light. Guides, code and data for a manual setup and an automated rig.
hide:
  - navigation
---

# IRIS: infrared chip inspection

<p class="iris-lead">IRIS (Infra-Red, In Situ) photographs the wiring inside a chip without opening it. These docs explain how to build a manual setup or an automated rig, and how to compare your pictures with the published design.</p>

[Get the code](https://github.com/crossbar-inc/daric-iris){ .md-button .md-button--primary } [Browse the images](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images){ .md-button } [Watch the talk](https://www.youtube.com/watch?v=eNBqDjiDfSc){ .md-button }

![The automated IRIS rig: camera on a pillar stand above the rotating LED plate, with the control box beside it](img/full-setup.jpg){ .iris-hero }

<p class="iris-caption">Our automated rig, with the control box on the right</p>

<!-- TODO: add a hero pair here: one IR composite next to the matching region of the chip layout -->

Silicon is transparent at about 1050 nm. An infrared LED lights the chip from the side, and a camera without its infrared filter records what reflects back. Internal features only light up from specific angles, so you take several pictures and move the light between them. [Bunnie Huang](https://www.bunniestudios.com/blog/2023/infra-red-in-situ-iris-inspection-of-silicon/) developed the IRIS method.

IRIS works on chips with the back of the silicon exposed. Many chips are mounted this way, face down on the board. One example is the chip on the Dabao evaluation board. It comes in a chip-scale package (CSP) and has the same silicon as [Daric](daric-chip-overview.md), CrossBar's Secure Processing Unit.

Why it matters: from the outside, you cannot see whether a chip was swapped or tampered with. For Daric, CrossBar publishes the chip's design, a [layout reference](../gds/README.md) and reference images. Compare the layout and the images with your own pictures to check the position and size of large blocks, such as memory. A swapped chip with extra memory, for example, shows blocks that should not be there. See [Known limitations](limitations.md).

New to IRIS? [Start with the story](https://crossbar-inc.com/pages/iris), or read [Bunnie's IRIS project](https://bunnie.org/iris/).

<div class="grid cards" markdown>

-   :material-hand-back-right-outline:{ .lg .middle } **DIY at home: Manual setup**

    ---

    Bunnie Huang's low-cost setup: a camera, an infrared LED and a stand. You move the light by hand.

    [:octicons-arrow-right-24: Manual setup](manual-setup.md)

-   :material-wrench-outline:{ .lg .middle } **Higher demand: Automated rig**

    ---

    A step up that we built for our own work at CrossBar. Motors move the light for you.

    [:octicons-arrow-right-24: Automated rig](automated-rig.md)

-   :material-camera-outline:{ .lg .middle } **Run a capture**

    ---

    The Arduino sketch, the capture program and the start script for the automated rig.

    [:octicons-arrow-right-24: Software](rig/capture.md)

-   :material-database-outline:{ .lg .middle } **Browse the images**

    ---

    About 220 scans from our automated rig, with a guide to the file names. We call each scan a run.

    [:octicons-arrow-right-24: Dataset](dataset.md)

-   :material-layers-search-outline:{ .lg .middle } **Analyze with IRIS Fusion**

    ---

    Combine the pictures from one run, trace pixels to their source and overlay the Daric layout.

    [:octicons-arrow-right-24: Method](iris-methodology.md)

-   :material-telescope:{ .lg .middle } **Understand the optics**

    ---

    Resolution, depth of field, and why the images look the way they do.

    [:octicons-arrow-right-24: Optics](rig/optics.md)

</div>

The IRIS code, rig files and layout reference are in one repository:

```sh
git clone https://github.com/crossbar-inc/daric-iris
```

## Which setup should you build?

The manual setup is sufficient for checking a chip at home. Completing 200+ chip scans quickly requires automation, so we built a rig that positions the light for us.

| Feature | Manual setup | Automated rig |
|---|---|---|
| Purpose | Checking a chip at home | Exploring light positions and scanning many boards |
| Designed by | Bunnie Huang | CrossBar |
| Camera | Most cameras, with the infrared filter removed | A Touptek camera, with the infrared filter removed. Cameras that do not use the ToupTek SDK need their own capture program. |
| Light | You move an infrared LED by hand | Motors move two 1050 nm LEDs |
| Taking a picture | You save each picture yourself | The Arduino triggers each picture |
| Repeatability | Depends on your hand | Follows a preset sequence. The plate position is approximate. |
| Guide | [Manual setup](manual-setup.md) | [Automated rig](automated-rig.md) |

### Bunnie's microscope rig

Bunnie Huang also designed a larger machine, published in [bunnie/iris-hw](https://github.com/bunnie/iris-hw). Both machines use motors to change the angle of the light, but they work differently:

- **His machine** moves a microscope across the chip and joins many close-up pictures into one. Its lights are mounted around the microscope and travel with it. It is built on the open-source Jubilee motion platform.
- **Our automated rig** keeps the camera still and photographs the whole chip at once. Its lights sit on a plate that turns around the board. It does not use the Jubilee platform.

Because the designs are different, our rig has its own repository. To build his machine, see his [IRIS page](https://bunnie.org/iris/).

| Feature | Our automated rig | Bunnie's microscope rig |
|---|---|---|
| Imaging | Whole chip in one frame | High-NA objective lens, stitched tiles |
| Swapping boards | Place the board in the jig; no refocusing | Slower; needs refocusing |
| Depth of field | Large; no Z adjustment needed | Very small; needs a piezo Z stage |
| Resolution | About one pixel per 2 µm | Near the wavelength (about 1 µm) |
| Portability | Fits in a bag | Large and heavy |

[Optics](rig/optics.md) explains the trade-offs.

## How the automated rig takes a scan

Before the first scan, remove the camera's infrared filter (IR-cut filter), so infrared light passes. We also fitted an 850 nm longpass filter to block visible light. You can leave it out if you turn off the lights.

1. **Press start.** The capture program opens a new numbered run folder. The rotating plate spins to its limit switch, then turns back to the first position.
2. **Dark frame.** One picture with both LEDs off, for background subtraction.
3. **Sweep the arms.** At each plate position, the upper LED's arm steps through its positions with a picture at each, then the lower LED's arm does the same.
4. **Next position.** The plate turns a little further and the sweep repeats.

Each picture is saved as a raw 12-bit TIFF, a contrast-stretched PNG preview and a JSON file of settings. See [Software](rig/capture.md).

!!! warning "Don't drop the filter into the camera"
    With the IR-cut filter removed, nothing stops the longpass from threading too far and falling into the camera body. Nothing locks it in place either, so take it out before you travel.

## Introduced at Devcon 8

We introduced the automated rig at Devcon 8, an Ethereum developer conference in Mumbai, in November 2026. Participants let us scan their own boards, and we published the images for anyone to use.

!!! info "Did we scan your board?"
    If we gave you a run number at the event, your board's images are in the dataset folder that starts with that number, under `captures/`, for example `captures/0160_exp946ms_gain457pct_20261104_202256/`.

    [:octicons-arrow-right-24: Open the dataset](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images/tree/main/captures)

## Try it on real data

Run [0160](dataset.md#example-run-0160) is a complete scan of a participant's chip from Devcon 8, with 15 pictures. It is a good first input for IRIS Fusion.

## Status

The automated rig is complete, and IRIS Fusion 0.1.11 is published with the Daric layout reference. We are also assembling a copy of Bunnie's microscope rig, which runs on the Jubilee motion platform. See [Lessons and next steps](lessons.md).
