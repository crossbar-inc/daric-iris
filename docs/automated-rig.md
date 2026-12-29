---
title: "Higher demand: Automated rig"
description: Overview of CrossBar's automated IRIS rig, what we used, and the steps to build your own version and scan a board.
---

# Higher demand: Automated rig

<p class="iris-lead">The automated rig is a step up from the manual setup. Motors move the light for you, through a preset sequence of positions.</p>

You do not need this rig to check a chip at home. The [manual setup](manual-setup.md) is sufficient for that. Completing 200+ chip scans quickly requires automation, so we built a rig that positions the light for us.

![Automated IRIS rig: a camera on a stand above the board, two infrared LEDs on motorized arms that turn around it with one LED on, and a control box beside the rig](img/automated-rig.svg)

## What we used

| Part | Details |
|---|---|
| **1. Camera** | Touptek E3ISPM08300KPE with its infrared filter removed. It is the same model as in [Bunnie's microscope rig](index.md#bunnies-microscope-rig). Most cameras can work, but our capture program needs a camera that uses the ToupTek SDK (`miicam`). |
| **2. Lens and filter** | Omax M5745TD-C075-3PL lens and MidOpt LP850-25.4 longpass filter. The longpass filter is optional if you turn off the lights. |
| **3. Infrared LEDs** | Two 1050 nm LEDs on servo arms |
| **4. Stand and stage** | AmScope pillar stand, focus block and adapter, plus printed parts for the rotating plate |
| **5. Control** | Arduino Nano on our circuit board, relays, servos, limit switches, a start button and two bench power supplies |

You also need a Windows PC. The full parts lists are in [Hardware and fasteners](rig/hardware.md), [Optical components](rig/optics.md#optical-components) and [3D-printed parts](rig/printed-parts.md).

!!! note "Use our design as a starting point"
    We do not recommend printing our exact parts. Adapt the design to your own parts, and use a stepper motor to turn the plate. Our Arduino sketch and circuit board drive a servo, so a stepper motor also needs its own driver and changes to the sketch. [Lessons](lessons.md) explains why a stepper is better.

!!! warning "Protect your eyes"
    Infrared light is invisible. Never look into the LEDs while they are on.

## Build the rig

1. **Prepare the camera.** Remove the infrared filter behind the lens mount. [Optics](rig/optics.md#camera-filters-and-c-mount) describes where it is. Then fit the longpass filter, if you use one, and the lens. Do not thread the filter in too far, or it can fall into the camera.
2. **Adapt and print the parts, then build the rotating plate.** See [3D-printed parts](rig/printed-parts.md).
3. **Wire the control box.** Connect the Arduino, relays, servos and LEDs. See [Electronics and power](rig/electronics.md).
4. **Align the camera and the chip.** Fix the rig to the bench, then move the camera stand to line up the camera with the chip. See [Setup and alignment](rig/setup.md).
5. **Install the software.** Flash the Arduino sketch and install the capture program with the camera's SDK. See [Capture software](rig/capture.md).
6. **Fit the LED arms.** Switch on the rig, so the servos move to their start position. Then attach each arm so that it points about 45° up from the plate. See [What a run does](rig/capture.md#what-a-run-does).

## Scan a board

1. Start the capture program on the PC. A live picture opens. See [Capture software](rig/capture.md#run).
2. Place the board in the jig and check the focus in the live picture. The rig's LEDs stay off until you press start, so use a [handheld infrared flashlight](rig/printed-parts.md#optional-handheld-ir-flashlight) if the picture is too dark.
3. If you left out the longpass filter, turn off the room lights.
4. Press start. The rig takes one dark picture, then moves the light and takes a picture at each position.
5. Wait for the scan to finish. [Run 0160](dataset.md#example-run-0160) took about 40 seconds for 15 pictures.

## Compare your pictures with the design

[IRIS Fusion](iris-methodology.md) combines the pictures from a scan and overlays the [Daric layout reference](../gds/README.md).

- **What you can check:** the position and size of large blocks, such as memory.
- **What you cannot check:** single transistors and logic gates, which are too small for this light. The reference covers two layers of the chip, and a match in one area does not prove that the whole chip is unchanged.

[Why the images look this way](why-images.md) and [Known limitations](limitations.md) give the details.
