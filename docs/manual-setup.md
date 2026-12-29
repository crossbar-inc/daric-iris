---
description: Build Bunnie Huang's low-cost home IRIS setup with a modified microscope camera and an infrared LED that you move by hand.
---

# DIY at home: Manual setup

<p class="iris-lead">To check a chip with IRIS, you need a camera without its infrared filter, an inexpensive infrared LED with a small power supply, a stand and a dark room. You move the light by hand.</p>

Bunnie Huang developed the IRIS method and this home setup. The steps below summarize his [video](https://bunniefoo.com/iris/iris_at_home.mp4) and his [introduction to IRIS](https://www.bunniestudios.com/blog/2023/infra-red-in-situ-iris-inspection-of-silicon/). His [IRIS page](https://bunnie.org/iris/) links to all of his instructions.

![Manual IRIS setup: a microscope camera on a stand above the chip, and an infrared LED moved by hand](img/manual-setup.svg)

## What you need

| Part | What to look for |
|---|---|
| **1. Camera and lens** | Most cameras can work if you can remove the infrared filter and focus closely on the chip. Bunnie used an entry-level Hayear microscope camera with its matching lens. |
| **2. Infrared LED** | An inexpensive LED with a wavelength of 1050 to 1070 nm. Stay within the current rating in the LED's datasheet. Bunnie used two 1070 nm, 100 mA LEDs on a simple variable-current supply. |
| **3. Stand** | A stand that holds the camera still above the chip and lets you adjust the focus. |
| **4. Chip** | A chip with the back of its silicon exposed, such as the one on the Dabao evaluation board. |

You do not need a longpass filter. Turning off the lights serves the same purpose: it keeps visible light out of the picture.

!!! warning "Protect your eyes"
    Infrared light is invisible. Never look into the LED while it is on, and never point it at anyone. Follow the safety information that comes with your LED.

## Remove the infrared filter

Most cameras have a small filter that blocks infrared light. Open the camera and take it out. [Bunnie's video](https://bunniefoo.com/iris/iris_at_home.mp4) shows how he did it. Other cameras come apart differently. Without the filter, the camera no longer shows normal colors.

## Take the pictures

1. Place the board under the camera with the back of the chip facing up.
2. Switch on the infrared LED, then turn off the room lights.
3. Adjust the focus until the structure inside the chip becomes sharp. If the picture is too dark, use a longer exposure, up to several seconds.
4. Move the LED slowly around the chip. Detail only appears at certain angles, so this can take some patience.
5. Save a picture at each position that shows detail. Keep the camera, focus and board fixed between pictures.

[Lighting geometry](rig/lighting.md) explains why the angle matters.

## Compare your pictures with the design

CrossBar publishes a layout reference for its Daric chip. The chip on the Dabao board has the same silicon, so you can use the reference for both.

1. Download the [Daric layout reference](../gds/README.md) and unpack the ZIP file.
2. Open `combined.png` and compare the large blocks with your pictures. You may need to rotate or mirror your picture to line it up. You can also overlay the layout on your pictures with [IRIS Fusion](iris-methodology.md) on a Windows PC.

The comparison shows large structures only:

- **What you can check:** the position and size of large blocks, such as memory.
- **What you cannot check:** single transistors and logic gates, which are too small for this light. The reference covers two layers of the chip, and a match in one area does not prove that the whole chip is unchanged.

[Why the images look this way](why-images.md) and [Known limitations](limitations.md) give the details.

## Do you need the automated rig?

No. The manual setup is sufficient for checking a chip at home. The [automated rig](automated-rig.md) is a step up. Completing 200+ chip scans quickly requires automation, so we built a rig that positions the light for us.
