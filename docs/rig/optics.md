# Optics

Before building anything, it helps to understand the optical chain and decide what you want from it. We started out thinking simply: the wavelength is 1050 nm, so we should aim for a resolution around that size. In practice, a few basic trade-offs make that practical or impractical depending on your other goals.

This page doesn't try to teach optics. It covers the trade-offs and definitions that shaped our design.

## Trade-offs to keep in mind

**1. Resolution is not magnification.** You can make an image as big as you like and it will still be blurry unless resolution improves. Magnification matters for mapping the chip onto the sensor, planning how many images it takes to cover the chip, and pixel quantization. For almost everything else, resolution is what matters.

**2. Diffraction limits resolution.** The Rayleigh limit is about

> *d* = 0.61 λ / NA

where

- NA = numerical aperture = *n* sin θ
- θ is the half-aperture angle (see the figure below)
- *n* is the refractive index of the medium; here that's air, close enough to 1

![Geometry of the lens, working distance WD, half-aperture θ, LED and chip](../img/optics-geometry.svg){ width="420" }

**3. IRIS is sensitive to the direction the light comes from.** Only specific angles light up features inside the chip. In the figure, the bigger θ is, the less room there is to put LEDs off to the side of the lens. Co-axial illumination through the lens is possible, and not always very complex or expensive, but it has side effects and adds complexity.

**4. Working distance trades against access.** WD in the figure is the working distance. Moving the lens closer to the chip increases θ, which helps resolution, but it limits access and makes changing samples slow. With a larger WD you can only keep θ the same by using a bigger lens, and that lens has to be very accurate across its whole area, which is expensive.

**5. Better resolution usually means less depth of field.** We wanted to drop a board into a jig, run an inspection and move on. That would be a burden if every chip had to be very flat, very consistent from unit to unit, or individually tuned. So we chose a setup where depth of field isn't a problem. For comparison, Bunnie built a [piezo-electric Z stage](https://www.bunniestudios.com/blog/2024/a-kinematically-coupled-nanometer-resolution-piezo-focus-stage/) for sub-micron focus, because even one step of a Z stepper motor is far more than the depth of field of a high-NA setup. For our automated rig we wanted to avoid that complexity.

**6. Match the image to the sensor.** Know the sensor's physical size and pixel count, think about quantization, and use the whole sensor.

## Microscope rig vs automated rig

Because of these trade-offs, a microscope rig is quite different from the automated rig, which fits in a bag.

The most accurate microscope rig has:

- an expensive high-NA objective lens
- a 3D-printer-style chassis to position the lens accurately in X and Y, and to step across the chip capturing it in sections
- a Z adjustment finer than one step of a typical Z stepper motor, such as a piezo stage
- a light source fixed to the lens so it moves with it, as in Bunnie's [light-source design](https://www.bunniestudios.com/blog/2024/designing-the-light-source-for-iris/), or co-axial illumination
- a way to stitch many images into one picture of the whole chip

For the automated rig we prioritized instead:

- placing a board in the jig, inspecting it and swapping in the next one easily
- imaging the whole chip at once, so there is no slow stitching step
- a large working distance, so we could experiment freely with lighting angles and swap boards quickly
- a large depth of field, so focus and Z height don't need adjusting for every new board
- portability (the Jubilee platform is large and heavy)

## Optical components

### Automated rig

| Part | Component |
|---|---|
| Pillar stand | AmScope TS110L pillar stand (32 mm) |
| Focus block | AmScope FR-A6-V331 stereo microscope focusing block (76 mm collar / 32 mm tube) |
| Adapter | AmScope AD-SZ76 (76 mm collar to 50 mm, for the lens) |
| Lens | Omax M5745TD-C075-3PL |
| Camera | Touptek E3ISPM08300KPE (same as the microscope rig) |
| Filter | MidOpt LP850-25.4 longpass |

### Microscope rig (Jubilee, from bunnie/iris-hw)

These are the components in `image_tool.step` in [bunnie/iris-hw](https://github.com/bunnie/iris-hw), listed in physical order from sample to camera. The number in brackets is where each one appears in the STEP file.

1. (8) MY20X-824 objective lens
2. (7) SM1A27 coupler
3. (6) FGL830M filter
4. (4) SM1M30 tube
5. (3) SM1A2 coupler
6. (1) TTL200-B tube lens
7. (2) SM1A2 coupler
8. (9) SM1M30 tube
9. (12) SM1L10 tube
10. (5) SM1V10 adjustable-length tube, for focus
11. (10) SM1A39 coupler to camera
12. (11) Touptek E3ISPM08300KPE-IP108300E (2022) camera

We are building a Jubilee rig with this optical chain now. It is separate from our automated rig.

## Camera, filters and C-mount

Most cameras have an IR-cut filter that blocks infrared and passes visible light, so the image matches what we see. IRIS needs the opposite: block visible light, which is mostly reflection off the silicon surface, and pass the infrared that goes through the silicon. So you remove the IR-cut filter. We also fitted a **longpass** filter, which passes longer wavelengths. It is optional: you can turn off the lights instead.

On the Touptek camera, the threaded lens mount is held on by four hex bolts. The IR-cut filter sits between this plate and the camera body, so it is easy to remove. It's the pink-looking filter behind the lens mount. The MidOpt longpass then threads into the lens mount. The mount is long enough for both the longpass and the Omax lens threads, so the filter doesn't push the lens any further from the sensor than it would otherwise be.

<!-- TODO: add our own photo of the camera with the lens mount removed, showing the IR-cut filter -->

!!! warning "Don't drop the filter into the camera"
    With the IR-cut filter removed, there is nothing between the lens mount and the sensor except a clear protective cover. You can thread the longpass filter too far, until it falls into the camera body. Nothing locks it in place either, so take it out before transporting the camera, or vibration can shake it loose.

The camera is **C-mount**. That uses the same thread as CS-mount (25.4 mm diameter, 32 threads per inch) but a longer flange focal distance.
