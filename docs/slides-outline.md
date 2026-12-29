---
description: Outline of the IRIS talk CrossBar gave at Devcon 8, November 2026.
---

# Devcon 8 slides: outline

Outline of `20261105_IRIS_long`, the IRIS talk given at Devcon 8 in November 2026. The full slides are attached as a PDF to the [repository's releases](https://github.com/crossbar-inc/daric-iris/releases).

## 1. The problem: open-source chips you can't build yourself

- Open-source software can be rebuilt from source. A chip can't: even with the sources published, a customer has no way to tie them to the physical chip in their hand.
- Delayering and electron microscopy can mostly reverse-engineer a chip, but they are expensive and destroy it.

## 2. IRIS

- **IRIS** = infrared, in-situ inspection. Infrared is cheap to produce with LEDs, and in-situ means non-destructive, done by the end user with the chip mounted in the finished product.
- **Why it works:** silicon, with a 1.1 eV bandgap, becomes transparent at around 1000 nm. A thinned chip is 0.1–1 mm thick, which needs light at about 980–1060 nm. The rig uses a 1050 nm LED.
- **Wafer-level packaging:** many consumer chips are mounted upside down with the silicon facing up, so the light reaches the circuit through the back of the die.
- **Capturing:** a standard CMOS camera with its IR filter removed records the reflections. The wavelength is larger than a whole logic gate in a 22 nm process (about 0.3 × 0.8 µm), but sweeping the light source brings out finer detail.
- **Comparing:** what shows up depends strongly on the exact light position, and that dependence is characteristic of the design. Images from known positions can be compared with a reference layout or reference images.
- Daric (22 nm, WLCSP package, with ReRAM) extends IRIS to this node.

## 3. Trust models

- In software, anyone can repeat the whole build. In chips, everything is closed, and even open sources don't prove a match to the part in hand.
- **Trust the vendor:** the vendor publishes a reference image and the user compares against it with IRIS. CrossBar has done this, alongside published RTL. It is a big step, but not trustless: the user can't check how the image was made from the sources.
- **Open everything to GDS II:** this would reveal foundry specifications worth billions, and open tooling isn't mature enough for production.
- **Pseudo-GDS "quilt":** use the standard high-volume flow, and extract enough from the netlist to formally tie the reference image to the source RTL. Promising, and under active work with collaborators.
- **Research directions:** checkable equivalence witnesses (SAT/DRAT) from mature EDA tools, and photogrammetry-style use of many light positions to raise resolution.
- An open, redacted netlist would also allow simulating physical attacks on specific gates.

## 4. FAQ

- **Can IRIS detect a single changed gate?** No, not at 22 nm. It can catch simple attacks, such as substituting a chip with more memory to hide malicious code.
- **Fault injection:** the light could affect detectors, so a user can overmold the chip with black epoxy after inspecting it. Ambient light is far too weak to inject faults; that takes a focused laser.

## 5. Limitations of this setup

- A simple macro zoom lens images the whole die (about 4 × 4 mm) onto a roughly 4K × 2K sensor: only about one pixel per 2 µm.
- Getting near the wavelength (about 1 µm) needs an objective-lens microscope on precise X/Y positioning, with a piezo Z stage, because the depth of field is smaller than one stepper step.
- IRIS can't see gate-level changes. Combined with scan-chain tests (which prove a function is present), it can show that no other large function is.

## 6. Why the images look the way they do

Covered in [Why the images look this way](why-images.md).

## 7. References

Listed in [References](references.md).
