---
description: Why IRIS images of a 22 nm chip mostly show copper wiring density, and what that means for analysis.
---

# Why the images look this way

IRIS images of a 22 nm chip correlate strongly with the copper wiring layers (M1 and M2) and show very little of the transistors. Two effects explain it: what reflects infrared, and what is big enough to resolve.

## IRIS looks up through the stack from below

The light enters through the thinned back of the silicon, which is nearly transparent above about 1.1 µm. It passes the transistor layers first:

1. **OD:** silicon islands separated by oxide (STI) trenches, where sources, drains and channels are
2. **Gates:** in this high-k metal-gate process, the "poly" layer is mostly a thin metal gate
3. **Contacts:** tungsten plugs connecting M1 down to OD and the gates
4. **M1, vias, M2:** copper wiring and power rails

Everything from OD to M2 spans only a few hundred nanometres, which is inside the optics' depth of focus. So all of these layers are imaged on top of each other.

## Copper reflects far more than anything else

Fraction of infrared light (about 1.1 µm) reflected where silicon meets each material:

| Material | Where | Reflected |
|---|---|---|
| Copper | M1, M2, vias | about 92% |
| Tungsten | Contacts | about 27% |
| Silicon oxide | STI trenches, dielectric | about 18% |
| Silicon nitride | Spacers, etch stops | about 8% |
| Doped silicon (OD) | Inside silicon | almost nothing: there's no material boundary |

Tungsten looks fairly shiny in air, but seen from inside silicon, with its high refractive index, much of that mirror effect disappears. Wherever copper sits above a front-end feature, the copper's reflection swamps it.

## Front-end features are too small to resolve

A microscope can't separate features much smaller than about half the wavelength divided by the numerical aperture: roughly 1 µm here with an ordinary objective, perhaps 0.3 µm with a solid-immersion lens. Representative sizes for a 22 nm-class process:

| Feature | Size |
|---|---|
| Gate length | about 30 nm |
| Contact | about 40 nm |
| Minimum OD width | about 50–100 nm |
| Minimum M1/M2 pitch | about 90 nm |
| Power rails, wide routes | about 1–5 µm |

These are public figures for the process class, not values from the design rules of our chip. Gates, contacts and minimum-width OD are 10 to 30 times below the limit, so they blur into a uniform grey. Even minimum-pitch wiring is below it.

## What shows up

A feature shows up clearly only if it is both reflective (copper) and larger than the optical limit:

| | Below the resolution limit | Above it |
|---|---|---|
| **High reflectance (copper)** | Minimum-pitch M1/M2 wiring: seen as local metal density, not individual lines | Power rails, wide routes, metal fill: imaged directly. This is the strong correlation in our images. |
| **Low reflectance (tungsten, oxide, silicon)** | Gates, contacts, minimum-width OD: lost | Large silicon areas such as IO transistors, well taps and guard rings: visible only where no metal is above them |

## What this means for analysis

1. **Compare against a modelled image, not raw polygons.** IRIS Fusion's GDS overlay compares against prepared layer masks; the [method page](iris-methodology.md) describes how. For a closer model, render each layout layer by its reflectance (copper high, tungsten and oxide low), blur it to the optics' resolution, and add them up. Compare the IRIS image with that.
2. **Look for the front end where metal is sparse:** under pads, in keep-out zones, analog and IO blocks, and guard rings.
3. **Be clear about what IRIS proves.** At this node it is essentially a metal-density inspection. That is still valuable, because most practical tampering has to touch wiring, but it isn't transistor-level verification.

??? note "Where the numbers come from"
    Reflectances are normal-incidence Fresnel values, R = |(n<sub>Si</sub> − ñ)/(n<sub>Si</sub> + ñ)|², with silicon as the incident medium (n = 3.542 at 1.1 µm). Optical constants are from the refractiveindex.info database, interpolated at 1.1 µm. Copper is consistent across five datasets (88–98%). Three optical measurements of tungsten agree on 26–27%; one dataset derived from electron energy-loss data gives a much higher value and was not used. The model is a single flat interface, while real structures are thin, layered and narrow, so treat these as relative brightness, not absolute predictions.
