# Lighting geometry

Features inside the chip only light up when the light arrives from very specific angles. With a handheld light, as in the [manual setup](../manual-setup.md), finding those angles takes patience: you can spend a long time moving the light around before you see anything. The automated rig solves this by moving LEDs through a preset sequence of positions that are known to show detail.

## Why not copy the Jubilee light source?

The light source on Bunnie's Jubilee platform is [mounted around the lens](https://www.bunniestudios.com/blog/2024/designing-the-light-source-for-iris/), so it moves with the platform's X/Y motion. Positioning means hitting a limit switch and counting steps from there.

We only take single images with a stationary camera, so we tried what seemed a simpler method. Whether it really was simpler, or better, is open to debate. This page describes what we built.

## Coordinates

We use the usual spherical coordinates ([Wikipedia](https://en.wikipedia.org/wiki/Spherical_coordinate_system) has a good diagram):

![Spherical coordinates: the chip lies in the x-y plane, θ is measured from the vertical z axis, φ around the x-y plane](../img/lighting-coordinates.svg){ width="420" }

- The chip lies in the **x-y plane**, and the camera pillar stand runs along the vertical **z** axis.
- A geared plate rotates in the x-y plane around the chip and sets the angle **φ**.
- The LEDs sit on arms mounted to servo motors. Each servo sets the angle **θ**. Servos move to an absolute position, so they don't need a limit switch.

## Why two servos instead of one

A single servo and arm could in principle put the LED anywhere on a half-dome above the chip. We used two, for these reasons:

1. Most servos don't manage a full 180° sweep.
2. A single servo would have to cross θ = 0, which gets in the way of the lens, or hits it if the arm is longer than the working distance.
3. Cables from the LEDs and servos on the rotating plate are awkward and catch on things. With two servos the plate only needs to turn 180°, not 360°, which makes cable management much simpler.
4. The limit switches for the plate take up space. With 360° rotation, they would leave an unreachable slice of the half-dome. With only 180° needed, the plate can actually turn a little more than 180°, so coverage overlaps instead of leaving a gap.
5. Hitting a limit switch and then rotating all the way round to the other side would be slow in a live demo.

## The three servos

| Name | Type | Sets | How it is positioned |
|---|---|---|---|
| **CR** | Continuous-rotation servo (MG90D), geared down in two stages | φ, by turning the BigGear plate | Drives to a limit switch, then turns back for a fixed time |
| **L1, L2** | Position servos (Hitec D89MW) | θ for each LED arm | Absolute position from the PWM signal; no limit switch |

!!! tip "Use a stepper for φ"
    Timing the CR servo is imprecise; see [Lessons](../lessons.md). If you modify the design, use a stepper motor to rotate the plate.
