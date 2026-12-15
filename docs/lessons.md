# Lessons and next steps

## What we would change

**Replace the continuous-rotation servo with a stepper.** Servo PWM pulses usually arrive every 20 ms, so running the CR servo for a short time gives an uncertain number of pulses and the plate position isn't repeatable. A stepper motor would give proper control of φ.

**Get the PCB properly assembled.** We assembled the PCB by hand, with every part plugged into 2.54 mm headers. It should have been finished by the PCB assembly house. In particular, the relays don't fit the headers well and needed manual work to make solid connections.

**Fix the camera and jig in place.** Even light servo wires can move the rig. See [Setup and alignment](rig/setup.md).

**Glue the servo gear.** The CR servo's splines are too small to grip PLA; use a dot of epoxy.

**Lock down the longpass filter.** It isn't held in place once the IR-cut filter is removed. See [Optics → Camera, filters and C-mount](rig/optics.md#camera-filters-and-c-mount).

## Next steps


**Higher resolution on the Jubilee platform.** We have all the parts for a Jubilee system and the objective-lens optical chain, and assembly is in progress. For the reasons on the [Optics](rig/optics.md) page, it should produce much higher-resolution images.

**Map the whole half-dome.** We found some lighting angles that show detail, but we didn't search the whole space exhaustively. That isn't difficult, and we may publish it soon. Bunnie's [layout-to-image tool](https://github.com/bunnie/iris-layout/blob/main/gds_to_png.py) tries to compute the expected image from a GDS file from first principles, and that's an area where more progress is possible.

**Combine several light positions for better resolution.** It should be possible to use multiple light positions to improve resolution. This is probably better done on the Jubilee platform, since the fixed-camera rig already gives up a lot of resolution for other reasons. Bunnie Huang is also pushing forward on resolution.
