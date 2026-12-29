# 3D-printed parts

These are the printed parts for the [automated rig](../automated-rig.md). The main assembly, which we call the LED controller, holds a Dabao board in a consistent position and moves LEDs around it to preset positions. This page lists every printed part. The same list is in [`bom/printed-parts.csv`](https://github.com/crossbar-inc/daric-iris/blob/main/hardware/bom/printed-parts.csv).

!!! note "Use these files as a starting point"
    We do not recommend printing these exact parts. If you build a rig, adapt the design and use a stepper motor to turn the plate. [Lessons](../lessons.md) explains why.

## Print settings

Unless noted otherwise, parts were printed on various printers with a **0.4 mm nozzle** and **0.2 mm layer height**.

- **Material:** mostly Bambu "PLA+ Tough". Arms that sit next to hot LEDs are ABS. Strain reliefs are TPU, printed with a 0.6 mm nozzle.
- **"High strength"** means high infill, extra walls (3–4) and extra top and bottom layers.
- **"Solid"** means 100% infill, or enough walls and layers to get the same result.

The files are in [`stl/led-controller/`](https://github.com/crossbar-inc/daric-iris/tree/main/hardware/printed-parts/led-controller) and [`stl/flashlight/`](https://github.com/crossbar-inc/daric-iris/tree/main/hardware/printed-parts/flashlight). The arms come in four lengths.

## LED controller

![The baseplate from above: CR servo and gears on the left, the lazy Susan bearing on the right](../img/baseplate-top-bearing.jpg)

![BigGear with the LED arms and the wire harness](../img/biggear-arms-harness.jpg)

| File | Purpose | Print notes |
|---|---|---|
| `Arm_v8_40mm.stl`, `_45mm`, `_50mm`, `_56mm` | Holds a 3528 LED. There's room for two; we used only the inner one, nearest the lens. The structure on the back anchors the LED wires. LEDs and their wires can move between arms without re-soldering. Comes in several lengths. Bolts onto the Hitec servo arm through two holes, which need drilling out to 2 mm. | ABS (heat); high infill; supports |
| `Arm3W_half_40.stl`, `_45`, `_50`, `_56` | Holds a 3 W LED with half its heat sink sawn off | ABS (heat); high infill; supports |
| `AxleHolderV3.stl` | Holds the middle gear axle; the limit switches mount on top | PLA+, high strength |
| `BackServoHolder.stl` | Rear mount for the CR servo | PLA+, high strength |
| `BasePlate_V7tabs.stl` | Screws to the Table and holds most other parts in place | PLA+, high strength |
| `Biggear_v4.stl` | The largest gear; carries the L1/L2 servos and arms | PLA+, high strength |
| `Bonker.stl` | Hits the limit switch. You need two, one mirrored. | PLA+, solid |
| `BoxBottom_v3.stl` | Control box bottom, with room for the PCB and banana-plug inputs | PLA+, high strength |
| `BoxLid_onebody.stl` | Control box lid with raised lettering and the Devcon 8 logo. Change filament colour for the last few layers to make the letters stand out. | PLA+, high strength |
| `BoxMiddle_V5.stl` | Middle section of the control box | PLA+, high strength |
| `FrontServoHolder.stl` | Front bracket for the CR servo; larger, to make room for the gear | PLA+, high strength |
| `Jiglogo_v2.3mf` | Jig in the centre of the machine that positions the Dabao board | PLA+ |
| `Jiglogo_v2_Bambufile.3mf` | Bambu Studio file of the jig, with each letter and logo part as a separate body for colour printing | PLA+ |
| `MiddleGear_V2.stl` | Gear between BigGear and ServoGear | PLA+, high strength |
| `Roller.stl` | Simple cylinder the servo cable sleeve rolls on, keeping it off the edge of BigGear | PLA+ |
| `ServoGearv2_4p4_2p8.stl` | Gear on the CR servo. It has the right tooth count and fits well, but the servo splines are tiny and don't grip plastic well, so **add a dot of epoxy**. | PLA+, solid |
| `Table.stl` | Holds the baseplate up off the bench, leaving room for the microscope pillar stand | PLA+ |
| `Table_foot.stl` | Supports the Table. Print two. | PLA+ |
| `TPU_9wide_v3.stl`, `TPU_12wide_v3.stl` | Strain reliefs on the edges of the control box bottom and middle, so the servo extensions are pinched by TPU instead of hard plastic. Two of each: one 9 wires wide (3 servo cables), one 12 wires wide (4 servo cables). | TPU, 0.6 mm nozzle, solid |
| `WH1_v3.stl` | Wire harness that bolts to BigGear beside the servo, holding servo and LED wires in a consistent position | PLA+, solid |
| `WH2post_V3.stl` | Wire harness post that bolts to the side of BigGear nearest the control box | PLA+, high strength |
| `WH2ring_v6.stl` | Wire harness ring that rotates on the post, holding all servo and LED wires in place while allowing rotation | PLA+, high strength |
| `WireCover.stl` | Cosmetic cover for the back of the machine | PLA+ |

## Optional: handheld IR flashlight

A separate folder holds parts for a handheld 1050 nm flashlight.

![The flashlight: LED holder in the body, and the battery box with its momentary button](../img/flashlight-assembled.jpg)
 We used it to help with initial positioning of the chip and camera.

It holds the 3 W LEDs with 20 mm heat sinks (see [Electronics → LEDs](electronics.md#leds)). We drove them at about 400 mA. That's much brighter than the LED controller, but still modest for these LEDs, so heat wasn't a problem. The box takes two D cells (3 V), with the resistors inside. The LED sits in a separate cylinder, connected to the box with a servo cable. Knots tied in the servo cable inside the battery box and the flashlight body act as strain relief.

We used a momentary switch so it couldn't be left on by accident and drain the batteries. In practice, that made it much less convenient to use.

| File | Purpose | Print notes |
|---|---|---|
| `Flashlight_Back_v2.stl` | Main cylindrical body | PLA+ |
| `Flashlight_Box.3mf` | Battery box | PLA+ |
| `Flashlight_front_v3_short.stl` | Screws onto the front; shorter, for a wider beam | PLA+ |
| `Flashlight_Front_v2_long.stl` | Screws onto the front; longer, for a narrower beam | PLA+ |
| `Flashlight_LEDholder_v3.stl` | Holds the LED; fits a slot in `Flashlight_back*` | ABS, 100% infill |
| `FlashlightBoxLid.stl` | Battery box lid; fix with #2 socket-cap servo screws | PLA+ |

A 2 × D battery holder fits inside the box, for example [this one](https://www.amazon.com/dp/B0D76M9WFG).
