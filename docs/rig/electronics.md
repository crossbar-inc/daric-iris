# Electronics and power

## Relay interface PCB

The control box holds a 120 × 80 mm two-layer PCB carrying the Arduino Nano, two relays for the LEDs, headers for the servos, limit switches and start button, and resistor headers for setting the LED current.

![Inside the control box: the two relays at the top, the Arduino Nano at the bottom left, and the LED resistors on the right](../img/control-box-pcb.jpg)

- **Fabrication files:** [`hardware/pcb/gerbers/`](https://github.com/crossbar-inc/daric-iris/tree/main/hardware/pcb/gerbers). Send them to any PCB fab.
- **How it was designed:** Claude designed the board in KiCad from a written description. The full prompt, with the pin map and every connection, is in [`hardware/pcb/design-prompt.md`](https://github.com/crossbar-inc/daric-iris/blob/main/hardware/pcb/design-prompt.md).
- **Relays:** they have more pins underneath than the six that are used, so they plug into 6-pin headers rather than sitting on the board, using every other pin.
- **Capacitors:** two optional positions, marked SERVO CAP (470–1000 µF, 10 V or more, against servo start-up surges) and 5V CAP (10–100 µF, steadies the Nano's 5 V when the relays click). Square pad is +.
- **Mounting:** 2.8 mm holes, 3 mm in from each corner.

## Control box assembly

1. Fit the two female banana plugs into the box bottom, and attach a servo connector to each. These leads run around the PCB and plug into headers on top of it.
2. Insert the PCB.
3. Fit the middle section of the box, which holds the PCB in place.
4. Add the 7 servo extension cables, with the TPU strain reliefs on the box edges.
5. Fit the momentary "Start" switch to the lid and plug it into its header.
6. Screw the lid onto the middle section.

![The finished control box: the lid with the start button, and servo cables leaving through the strain reliefs](../img/control-box-lid.jpg)

## LEDs

We mostly used **1050 nm LEDs in a PLCC2 package** (3.5 mm × 2.8 mm). Bunnie had some custom LEDs made by a company called CityLights and sent us some. He is putting them up on Digikey under his vendor name, Baochip.

<!-- TODO: link the Baochip / Digikey listing and datasheet when available -->

We didn't know the exact maximum current. We drove them at about 120 mA for the length of each image capture and never had a failure.

### Resistor values

The PCB has two relays for two LEDs, plus a block of headers for plugging in resistors in a 2S/2P arrangement, so you can try different currents. We ended up using one branch with two resistors in series, 22 Ω + 10 Ω. The LED's forward drop was about 1.1 V, so on a 5 V supply:

> (5 V − 1.1 V) / 32 Ω ≈ 122 mA

### 3 W LEDs

Much more powerful 1050 nm LEDs are available on Amazon and elsewhere ([example](https://everymarket.com/products/ledguhon-5pcs-1050nm-ir-3w-high-power-led-chip-infrared-emitting-illuminator-with-aluminum-plate-20mm-star-pcb-base-heat-sink-for-cctv-camera-monitor-ir-1050-1055nmdc-14-18v1500ma42mil-chip)). There are various vendors, but they all have a 20 mm heat-sink plate. That base is large and blocks the lens at high angles. We cut half the heat sink off some of them, but the small LEDs were working well, so we stopped there. We only used the 3 W LEDs in the handheld flashlight. They might be worth more investigation. `Arm3W_half_*mm` is an arm designed for a 3 W LED with half its heat sink removed.

## Power supplies

The Arduino Nano can't sink much current, so the LEDs and servos are powered from the Wanptek bench supplies, not the Arduino.

- **LEDs:** switched by relays, which keep power and control separate.
- **Servos:** power and signal are already on separate wires. The supply powers them and the Arduino drives only the signal.

The servos need 5 V. The CR servo requires it, and L1/L2 tolerate more but work fine at 5 V. The LEDs are better on a lower voltage: 5 V works, but wastes a lot of power in the resistors.

At the show we ran both from 5 V so we could use a single supply. The design keeps the two supplies separate, though, so you can run different voltages and see each current on its own supply.

## Servo extensions

Everything connects with 3-lead servo extension cables. Only the three servo signal runs use all three wires; other runs use two.
