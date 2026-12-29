# Hardware and fasteners

Besides the [printed parts](printed-parts.md) and the [optics](optics.md#optical-components), the rig uses the parts below. The same list is in [`bom/hardware.csv`](https://github.com/crossbar-inc/daric-iris/blob/main/hardware/bom/hardware.csv), and the fasteners are in [`bom/fasteners.csv`](https://github.com/crossbar-inc/daric-iris/blob/main/hardware/bom/fasteners.csv).

!!! note "Links change"
    These are the exact listings we bought from. Marketplace listings change, and the same listing can arrive with different dimensions (see the lazy Susan below). Treat them as examples.

!!! note "These are the parts we used"
    Most cameras can work, but our capture program needs a camera that uses the ToupTek SDK. We used the same model as in Bunnie's microscope rig. It costs more than you need to spend. To check a chip at low cost, use the [manual setup](../manual-setup.md).

## Parts

| Part | What we used | Notes |
|---|---|---|
| Middle gear axle | 2 mm carbon-fibre rod, cut to length | Washers under the middle gear set its height |
| Turntable for BigGear | [Lazy Susan bearing](https://www.amazon.com/dp/B0BTBSXFS3) | The same listing can arrive with different-sized plastic feet, which means altering the baseplate and BigGear |
| CR servo (φ) | [MG90D, 360° continuous-rotation version](https://www.amazon.com/dp/B0DFMHLNYN) | Cheap, but one lasted the whole build and the show with no problems |
| L1, L2 servos (θ) | Hitec D89MW | More torque than needed; we already had them |
| Power supplies | [Wanptek 0–30 V, 0–5 A bench supplies](https://www.amazon.com/dp/B0CN98WN1Y) | Two: one for LEDs, one for servos; see [Electronics](electronics.md#power-supplies) |
| Controller | Arduino Nano | |
| Limit switches | [HiLetgo KW12-3 micro limit switch (SPDT)](https://www.amazon.com/dp/B07X142VGC) | |
| Cable sleeving | [Alex Tech ½" and 1" sleeves](https://www.amazon.com/dp/B07FW388KV) | |
| Power connectors | 4 mm banana plugs: [1](https://www.amazon.com/dp/B0F94DTXM3), [2](https://www.amazon.com/dp/B0FMNC84V5) | |
| LED switching | [Aediko 5 V optocoupled relays](https://www.amazon.com/dp/B095YD3732) | |
| PCB headers | [2.54 mm headers, assorted](https://www.amazon.com/dp/B07CWSXY7P) | Right-angle double-row headers for the servo connectors; only the upper/outer row is wired, the other is just for mechanical support |
| Interconnect | 3-lead servo extension cables | Used for everything; some links use only 2 of the 3 wires |
| LEDs | 1050 nm, PLCC2 (3528) package | See [Electronics → LEDs](electronics.md#leds) |

## Fasteners

"CS" means countersunk head.

| Joint | Bolts / screws | Nuts | Notes |
|---|---|---|---|
| Servo mount | 4 × M3 × 12, CS | 4 × M3 nylon lock | M3 × 10 would also work. Drill BigGear. |
| Bonker (each) | 2 × M2 × 10, CS | 2 × M2 | Drill BigGear, not the Bonker |
| Wire guide (each) | 2 × M2 × 10, CS | 2 × M2 | Drill BigGear and the wire guide |
| Limit switch (each) | 2 × M2.5 × 12, CS | 2 × M2.5 | 12 mm only just fits. 1.5 mm hex key. |
| Arm | 2 × M2 × 8, button head | 2 × M2 | 1 mm hex key; 6 mm might also work. Drill the 1st and 3rd holes of the servo arm, then lightly drill the print. |
| Gear holder | 4 × M2.3 × 8 mm screws | – | #1 Phillips driver |
| Servo-to-servo mount | Screws supplied with the servo | – | The short side faces the servo |
| Servo mount to base | 4 × M2.3 × 8 mm screws | – | #1 Phillips driver |

All other holes (the Table, the control box and so on) are sized for **#2 socket-head servo screws**. We used Du-Bro screws in 5/16", 7/16" and 9/16" lengths.
