# PCB design prompt

The relay interface PCB was designed by Claude in KiCad. Below is the entire prompt, with a couple of corrections included. The fabrication files it produced are in [`gerbers/`](gerbers/).

## Prompt

I need a PCB design in Kicad that fits the following description. The board should be 120mm (in the x direction, left to right) by 80mm (in the y direction, up and down). The board should be about 1.5mm thick. We can define a coordinate system with the notation (x,y), where x and y are a grid of locations at the standard breadboard spacing of 2.54mm. Grid location (1,1) should be centered at 7.62mm from the left edge of the board, and 2.54mm up from the bottom of the board. In this way. The grid size of 42 coordinates (in x direction) and 30 coordinates (in y direction) should fit on the 120mm x 80mm board. There does not need to literally be a via or hole at each of these locations, they are just defining a coordinate system.

I will solder the components in the board. I give names to grid locations to facilitate naming the PCB connections. Every pin named below MUST have a through-hole, even if nothing is connected to that pin, because I will insert a pin header there and solder some of the connections.

Pin Name Grid Location

ARD_D1 26,2

ARD_D0 27,2

ARD_RST1 28,2

ARD_GND1 29,2

ARD_D2 30,2

ARD_D3 31,2

ARD_D4 32,2

ARD_D5 33,2

ARD_D6 34,2

ARD_D7 35,2

ARD_D8 36,2

ARD_D9 37,2

ARD_D10 38,2

ARD_D11 39,2

ARD_D12 40,2

ARD_VIN 26,8

ARD_GND2 27,8

ARD_RST2 28,8

ARD_5V 29,8

ARD_A7 30,8

ARD_A6 31,8

ARD_A5 32,8

ARD_A4 33,8

ARD_A3 34,8

ARD_A2 35,8

ARD_A1 36,8

ARD_A0 37,8

ARD_AREF 38,8

ARD_3V3 39,8

ARD_D13 40,8

REL1_DC+ 21,4

REL1_DC- 21,6

REL1_IN 21,8

REL1_NC 6,4

REL1_COM 6,6

REL1_NO 6,8

REL2_DC+ 21,14

REL2_DC- 21,16

REL2_IN 21,18

REL2_NC 6,14

REL2_COM 6,16

REL2_NO 6,18

CH5_SIG 2,9

CH5_PWR 2,10

CH5_GND 2,11

CH6_SIG 2,12

CH6_PWR 2,13

CH6_GND 2,14

CH7_NC 2,15

CH7_TOP 2,16

CH7_BOT 2,17

CH8_NC 2,18

CH8_TOP 2,19

CH8_BOT 2,20

CH4_SIG 5,25

CH4_PWR 6,25

CH4_GND 7,25

CH3_NC 8,25

CH3_TOP 9,25

CH3_BOT 10,25

CH2_NC 11,25

CH2_TOP 12,25

CH2_BOT 13,25

R1A_1 22,24

R1A_2 23,24

R1A_3 24,24

R1A_4 25,24

R1A_5 26,24

R1A_6 27,24

R1A_7 29,24

R1A_8 29,24

R1A_9 30,24

R1A_10 31,24

R1B_1 22,25

R1B_2 23,25

R1B_3 24,25

R1B_4 25,25

R1B_5 26,25

R1B_6 27,25

R1B_7 28,25

R1B_8 29,25

R1B_9 30,25

R1B_10 31,25

R2A_1 22,29

R2A_2 23,29

R2A_3 24,29

R2A_4 25,29

R2A_5 26,29

R2A_6 27,29

R2A_7 28,29

R2A_8 29,29

R2A_9 30,29

R2A_10 31,29

R2B_1 22,30

R2B_2 23,30

R2B_3 24,30

R2B_4 25,30

R2B_5 26,30

R2B_6 27,30

R2B_7 29,30

R2B_8 29,30

R2B_9 30,30

R2B_10 31,30

CH9_NC 16,26

CH9_TOP 17,26

CH9_BOT 18,26

PS_PWR 30,19

PS_NC 30,18

PS_GND 30,17

PL_PWR 32,19

PL_NC 32,18

PL_GND 32,17

Here are the lower power signals (logic signals to/from the Arduino board, so about 30-40ma maximum)

CH2_TOP ARD_D2

CH2_BOT ARD_GND2

CH3_TOP ARD_D3

CH3_BOT ARD_GND2

CH4_SIG ARD_D4

CH5_SIG ARD_D5

CH6_SIG ARD_D6

ARD_5V REL1_DC+

ARD_GND2 REL1_DC-

ARD_D7 REL1_IN

ARD_5V REL2_DC+

ARD_GND2 REL2_DC-

ARD_D8 REL2_IN

CH9_TOP ARD_D9

CH9_BOT ARD_GND2

Here are the higher current connections that should be able to carry up to 1A.

CH4_PWR PS_PWR

CH4_GND PS_GND

CH5_PWR PS_PWR

CH5_GND PS_GND

CH6_PWR PS_PWR

CH6_GND PS_GND

REL1_NO PL_PWR

REL1_COM CH7_TOP

CH7_BOT R1A_1

R1A_10 PL_GND

REL2_NO PL_PWR

REL2_COM CH8_TOP

CH8_BOT R2A_1

R2A_10 PL_GND

R1A_1 R1B_1

R1A_5 R1A_6

R1B_5 R1B_6

R1A_10 R1B_10

R2A_1 R2B_1

R2A_5 R2A_6

R2B_5 R2B_6

R2A_10 R2B_10

The following grounds can all be connected and form a strong ground plane:

ARD_GND1

ARD_GND2

PS_GND

PL_GND

OK this looks good. I just realized that the headers I have for CH2-CH8 actually have two rows of pins, even though I plan to use only one row. So I need unconnected through-holes at the following locations:

5-13, 26

And

1, 9-20

OK, I also need some holes just to mount the PCB. They do not need to be connected to anything, and are not at grid locations. They are centered at a point 3mm from each edge at each of the four corners, and the diameter is 2.8mm.

I just noticed that the two relays have many other pins protruding from their bottom, just just the 6 pins I defined. For the reason, I already will have to use a header and plug the relay into the header. Therefore the bottom of the relay will not be touching the top of the PCB at all, it will be offset by the size of the header. So clearance around the vias is not a problem. However, this introduces a different problem. The most common headers are 6-pin headers. So I need extra through-holes at the positions listed below to accommodate a 6-pin header. I will then plug the relay leads into every other pin of the header. That fits, there is no interference from other pins that would prevent the relay from seating in a header (I know this because I have a wire wrap board already that uses the relays plugged into 6-pin headers like this, and they fit fine).

Extra through hole positions to accommodate headers under the relays:

6,3

6,5

6,7

6,13

6,15

6,17

And 6 more at the same positions in row x=21.

## Power bypass caps. 

After some discussion Claude also added these:

I've added holes for two capacitors and re-routed the board. KiCad's design-rule check still finds 0 violations and 0 unconnected pads. My check against your pin table, now 151 header holes, still matches on every position and connection.

**The capacitors**

|                | **Servo-supply capacitor**                                                  | **Arduino 5V capacitor**                                                                            |
|----------------|-----------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------|
| Purpose        | The one I recommended: stops servo start-up surges from disturbing the Nano | An extra I added: steadies the Nano's 5V when the relays click, since their coils run from that pin |
| Holes          | (1,23) +, (2,23) and (3,23) −                                               | (29,11) +, (28,11) and (27,11) −                                                                    |
| Connected to   | PS_PWR / ground                                                             | Nano 5V / ground                                                                                    |
| Suggested part | 470–1000 µF electrolytic, rated 10 V or more                                | 10–100 µF                                                                                           |
| Board label    | SERVO CAP                                                                   | 5V CAP                                                                                              |

- **Lead spacing:** each capacitor has a + hole and two − holes. Use the near − hole for a 2.5 mm lead pitch or the far one for 5 mm. That covers most radial electrolytics.

- **Polarity:** + is marked on the silkscreen. The square pad is also +, so match the capacitor's stripe (−) to a round hole.

- **Placement:** the servo capacitor's 10 mm body fits beside the servo headers. I moved the 5V capacitor one row above where I first put it so its body clears the edge of the Nano.
