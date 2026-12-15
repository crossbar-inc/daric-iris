---
description: The Arduino sketch and the Python capture program that run the rig, and how they work together.
---

# Capture software

Two programs run the rig. A third, [IRIS Fusion](#analyze-with-iris-fusion), analyzes the results.

| Program | Runs on | Does |
|---|---|---|
| [`software/firmware/iris_capture/iris_capture.ino`](https://github.com/crossbar-inc/daric-iris/tree/main/software/firmware/iris_capture) | Arduino Nano | Moves the plate and LED arms, switches the LEDs, and asks for a picture at each position |
| [`software/capture/ir_capture.py`](https://github.com/crossbar-inc/daric-iris/tree/main/software/capture) | Windows PC | Live view from the camera; saves a raw capture whenever the Arduino asks |

They talk over the Arduino's USB serial port.

## Arduino sketch

Open `software/firmware/iris_capture/` in the Arduino IDE (board: Arduino Nano) and upload. It uses only the standard `Servo` library.

### Pins

| Pin | Connected to |
|---|---|
| D2 | Counter-clockwise limit switch (interrupt; normally open, internal pull-up) |
| D3 | Clockwise limit switch (interrupt; normally open, internal pull-up) |
| D4 | Continuous-rotation (CR) servo: rotating plate |
| D5 | L1 servo: upper LED arm |
| D6 | L2 servo: lower LED arm |
| D7 | Upper LED relay (active low) |
| D8 | Lower LED relay (active low) |
| D9 | Start switch (normally open, internal pull-up) |

All three servos are attached with a 900–2100 µs pulse range.

### What a run does

1. At power-up the arms park at 90, where each arm should point about 45° up from the plate. This is the moment to fit the servo arms at that angle. The sketch then waits for the PC to answer (see the protocol below).
2. Pressing **D9** starts a run. The plate spins clockwise to the limit switch, then counter-clockwise for `CRDelay1` (2400 ms) to the first position.
3. A dark frame is taken with both LEDs off.
4. At each of `CRindexmax` plate positions:
    - the upper LED turns on and L1 steps from `L1min` in `L1step` increments, `L1indexmax` times, with a picture at each;
    - then the lower LED turns on and L2 does the same with its own values;
    - then the plate turns another `CRDelay2` ms.
5. LEDs off, arms parked, and the sketch waits for D9 again.

### Settings

Change these at the top of the sketch. The values below are the ones in this repo; they were changed between runs, so the dataset's file names are the record of what each run used.

| Setting | Value | Meaning |
|---|---|---|
| `CRindexmax` | 2 | Number of plate positions |
| `CRDelay1` | 2400 ms | Spin time from the limit switch to the first position |
| `CRDelay2` | 200 ms | Spin time between plate positions |
| `L1min`, `L1step`, `L1indexmax` | 100, 10, 3 | Upper arm: first value, step, number of steps |
| `L2min`, `L2step`, `L2indexmax` | 126, 4, 4 | Lower arm: first value, step, number of steps |
| `SETTLE_FIRST_MS`, `SETTLE_MS` | 600, 300 ms | Wait for the arm to settle before each picture |
| `USE_CAMERA` | `true` | `false` runs the motion without the PC |
| `TAKE_DARK_FRAME` | `true` | One dark frame at the start of each run |

Arm values are what the sketch passes to `Servo.write()`, not angles in degrees. A larger value lifts the arm further from the plate. See [Dataset](../dataset.md) for how they map to pulse widths.

### Serial protocol

115200 baud, one command per line:

| Arduino sends | PC replies | Meaning |
|---|---|---|
| `HELLO` (repeated) | `READY` | Handshake; the sketch won't start until it gets this |
| `RUN` | `OK RUN` or `ERR RUN` | Start a new run folder |
| `CAP <tag>` | `OK <tag>` or `ERR <tag>` | Take one picture labelled `<tag>`. The sketch retries once on failure. |

## Capture program

### Setup (one time)

```sh
cd software/capture
py -m pip install -r requirements.txt
```

Copy `miicam.py` and `miicam.dll` (64-bit) into the `software/capture` folder. They come with the camera's SDK from the vendor and are not included in this repo. <!-- TODO: link to where to download the camera SDK -->

Set `SERIAL_PORT` near the top of `ir_capture.py` to the Arduino's COM port (default `COM6`), or to `None` to capture with the space bar only.

### Run

Close ImageView first: only one program can use the camera. Then run `py ir_capture.py`, or double-click `start_capture.bat` in the same folder.

A live window opens. Keys:

| Key | Action |
|---|---|
| Space | Capture now (tag `manual`) |
| N | Start a new run |
| `+` / `-` | Exposure up / down (×1.25) |
| `]` / `[` | Gain up / down (×1.25) |
| S | Contrast stretch on/off (live view only) |
| F | Full screen on/off |
| Q or Esc | Quit |

Changing exposure or gain in the middle of a run starts a new run folder, so a folder's name always matches its images.

### Camera settings

Set at the top of `ir_capture.py`: full 3840 × 2160 sensor, exposure 946 ms, analog gain 896%, low conversion gain, black level 176 (12-bit units), DC power frequency. Saved images are flipped left-to-right so chip markings read correctly. The live-view settings (gamma, stretch) don't affect saved data.

### Output

```
captures/
  0009_exp946ms_gain896pct_20261022_124648/        one folder per run
    0001_20261022_124650_100_CR0_dark.tif       raw 12-bit image (use for analysis)
    0001_20261022_124650_100_CR0_dark_view.png  contrast-stretched preview
    0001_20261022_124650_100_CR0_dark.json      settings and statistics
```

The program warns in the console when more than 0.1% of pixels are saturated. Folder names, tags and file formats are explained in [Dataset](../dataset.md).

## Analyze with IRIS Fusion

[IRIS Fusion](https://github.com/crossbar-inc/daric-iris/tree/main/software/iris-fusion) registers the pictures from one run, builds consensus and best-region composites, traces every fused pixel back to the picture it came from, and overlays the Daric layout reference. Its automatic mode reads the PNGs in the newest numbered run folder, which is the folder layout `ir_capture.py` writes.

Start with [From a capture to an inspection claim](../iris-methodology.md), then the [guided inspection](https://github.com/crossbar-inc/daric-iris/blob/main/tutorials/README.md). To try it on real data, download the [example run](../dataset.md#example-run-0160).

<!-- TODO (rig + IRIS Fusion teams): the _view.png files are contrast-stretched per image. Decide whether IRIS Fusion should read evenly scaled PNGs made from the raw TIFFs instead, and document the answer here. -->

To predict what a chip should look like from its layout, see also Bunnie's [layout-to-image tool](https://github.com/bunnie/iris-layout/blob/main/gds_to_png.py).
