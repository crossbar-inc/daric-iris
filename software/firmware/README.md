# Arduino firmware

`iris_capture/iris_capture.ino` runs on an Arduino Nano. It moves the rotating plate and the two LED arms through a grid of positions, switches the 1050 nm LEDs, and asks `../capture/ir_capture.py` on the PC to take a picture at each position.

Open the `iris_capture` folder in the Arduino IDE (board: Arduino Nano) and upload. It uses only the standard `Servo` library. Pins, timing and the serial protocol are described in the comments at the top of the sketch.

This sketch was originally named `sketch_20261103_L1L2capture`.
