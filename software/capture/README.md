# Capture program

`ir_capture.py` shows a live view from the Touptek E3ISPM08300KPE camera and saves raw 12-bit captures when the Arduino asks for them. Windows only.

## Setup (one time)

```sh
py -m pip install -r requirements.txt
```

Copy `miicam.py` and `miicam.dll` (64-bit) from the camera's SDK into this folder. They are licensed by the camera vendor and are not included here.

Set `SERIAL_PORT` near the top of `ir_capture.py` to the Arduino's COM port (default `COM6`), or to `None` to capture with the space bar only.

## Run

Close ImageView (only one program can use the camera), then run `py ir_capture.py` or double-click `start_capture.bat`.

Each run's images go in their own numbered folder under `captures/`, for example `0009_exp946ms_gain896pct_20261022_124648/`. Every picture is saved as a raw `.tif`, a contrast-stretched `_view.png` and a `.json` file of settings. The file naming is explained on the [dataset page](https://huggingface.co/datasets/MarkDavisCBCB/DevCon8_IRIS_images).
