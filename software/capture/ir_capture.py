"""
ir_capture.py - live view + raw still capture for the E3ISPM08300KPE
(MII-branded ToupTek SDK, "miicam"), triggered by an Arduino over USB serial.

  * A live window shows the camera continuously (this replaces ImageView,
    which must be closed - only one program can use the camera at a time).
  * When the Arduino sends  "CAP <tag>"  the script saves the next
    FRAMES_PER_CAPTURE raw frames (and their average), then replies "OK <tag>".
    The live view keeps running during capture.
  * Saved images are raw 12-bit sensor data (0-4095) in 16-bit TIFFs. These look
    almost black in normal image viewers (which expect 0-65535), so a contrast-stretched
    "_view.png" is saved next to each one for viewing; use the TIFF for analysis.
    Raw TIFFs:
    no white balance, colour, gamma, contrast or sharpening is applied to them.
    The PREVIEW settings below only change how the live window looks.

Runs:
  Each run's images go in their own folder under captures\, named e.g.
      0007_exp946ms_gain896pct_20261022_104012
  (run number, exposure, gain, start time). Run numbers continue from the highest
  folder already in captures\, so restarting the script is fine.
  A new run starts when the Arduino sends "RUN" (D9 pressed), when N is pressed,
  or automatically if exposure/gain are changed in the middle of a run.

Keys in the live window:
  SPACE  capture (tag "manual")        F  full screen on/off
  N      start a new run
  + / -  exposure up / down (x1.25)    ] / [  gain up / down (x1.25)
  S      auto-stretch contrast on/off  Q / Esc  quit
  The current exposure and gain are shown in the window and saved with every image.
  Copy values you like into the settings below so they are used next time.

Setup (one time):
  py -m pip install pyserial numpy opencv-python
  miicam.py and miicam.dll (64-bit) must be in this folder.
"""

import json
import os
import queue
import re
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import serial
import miicam

# ================= camera settings (from the technician's ImageView setup) =================
RES_INDEX = 0            # 0 = 3840 x 2160 full sensor
EXPOSURE_US = 946_000    # 946 ms starting value; adjust live with + / - keys
GAIN_PCT = 896           # 896 % analog gain starting value; adjust live with ] / [ keys
                         # (technician's original ImageView values were 310 ms / 1403 %;
                         #  946 ms / 896 % gives the same brightness with less noise)
CONVERSION_GAIN = 0      # 0 = LCG, 1 = HCG
BLACK_LEVEL = 11 * 16    # ImageView slider 11 (0-31 scale) = 176 in 12-bit units
POWER_FREQ = 2           # 0 = 60 Hz AC, 1 = 50 Hz AC, 2 = DC
SPEED_FRACTION = 0.75    # "frame rate" slider, 3/4 of the way to high
# Orientation applied to saved images and the live view. Raw frames come out with a
# different orientation than ImageView's processed ones, so ImageView's "rotate 180"
# does not carry over: on the first test, flipping left-right made the chip marking readable.
FLIP_H = True            # mirror left-right
FLIP_V = False           # mirror top-bottom (FLIP_H + FLIP_V together = rotate 180)
SAVE_PREVIEW_PNG = True  # also save a contrast-stretched 8-bit PNG for easy viewing

# ================= capture settings =================
SERIAL_PORT = "COM6"     # set to None to run with keyboard (SPACE) only
BAUD = 115200
OUT_DIR = "captures"     # each run gets its own numbered subfolder in here
FRAMES_PER_CAPTURE = 1   # >1: average several consecutive frames (live view keeps running)
SAVE_EACH_FRAME = False  # when averaging, also save every individual frame

# ================= live view (display only - does not affect saved data) =================
PREVIEW_WIDTH = 1280     # window width in pixels (full screen scales to the monitor)
PREVIEW_GAMMA = 0.51     # technician's gamma
AUTO_STRETCH = True      # stretch contrast to the 0.5 % .. 99.5 % range of each frame
# =========================================================================================

WINDOW = "IR camera - live"


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


class LiveCamera:
    def __init__(self):
        devs = miicam.Miicam.EnumV2()
        if not devs:
            raise RuntimeError("No camera found. Close ImageView or any other app using the camera.")
        dev = devs[0]
        print("Camera:", dev.displayname)
        for i, r in enumerate(dev.model.res):
            print(f"  resolution {i}: {r.width} x {r.height}")

        cam = self.cam = miicam.Miicam.Open(dev.id)
        if not cam:
            raise RuntimeError("Failed to open camera")

        # --- must be set before streaming starts ---
        cam.put_eSize(RES_INDEX)
        cam.put_Option(miicam.MIICAM_OPTION_RAW, 1)        # raw sensor data
        cam.put_Option(miicam.MIICAM_OPTION_BITDEPTH, 1)   # 12-bit
        cam.put_Option(miicam.MIICAM_OPTION_TRIGGER, 0)    # continuous (live) mode

        # --- technician's settings ---
        cam.put_AutoExpoEnable(0)
        tmin, tmax, _ = cam.get_ExpTimeRange()
        gmin, gmax, _ = cam.get_ExpoAGainRange()
        print(f"Exposure range {tmin} us .. {tmax / 1e6:.1f} s, gain range {gmin} .. {gmax} %")
        self.trange, self.grange = (tmin, tmax), (gmin, gmax)
        self.exposure_us = self.gain_pct = None
        self.settings_frame = 0       # frame count when exposure/gain last changed
        self.set_exposure(EXPOSURE_US)
        self.set_gain(GAIN_PCT)
        if self.gain_pct != GAIN_PCT:
            print(f"  NOTE: gain {GAIN_PCT}% is outside the camera's range, using {self.gain_pct}%")
        self._try("conversion gain", lambda: cam.put_Option(miicam.MIICAM_OPTION_CG, CONVERSION_GAIN))
        self._try("black level", lambda: cam.put_Option(miicam.MIICAM_OPTION_BLACKLEVEL, BLACK_LEVEL))
        self._try("power frequency", lambda: cam.put_HZ(POWER_FREQ))
        if dev.model.maxspeed > 0:
            speed = round(SPEED_FRACTION * dev.model.maxspeed)
            self._try("speed", lambda: cam.put_Speed(speed))
            print(f"  speed {speed} of {dev.model.maxspeed}")
        cam.put_HFlip(0)
        cam.put_VFlip(0)

        self.w, self.h = cam.get_Size()
        self.buf = bytes(self.w * 2 * self.h)
        self.info = miicam.MiicamFrameInfoV4()
        print(f"Raw {self.w} x {self.h}, exposure {self.exposure_us / 1000:g} ms, gain {self.gain_pct}%")

        self.lock = threading.Lock()
        self.latest = None            # newest frame, for the live view
        self.frame_id = 0
        self.job = None               # capture in progress: dict(tag, n, frames, done)
        cam.StartPullModeWithCallback(self._on_event, self)

    def set_exposure(self, us):
        us = int(min(max(us, self.trange[0]), self.trange[1]))
        self.cam.put_ExpoTime(us)
        self.exposure_us = us
        self.settings_frame = getattr(self, "frame_id", 0)

    def set_gain(self, pct):
        pct = int(min(max(pct, self.grange[0]), self.grange[1]))
        self.cam.put_ExpoAGain(pct)
        self.gain_pct = pct
        self.settings_frame = getattr(self, "frame_id", 0)

    @staticmethod
    def _try(name, fn):
        try:
            fn()
        except Exception as e:
            print(f"  NOTE: could not set {name}: {e}")

    @staticmethod
    def _on_event(nEvent, ctx):
        if nEvent == miicam.MIICAM_EVENT_IMAGE:
            ctx._on_frame()
        elif nEvent == miicam.MIICAM_EVENT_ERROR:
            print("Camera error event")
        elif nEvent == miicam.MIICAM_EVENT_DISCONNECTED:
            print("Camera disconnected")

    def _on_frame(self):
        try:
            self.cam.PullImageV4(self.buf, 0, 0, 0, self.info)
        except miicam.HRESULTException as ex:
            print(f"pull failed, hr=0x{ex.hr & 0xffffffff:x}")
            return
        f = np.frombuffer(self.buf, dtype=np.uint16).reshape(self.h, self.w).copy()
        if FLIP_H:
            f = f[:, ::-1]
        if FLIP_V:
            f = f[::-1, :]
        f = np.ascontiguousarray(f)
        with self.lock:
            self.latest = f
            self.frame_id += 1
            job = self.job
            if job and len(job["frames"]) < job["n"]:
                job["frames"].append(f)
                if len(job["frames"]) >= job["n"]:
                    job["done"].set()

    def capture(self, tag, n):
        """Collect the next n frames whose exposure started after this call."""
        job = {"tag": tag, "n": n, "frames": [], "done": threading.Event()}
        # A frame already being exposed when the command arrives is skipped:
        # wait for one frame to finish before collecting.
        with self.lock:
            # also skip the frames the camera may still deliver with the OLD exposure/gain
            # right after a change (one in progress + one queued)
            start_id = max(self.frame_id, self.settings_frame + 1)
        t_end = time.time() + self.exposure_us / 1e6 * 4 + 3
        while True:
            with self.lock:
                if self.frame_id > start_id:
                    self.job = job
                    break
            if time.time() > t_end:
                raise TimeoutError("camera is not delivering frames")
            time.sleep(0.005)
        if not job["done"].wait(n * (self.exposure_us / 1e6 + 2) + 3):
            raise TimeoutError(f"got {len(job['frames'])} of {n} frames")
        with self.lock:
            self.job = None
        return job["frames"]

    def busy(self):
        with self.lock:
            j = self.job
            return (len(j["frames"]), j["n"]) if j else None

    def close(self):
        self.cam.Close()


def next_run_number():
    """Next free 4-digit run number, from the folders already in OUT_DIR (survives restarts)."""
    nums = [int(m.group(1)) for d in os.listdir(OUT_DIR)
            if os.path.isdir(os.path.join(OUT_DIR, d)) and (m := re.match(r"^(\d{4})_", d))]
    return max(nums) + 1 if nums else 0


def run_folder_name(num, exposure_us, gain_pct):
    exp_ms = f"{round(exposure_us / 1000, 1):g}"           # e.g. 946 or 605.5
    return f"{num:04d}_exp{exp_ms}ms_gain{gain_pct}pct_{datetime.now():%Y%m%d_%H%M%S}"


def save(cam, frames, tag, index, run_dir):
    base = os.path.join(run_dir, f"{index:04d}_{stamp()}_{tag}")
    if len(frames) == 1:
        cv2.imwrite(base + ".tif", frames[0])
    else:
        if SAVE_EACH_FRAME:
            for i, f in enumerate(frames):
                cv2.imwrite(f"{base}_f{i:02d}.tif", f)
        avg = np.mean(np.stack(frames).astype(np.float32), axis=0)
        cv2.imwrite(base + "_avg.tif", avg)                    # 32-bit float TIFF
    top = max(int(f.max()) for f in frames)
    sat_pct = 100.0 * max(np.count_nonzero(f >= 4095) for f in frames) / frames[0].size
    meta = {"tag": tag, "time": stamp(), "frames": len(frames),
            "exposure_us": cam.exposure_us, "gain_pct": cam.gain_pct, "conversion_gain": CONVERSION_GAIN,
            "black_level": BLACK_LEVEL, "flip_h": FLIP_H, "flip_v": FLIP_V,
            "width": cam.w, "height": cam.h,
            "format": "raw Bayer, 12-bit values in 16-bit words",
            "max_value": top, "saturated_pct": round(sat_pct, 4)}
    if SAVE_PREVIEW_PNG:
        img = frames[0] if len(frames) == 1 else avg
        lo, hi = np.percentile(img, (0.5, 99.5))
        x = np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1) ** PREVIEW_GAMMA
        cv2.imwrite(base + "_view.png", (x * 255).astype(np.uint8))
    with open(base + ".json", "w") as fh:
        json.dump(meta, fh, indent=1)
    # a few hot pixels at 4095 are normal; >0.1 % means real saturation
    warn = "  <-- SATURATED, lower exposure or gain" if sat_pct > 0.1 else ""
    print(f"[{tag}] saved {base}  max={top}  saturated={sat_pct:.3f}%{warn}")
    return base


class Worker:
    """Runs captures off the display thread; requests come from serial or the keyboard."""

    def __init__(self, cam, ser):
        self.cam, self.ser = cam, ser
        self.q = queue.Queue()
        self.n = 0                    # image number within the current run
        self.run_dir = None           # current run folder
        self.run_name = ""
        self.run_settings = None      # (exposure_us, gain_pct) the run folder was named with
        self.banner = ("", 0.0)       # (text, time shown)
        threading.Thread(target=self._run, daemon=True).start()
        if ser:
            threading.Thread(target=self._read_serial, daemon=True).start()

    def request(self, tag, reply=False):
        self.q.put(("CAP", tag, reply))

    def request_run(self, reply=False):
        self.q.put(("RUN", "", reply))

    def _start_run(self, why=""):
        settings = (self.cam.exposure_us, self.cam.gain_pct)
        self.run_name = run_folder_name(next_run_number(), *settings)
        self.run_dir = os.path.join(OUT_DIR, self.run_name)
        os.makedirs(self.run_dir)
        self.run_settings = settings
        self.n = 0
        print(f"=== new run: {self.run_dir} {why}")
        self.banner = (f"NEW RUN {self.run_name[:4]}", time.time())

    def _read_serial(self):
        while True:
            try:
                line = self.ser.readline().decode(errors="ignore").strip()
            except Exception as e:
                print("serial error:", e)
                return
            if not line:
                continue
            cmd, _, tag = line.partition(" ")
            if cmd == "CAP":
                self.request(tag.strip() or "frame", reply=True)
            elif cmd == "RUN":                   # Arduino starting a new run (D9 pressed)
                self.request_run(reply=True)
            elif cmd == "HELLO":                 # Arduino (re)started and is asking for us
                self.ser.write(b"READY\n")
                print("Arduino connected")
            else:
                print("Arduino:", line)

    def _run(self):
        while True:
            cmd, tag, reply = self.q.get()
            if cmd == "RUN":
                try:
                    self._start_run()
                    if reply:
                        self.ser.write(b"OK RUN\n")
                except Exception as e:
                    print(f"could not start run: {e}")
                    if reply:
                        self.ser.write(b"ERR RUN\n")
                continue
            try:
                if self.run_dir is None:
                    self._start_run("(first capture)")
                elif (self.cam.exposure_us, self.cam.gain_pct) != self.run_settings:
                    # keep folder names truthful if exposure/gain were changed mid-run
                    self._start_run("(exposure/gain changed)")
                frames = self.cam.capture(tag, FRAMES_PER_CAPTURE)
                self.n += 1
                save(self.cam, frames, tag, self.n, self.run_dir)
                self.banner = (f"CAPTURED #{self.n}: {tag}", time.time())
                if reply:
                    self.ser.write(f"OK {tag}\n".encode())
            except Exception as e:
                print(f"[{tag}] capture failed: {e}")
                self.banner = (f"CAPTURE FAILED: {tag}", time.time())
                if reply:
                    self.ser.write(f"ERR {tag}\n".encode())


def preview_image(raw, stretch):
    small = cv2.resize(raw, (PREVIEW_WIDTH, int(raw.shape[0] * PREVIEW_WIDTH / raw.shape[1])),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    if stretch:
        lo, hi = np.percentile(small, (0.5, 99.5))
    else:
        lo, hi = 0.0, 4095.0
    x = np.clip((small - lo) / max(hi - lo, 1.0), 0, 1) ** PREVIEW_GAMMA
    return cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def draw_text(img, text, y, color):
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cam = LiveCamera()

    ser = None
    if SERIAL_PORT:
        try:
            ser = serial.Serial(SERIAL_PORT, BAUD, timeout=0.1)
            time.sleep(2.0)                  # Arduino resets when the port opens
            ser.reset_input_buffer()
            ser.write(b"READY\n")
            print(f"Arduino on {SERIAL_PORT}: waiting for CAP commands")
        except Exception as e:
            print(f"Could not open {SERIAL_PORT} ({e}); keyboard capture only")
            ser = None
    worker = Worker(cam, ser)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    fullscreen, stretch = False, AUTO_STRETCH
    shown_id = -1
    img = np.zeros((720, PREVIEW_WIDTH, 3), np.uint8)
    draw_text(img, "waiting for first frame...", 60, (255, 255, 255))
    print("Live view running. SPACE = capture, N = new run, +/- = exposure, ]/[ = gain, F = full screen, S = stretch, Q = quit")
    try:
        while True:
            with cam.lock:
                raw, fid = cam.latest, cam.frame_id
            if raw is not None and fid != shown_id:
                img = preview_image(raw, stretch)
                shown_id = fid
            out = img.copy()
            draw_text(out, f"exposure {cam.exposure_us / 1000:g} ms   gain {cam.gain_pct}%",
                      out.shape[0] - 20, (255, 255, 255))
            if worker.run_name:
                draw_text(out, f"run {worker.run_name[:4]}: {worker.n} images",
                          out.shape[0] - 60, (255, 255, 255))
            b = cam.busy()
            if b:
                draw_text(out, f"INSPECTING... frame {b[0] + 1} of {b[1]}", 50, (0, 200, 255))
            else:
                text, t = worker.banner
                if text and time.time() - t < 3:
                    color = (0, 0, 255) if "FAILED" in text else (0, 255, 0)
                    draw_text(out, text, 50, color)
            cv2.imshow(WINDOW, out)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord(" "):
                worker.request("manual")
            elif k == ord("n"):
                worker.request_run()
            elif k == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif k == ord("s"):
                stretch = not stretch
            elif k in (ord("+"), ord("=")) and not cam.busy():
                cam.set_exposure(cam.exposure_us * 1.25)
                print(f"exposure {cam.exposure_us / 1000:g} ms")
            elif k == ord("-") and not cam.busy():
                cam.set_exposure(cam.exposure_us / 1.25)
                print(f"exposure {cam.exposure_us / 1000:g} ms")
            elif k == ord("]") and not cam.busy():
                cam.set_gain(cam.gain_pct * 1.25)
                print(f"gain {cam.gain_pct}%")
            elif k == ord("[") and not cam.busy():
                cam.set_gain(cam.gain_pct / 1.25)
                print(f"gain {cam.gain_pct}%")
    finally:
        cv2.destroyAllWindows()
        if ser:
            ser.close()
        cam.close()


if __name__ == "__main__":
    main()
