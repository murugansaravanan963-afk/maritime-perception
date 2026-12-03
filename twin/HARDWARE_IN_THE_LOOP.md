# Hardware in the loop: digital twin → Raspberry Pi 5 + Hailo-8L → DE10-Lite FPGA

```
 Laptop (Windows)                         Raspberry Pi 5                         DE10-Lite (MAX 10)
 ────────────────                         ──────────────                         ──────────────────
 twin app.py  ── camera frame (JPEG, TCP 5600) ──►  twin_pi_server.py
                                                    Hailo-8L: detector + water + horizon + sea state
                                                    detector candidates ── SPI 20 MHz ──►  DFL + decode + NMS
                                                    boxes  ◄────────── RESULT_READY (GPIO25) + SPI read ──┘
 boxes, horizon, sea state, timing  ◄── results (TCP) ──┘
 (optional) ROS 2 in WSL: ranger → tracker → planner → /cmd_vel → twin
```

The Pi does not need ROS. Perception runs on the Pi and the FPGA; avoidance runs in ROS 2 on the laptop.

## 1. Program the FPGA (laptop)

1. Connect the DE10-Lite to the laptop with its USB cable (USB-Blaster).
2. Quartus Programmer → Hardware Setup → USB-Blaster → Mode JTAG → Add File → the `.sof` from the RTL team's
   final build (`yolov8_postprocess_rtl_fpga_optimized.zip`, `output_files/`) → Start.
3. A `.sof` is lost when the board is powered off. Program it again after every power cycle
   (or ask the RTL team for a `.pof` to write it to the flash).

## 2. Wire the Pi to the FPGA (both powered off)

3.3 V logic on both sides. Never connect a 5 V or 3.3 V power pin to an FPGA GPIO.

| Signal | Raspberry Pi 5 | DE10-Lite JP1 (FPGA pin) |
|---|---|---|
| SCLK | GPIO11, pin 23 | pin 1, GPIO[0] (PIN_V10) |
| CS (CE0) | GPIO8, pin 24 | pin 2, GPIO[1] (PIN_W10) |
| MOSI | GPIO10, pin 19 | pin 3, GPIO[2] (PIN_V9) |
| MISO | GPIO9, pin 21 | pin 4, GPIO[3] (PIN_W9) |
| RESULT_READY | GPIO25, pin 22 | pin 5, GPIO[4] (PIN_V8) |
| GND | pin 25 (and pin 20) | pin 12 (and pin 30) |

Keep the wires short (under 15 cm) and put a ground wire next to the clock.

## 3. Prepare the Pi (once)

Files to copy from the laptop to the Pi (any way you like):

| Laptop | Pi |
|---|---|
| `transfer\twin_pi.tar.gz` | home folder |
| scene HEFs `water.hef`, `horizon.hef`, `seastate.hef` | `~/scene_models/` (already there if you deployed the scene models) |
| detector `maritime6_960.hef` | `~/maritime6_pi/` (already there) |
| RTL team's `mode_b_protocol.py`, `golden_model.py` (final zip) | `~/maritime6_pi/mode_b_spi/` |

On the Pi:

```bash
mkdir -p ~/twin && tar xzf ~/twin_pi.tar.gz -C ~ && ls ~/twin/pi ~/twin/twin
sudo raspi-config nonint do_spi 0          # enable SPI (then reboot once)
ls /dev/spidev0.0                          # must exist
python3 -c "import spidev, cv2, numpy, hailo_platform; print('ok')"
```

If `spidev` is missing: `sudo apt install python3-spidev`. GPIO uses `gpiod` / `lgpio` (Pi 5 has no RPi.GPIO support).

## 4. Check the FPGA alone first

```bash
cd <folder with fpga_spi_test.py and regression_packet.bin>    # from pi_mode_b_client.tar.gz
python3 fpga_spi_test.py --speed 1000000          # then 10000000, then 20000000
```

The reply must match the golden model (regression packet: CRC 0x09DE, 1 detection). Only continue when this passes at 20 MHz.

## 5. Start the perception server on the Pi

```bash
python3 ~/twin/pi/twin_pi_server.py --models ~/scene_models --det-hef ~/maritime6_pi/maritime6_960.hef \
    --fpga --spi 0.0 --spi-hz 20000000 --ready-gpio 25 --fpga-code ~/maritime6_pi/mode_b_spi
```

It prints `FPGA on /dev/spidev0.0 at 20 MHz, RESULT_READY GPIO25` and `listening on port 5600`.
Without `--fpga` the same server does the post-processing on the Pi CPU (useful for comparing).
The twin's Connection tab builds this command for you (Copy command).

Find the Pi's address with `hostname -I`.

## 6. Connect the twin (laptop)

The laptop and the Pi must be on the same network. **Disconnect the Cisco AnyConnect VPN**; it can block
local-network traffic and WSL.

```powershell
python twin\app.py --backend none
```

1. **Connection** tab → *Raspberry Pi 5 + Hailo-8L* → Pi address, port 5600.
2. **Test link**: it must say *Post-processing: FPGA over SPI*.
3. **Connect**. Boxes from the FPGA appear on the camera feed.
4. *Link status* shows end-to-end latency, network time, Pi server time, *FPGA post-processing: on* and the FPGA compute time in µs.
5. **Report** (header) saves the score against the ground truth, with the backend recorded.

## 7. Full loop with ROS 2 avoidance (optional)

1. Double-click `twin\start_ros.bat` (ROS 2 in WSL on the laptop).
2. **Autonomy** tab → **Connect** → *ROS 2 planner (/cmd_vel)* → detections *Perception networks*.
3. Scenario `avoid_static` or `colregs_encounters` → **Load scenario**.

Now the boat is steered by ROS 2 using detections that came through the Hailo-8L and the FPGA.

## 8. The two test cases: Pi only vs Pi + FPGA

Start the Pi server **with `--fpga`** (step 5) and leave it running. It can then post-process each frame on the
Pi CPU, on the FPGA, or on both, chosen by the twin. The Hailo-8L networks, frames and thresholds stay identical,
so the only difference is where decode + NMS runs.

**Live in the simulator:** Connection tab → *Detector post-processing on the Pi*:

| Choice | Test case |
|---|---|
| Raspberry Pi CPU only | case 1: Pi only |
| DE10-Lite FPGA over SPI | case 2: Pi + FPGA |
| Both (A/B on the same frame) | both on every frame; *CPU = FPGA boxes* shows how many frames gave identical boxes |

Link status shows the mean of the last 200 frames: Pi CPU decode + NMS, the FPGA path (Pi packet + SPI + wait
for RESULT_READY), the FPGA's own compute time, the Pi server total and the end-to-end latency.

**Numbers for the paper (same frames replayed in each case):**

1. Record a fixed frame set from the twin (laptop, about 5 minutes; 5 scenarios, Beaufort 1–8, exact ground truth):
   ```powershell
   python twin\benchmark_hil.py make-frames
   ```
2. With the Pi server running with `--fpga`:
   ```powershell
   python twin\benchmark_hil.py run --pi <Pi address>
   ```
   It replays every frame in mode `cpu`, then `fpga`, then `both`, and writes
   `twin\bench\results\<time>\report.md` (tables), `summary.json` and `frames_<mode>.csv` (every frame).

The report gives, for Pi CPU vs Pi + FPGA: post-processing mean / median / p95 / max, the FPGA path split into
Pi packet and SPI time, the FPGA compute time, Hailo time, Pi server and end-to-end latency, frames per second,
errors, accuracy against the exact ground truth, the CPU-vs-FPGA agreement, and the post-processing time per
Beaufort level (more candidates in rough seas).

Read the latency from the `cpu` and `fpga` runs; the `both` run does both paths on every frame and is only for the
agreement check. Add `--limit 100` for a quick first try.

## Troubleshooting

| Problem | Fix |
|---|---|
| Test link: no answer | server not running, wrong address, VPN on, or Pi firewall; `ping <Pi address>` from the laptop |
| `FPGA timeout` / no RESULT_READY | `.sof` not loaded (power cycle), READY wire on the wrong pin, missing ground |
| Wrong boxes / CRC errors | lower `--spi-hz` to 1–10 MHz, shorten wires, check MISO/MOSI not swapped |
| `/dev/spidev0.0` missing | enable SPI and reboot |
