# Performance notes: Raspberry Pi only vs Raspberry Pi + FPGA, by sea state

Date: 30 Nov 2026. Raw results: `bench/results/20261130_230559/` (`report.md`, `summary.json`,
`frames_<mode>.csv` per frame, `detections_<mode>.jsonl` every detection).

## Setup

| Item | Value |
|---|---|
| Frames | 923 digital-twin camera frames (1280×720, JPEG) with exact ground truth, 5 scenarios: all_classes, open_sea_traffic, search_and_rescue, storm_dusk, sea_state_sweep |
| Sea states | calm = Beaufort 1–2 (189 frames), moderate = Beaufort 3–4 (350), rough = Beaufort 5–8 (384) |
| Edge computer | Raspberry Pi 5 + Hailo-8L: detector (YOLOv8s 960) + water segmentation + horizon + sea state, INT8 |
| FPGA | DE10-Lite (MAX 10), Mode B: DFL + decode + NMS; SPI mode 0 at 20 MHz, RESULT_READY on GPIO25 |
| Case 1: Pi only | detector decode + NMS on the Pi 5 CPU (Python / NumPy) |
| Case 2: Pi + FPGA | Pi prefilter + Mode B packet → SPI → FPGA → RESULT_READY → SPI read |
| Method | the same JPEGs replayed to the same Pi server in each case, one frame at a time; same Hailo networks and thresholds (conf 0.25, NMS IoU 0.45) |
| Link | laptop ↔ Pi over Wi-Fi (TCP) |

## 1. Pi only vs Pi + FPGA (all 923 frames)

| | Pi only (CPU) | Pi + FPGA |
|---|---|---|
| Detector post-processing, mean | 1.34 ms | 1.82 ms |
| median / p95 / max | 1.48 / 1.68 / 1.84 ms | 1.89 / 2.56 / 5.68 ms |
| … Pi prefilter + packet | – | 1.23 ms |
| … SPI transfer + wait for RESULT_READY | – | 0.56 ms |
| FPGA compute (from the FPGA's cycle counter) | – | **4.1 µs** mean |
| Candidates per frame (score ≥ threshold) | 8 | 8 |
| Hailo-8L, 4 networks | 101.7 ms | 101.6 ms |
| Pi server total per frame | 109.8 ms | 110.2 ms |
| End-to-end twin → Pi → twin (incl. Wi-Fi) | 148.7 ms | 146.0 ms |
| Frames per second | 6.71 | 6.84 |
| Errors: server / SPI or CRC | 0 / – | 0 / 0 |
| Recall / precision (IoU ≥ 0.5) | 0.152 / 0.499 | 0.152 / 0.499 |
| Horizon error / sea-state accuracy | 24.6 px / 0.482 | 24.6 px / 0.482 |

**CPU vs FPGA on the same Hailo output** (both run on every frame): identical detection sets in **919 / 923** frames;
1394 boxes each; mean IoU of matched boxes 0.9955; score difference 0. Three of the four differing frames have
tiny boxes that differ by 0.06 px (IoU just under the 0.9 matching threshold); one frame has one unmatched box.

## 2. By sea state

| Sea state | Frames | Candidates / frame | Post-processing Pi only | Post-processing Pi + FPGA | FPGA compute | Pi server (Pi only / +FPGA) | End-to-end (Pi only / +FPGA) |
|---|---|---|---|---|---|---|---|
| Calm (B1–2) | 189 | 10.5 | 1.48 ms | 1.99 ms | 4.8 µs | 110.3 / 110.9 ms | 146.5 / 147.1 ms |
| Moderate (B3–4) | 350 | 10.7 | 1.39 ms | 1.99 ms | 5.5 µs | 109.5 / 111.0 ms | 149.3 / 147.2 ms |
| Rough (B5–8) | 384 | 4.6 | 1.22 ms | 1.59 ms | 2.4 µs | 109.8 / 109.2 ms | 149.3 / 144.4 ms |

Accuracy by sea state (identical for both cases, because the FPGA returns the same boxes):

| Sea state | Recall | Precision | Horizon error | Sea-state accuracy |
|---|---|---|---|---|
| Calm (B1–2) | 0.270 | 0.627 | 7.0 px | 0.894 |
| Moderate (B3–4) | 0.136 | 0.383 | 13.2 px | 0.000 |
| Rough (B5–8) | 0.112 | 0.703 | 48.2 px | 0.733 |

## 3. What the numbers say

1. **The FPGA computes in microseconds; the system does not get faster.** FPGA compute is 4.1 µs vs 1.34 ms on the
   Pi CPU (about 300× faster), but the FPGA path costs 1.82 ms in total. The Pi spends 1.23 ms building the
   candidate packet in Python and 0.56 ms on SPI and the ready handshake. The interface, not the computation,
   is the cost. Moving the prefilter and packing to C (or into the FPGA) is the obvious next step.
2. **Post-processing is about 1.5 % of the frame.** The four Hailo-8L networks take ~102 ms of the ~110 ms per frame,
   so frame rate and latency are the same in both cases (the 2–5 ms end-to-end differences are Wi-Fi noise; the Pi
   server times are equal within 1 ms).
3. **The FPGA is a correct drop-in replacement:** same boxes on 919/923 frames, same accuracy, zero SPI or CRC errors
   over 2 × 923 FPGA frames at 20 MHz.
4. **Sea state changes the load only a little:** rough seas give fewer candidates (4.6 vs ~10.5 per frame), because
   spray, foam and low light make objects harder to detect, so post-processing gets slightly faster
   (FPGA 2.4 µs, path 1.59 ms). The FPGA time stays tiny at every sea state.
5. **Perception quality drops with sea state:** recall 0.27 → 0.11 and horizon error 7 → 48 px from calm to rough.
   The sea-state classifier never answers *moderate* on these simulated frames (0.000): it calls them calm or
   rough. On real images its accuracy is 0.77 (INT8), so this is the simulation-to-reality gap of the rendered
   water, not a hardware effect.
6. Absolute detection accuracy here is low because the twin's objects are photo cut-outs (simulation-to-reality
   gap, see README). Use these runs to compare the two hardware cases and the sea states, not as the detector's
   real accuracy (test set mAP50 0.840).

## 4. Video (Pi + FPGA case)

[`media/sea_state_sweep_pi_fpga.mp4`](media/sea_state_sweep_pi_fpga.mp4) (5 min 32 s, 1496×880): the whole simulator window
(interface + 3D view) while the robot sails the sea-state sweep, Beaufort 1 → 8 (25 s of simulated time each), live
on the Raspberry Pi 5 + Hailo-8L with the detector post-processed on the DE10-Lite. It shows the detections, the
segmentation tint (water blue, sky grey, obstacle red), the predicted horizon (yellow), ground-truth boxes (green) and
the live panels (results ≈ 5 per second, end-to-end ≈ 250 ms, FPGA compute in µs). The view alternates every
12.5 s between the chase view (robot visible, camera feed inset) and the full robot-camera view, so every sea
state is shown in both. Recording slows the simulator slightly (≈ 10 frames captured per second, played at 12),
so the video runs about 1.2× faster than real time.

Seen in the video: at Beaufort 7–8 the segmentation network labels breaking wave crests as *obstacle* (red), and the
horizon line is less stable; at Beaufort 1–4 water, sky and the ships are segmented cleanly.

## 5. Reproduce

```powershell
python twin\benchmark_hil.py make-frames
python twin\benchmark_hil.py run --pi <pi-ip>
python twin\app.py --backend pi --pi-host <pi-ip> --post fpga --scenario sea_state_sweep --duration 202 --view-switch 12.5 --video
```
Pi server (must be started with `--fpga` for both cases): see `HARDWARE_IN_THE_LOOP.md`.
