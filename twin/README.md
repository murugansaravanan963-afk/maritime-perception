# Maritime Perception Digital Twin

A 3D simulator of an **aqua robot** (small autonomous surface vessel) with a bow camera, sailing in an ocean
whose **sea state follows the Beaufort scale (1–8)**. The camera stream is sent to the real perception system
(on the laptop, or **on the Raspberry Pi 5 + Hailo-8L, with the detector's post-processing on the DE10-Lite
FPGA**), and every result is scored live against the simulator's exact ground truth.

```
 Digital twin (laptop, Panda3D)                       Raspberry Pi 5                    DE10-Lite FPGA
 ─────────────────────────────                        ──────────────                    ──────────────
 ocean + sky + weather + objects ─► robot camera ─JPEG/TCP─► twin_pi_server.py
                                                             Hailo-8L: detector, water,
                                                             horizon, sea state ──candidates─SPI─► DFL+decode+NMS
 HUD: boxes, horizon, scores  ◄──────── results (JSON) ◄──── horizon gate, results ◄──boxes──────┘
 exact ground truth ──► recall / precision / horizon error / sea-state accuracy / latency
```

## Demo

![Digital twin sea-state sweep, Beaufort 1 to 8, sped up 20x](media/sea_state_sweep_20x.gif)

The robot sails from Beaufort 1 (light air, waves about 0.1 m) to Beaufort 8 (gale, waves about 5.6 m), live on
the real Raspberry Pi 5 + Hailo-8L with the detector's post-processing on the DE10-Lite FPGA. The view alternates
between the chase view and the robot's camera; detections, the segmentation tint (water blue, sky grey, obstacle
red), the predicted horizon (yellow) and ground-truth boxes (green) are drawn live. The GIF is sped up 20×.

Full recording (5 min 32 s, 1496×880): [media/sea_state_sweep_pi_fpga.mp4](media/sea_state_sweep_pi_fpga.mp4).
Results of the same setup: [PERFORMANCE_NOTES.md](PERFORMANCE_NOTES.md).

## What is simulated

| Part | How |
|---|---|
| **Ocean** | 14 Gerstner waves on the GPU: 8 swell waves from the Beaufort level (WMO wave heights, Pierson–Moskowitz peak period) plus 6 short wind-chop waves whose steepness grows with the level; whitecaps, wind ripples, foam |
| **Sky and light** | Sky dome with sun and clouds; presets **day, golden hour, overcast, dusk, fog**; distance fog and haze; **rain** streaks on the camera |
| **Objects (all 6 classes)** | Powered vessels, sailboats, small craft, navigation markers, persons in water, other obstacles, built from **real photos** cut out of the detector's training images (`build_sprites.py`), floating and bobbing on the waves, moving with heading and speed, clipped at the water surface |
| **Robot** | Small USV, steered by the scripted route or by **ROS 2** (`/cmd_vel`), (hull, cabin, solar panel, antenna, camera pod on a bow mast) that heaves, pitches and rolls on the waves; camera 2.2 m above the water (70° field of view, 1280×720); autopilot route or keyboard |
| **Camera realism** | Lens blur, sensor noise and JPEG compression on the frames sent to perception |
| **Ground truth** | Exact boxes from the 3D scene (visible part above the water), the true horizon line, and the sea state of every frame |

## Scenarios

| Scenario | Sea state | Light | Classes |
|---|---|---|---|
| `open_sea_traffic` | B3 | day | powered vessel, sailboat, marker |
| `regatta` | B4 | day | sailboat, small craft, marker |
| `harbour_approach` | B2 | golden | marker, small craft, powered vessel, coastline |
| `search_and_rescue` | B5 | overcast + rain | person in water, other obstacle, small craft |
| `debris_field` | B3 | day | other obstacle, marker, person in water |
| `fog_patrol` | B2 | fog | powered vessel, small craft, marker, person in water |
| `storm_dusk` | B7 | dusk + heavy rain | powered vessel, sailboat, marker, person in water |
| `all_classes` | B4 | day | **all six**, coastline |
| `sea_state_sweep` | **B1 → B8** (25 s each) | day | **all six** |
| `avoid_static` | B2 | day | obstacle, marker, person, small craft placed on the route (autonomy test) |
| `colregs_encounters` | B3 | day | vessels timed to cross from starboard, head-on, from port, overtaking (autonomy test) |

## Setup (laptop, once)

```bash
pip install panda3d==1.10.16 onnxruntime opencv-python numpy onnx
python twin/build_sprites.py           # real-object sprites from the training images
python twin/prepare_models.py          # ONNX models for the laptop backend
```

Optional: in Windows *Settings → Display → Graphics*, set Python to **High performance** so it renders on the NVIDIA GPU.

## Run

```bash
python twin/app.py                                   # all_classes, perception on the laptop
python twin/app.py --scenario search_and_rescue
python twin/app.py --list                            # all scenarios
python twin/app.py --backend none                    # simulator only
python twin/app.py --view camera                     # start in the full-screen robot camera view
python twin/app.py --record                          # saves frames + YOLO labels + predictions + score
```

Or double-click `run_twin.bat`.

**Keys:** `W/S/A/D` drive · `SPACE` autopilot · `1–8` sea state · `T` lighting · `R` rain · `N` next scenario ·
`V` chase view (robot + camera feed in the corner) / full-screen robot camera · `G` ground truth · `M` water mask · `P` perception on/off · `C` record · `H` help · `ESC` quit

## Hardware in the loop: Raspberry Pi + FPGA

1. Copy the `twin` folder (package `twin/twin/` and `twin/pi/`) to the Pi, e.g. `~/twin`.
2. On the Pi, start the server with the four HEFs:
   ```bash
   python3 ~/twin/pi/twin_pi_server.py --models ~/scene_models --det-hef ~/maritime6_pi/maritime6_960.hef
   ```
   With the FPGA doing the detector's post-processing (SPI 20 MHz, `RESULT_READY` on GPIO25):
   ```bash
   python3 ~/twin/pi/twin_pi_server.py --models ~/scene_models --det-hef ~/maritime6_pi/maritime6_960.hef --fpga --fpga-code ~/maritime6_pi/mode_b_spi
   ```
3. On the laptop (same network):
   ```bash
   python twin/app.py --backend pi --pi-host <Pi address>
   ```

The HUD shows the end-to-end latency (camera → Pi → back), the time spent in the models, the FPGA compute
time, and the live scores. `ESC` writes `runs/score_<scenario>.json`.

## Autonomy with ROS 2 (obstacle avoidance)

The robot can be steered by a real ROS 2 stack instead of the scripted route. The twin then plays the boat and
its sensors, like Gazebo does for a ROS robot: it publishes the simulated clock, the boat and camera poses, odometry,
camera intrinsics and the detections, and it obeys `/cmd_vel`. ROS 2 Jazzy runs in WSL (Ubuntu 24.04) on the laptop;
the twin talks to it through **rosbridge** (`ws://localhost:9090`). The same nodes run on the real robot with
`use_sim_time:=false`.

```
 twin (Windows)                                   ROS 2 Jazzy (WSL)
 ───────────────                                  ──────────────────────────────────────────────────────────────
 /clock /tf /odom /camera/camera_info ──rosbridge──► obstacle_ranger   detections → positions on the sea (ray ∩ sea plane)
 /perception/detections ──────────────────────────►        │ /obstacles/measurements
 /mission/route /mission/cruise_speed ─────────────►  obstacle_tracker  Kalman filter per obstacle → position + velocity
                                                           │ /obstacles/tracks
 robot follows /cmd_vel ◄──────────────────────────  avoidance_planner LOS route following + velocity obstacles + COLREGs
 interface shows /planner/status ◄──────────────────       → heading controller → /cmd_vel (speed, yaw rate)
```

| Node | Method |
|---|---|
| `obstacle_ranger` | Flat-sea monocular ranging: the bottom edge of each box is where the object meets the water; the ray through it is rotated with the camera pose from tf at the frame's capture time (so the boat's pitch and roll on the waves are included) and intersected with the sea surface. Range uncertainty from pixel noise and camera height is propagated to a 2×2 covariance. |
| `obstacle_tracker` | Constant-velocity Kalman filter per obstacle, Mahalanobis gating (χ², 99.9 %), Hungarian assignment, class voting, tentative → confirmed after 3 detections, kept 20 s unseen (close objects leave the camera's 70° view, so a missing detection is not evidence that the object is gone). |
| `avoidance_planner` | Line-of-sight path following (Fossen) between waypoints; velocity-obstacle collision avoidance (Fiorini & Shiller) over candidate courses and speeds with a 90 s CPA horizon and class-dependent safety margins (person in water 20 m, vessels 20–40 m); COLREGs Rules 13–17 (head-on and give-way crossing → turn to starboard, stand-on otherwise); slows near a person in the water; P heading controller → `/cmd_vel`. |
| Boat (twin) | Tracks commanded speed and yaw rate with first-order lags (max 0.35 rad/s); **watchdog stops the boat** if `/cmd_vel` stops for 1 s; W/S/A/D override as a safety pilot. |

Everything is classical, deterministic robotics; no learned controller. The core algorithms are plain Python
(`ros2_ws/src/maritime_autonomy/maritime_autonomy/{geometry,tracker,planner}.py`) with unit tests in `test/`.

### Setup (once)

1. WSL Ubuntu 24.04 with ROS 2 Jazzy, rosbridge, vision_msgs and colcon (`ros-jazzy-ros-base ros-jazzy-rosbridge-server ros-jazzy-vision-msgs`).
2. Build the workspace: `wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/Projects/maritime-dataset/twin/ros2_ws/build_in_wsl.sh`
3. `pip install roslibpy` in the twin's Python environment.

Note: with the **Cisco AnyConnect VPN** connected, WSL may have no network; disconnect it while installing packages.

### Run

1. Double-click `twin\start_ros.bat` (or run the command shown in the Autonomy tab).
2. Start the twin, open the **Autonomy** tab → **Connect** → **ROS 2 planner (/cmd_vel)**.
3. Pick the scenario `avoid_static` (obstacle, marker, person and boat on the route) or `colregs_encounters`
   (crossing from starboard, head-on, crossing from port, overtaking).
4. Detections sent to ROS: the perception networks, or the **ideal sensor** (exact boxes + noise, for testing the planner alone).

The Autonomy tab shows the planner mode, the critical obstacle, CPA, the COLREGs situation and the exact safety
numbers measured by the twin (minimum clearance, near misses, collisions); they are also written to the score report.
Without the interface: `python twin/app.py --no-gui --ros localhost:9090 --control ros --ros-detections ideal --scenario avoid_static`.

## Outputs

`--record` (or `C`) writes `runs/<time>_<scenario>/`: `images/*.jpg`, `labels/*.txt` (exact YOLO labels),
`predictions.jsonl` (every result with its ground truth), `score_<scenario>.json`. The images and labels are also a
ready-made synthetic dataset for fine-tuning.

## First measurements (laptop, before fine-tuning)

| Test | Result |
|---|---|
| Full loop twin → Pi server → Hailo (stand-in) → FPGA (golden-model stand-in) → twin | works; 84 FPGA replies, 0 errors |
| Detector on twin frames (objects ≥ 10 px, 4 scenarios, 12 frames) | recall 0.24, precision 0.60 |
| Horizon line (all_classes, B4) | 5.4 px mean error |
| Laptop backend speed (CPU only) | ≈ 2.5–3.7 s per frame; on the Pi + Hailo-8L the same networks run at ≈ 10 FPS |

## Known limits

- **Simulation-to-reality gap:** objects are photo cut-outs on cards (no 3D shape, shadow, wake, or reflection), and the
  water is a shader, so the detector and the sea-state model score lower on simulated frames than on real ones.
  Use the twin to compare settings (sea state, light, CPU vs FPGA, latency) rather than as an absolute accuracy test,
  or fine-tune on recorded twin data.
- Objects are not occluded by waves or by each other in the ground truth (only clipped at the water surface).
- Flat-earth horizon (no curvature); objects beyond 2.5 km are ignored.
