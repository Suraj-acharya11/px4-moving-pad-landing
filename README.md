# PX4 Moving-Platform Autonomous Precision Landing (Lightweight)

End-to-end vision-guided autonomous precision landing for a PX4 quadcopter (`x500_downcam`) onto a moving platform inside a Gazebo Harmonic road environment—kept lightweight enough for integrated-graphics laptops (tested on a **ThinkPad X1 Carbon 4th Gen**).

## Features
- **Lightweight Gazebo Harmonic road environment** (`pad_world.sdf`): flat visual-only `12 m × 6 m` asphalt loop (`4.0 m` wide) with yellow center dashes, white outer shoulders, muted grass, shadows disabled, and no fog/ambient occlusion.
- **Nested ArUco landing pad** (`landing_pad`): `512×512` `DICT_4X4_50` texture with outer **ID `0`** (`1.589 m`) for high-altitude acquisition and centered inner **ID `1`** (`0.338 m`) for close-range docking. Configured for zero wobble and high deck grip (`mu/mu2 = 3.0`, torsional `1.0`) so a disarmed drone rides on the moving pad (~`5.4 mm` slip straight and `8.2 mm` through a 90° turn in isolated tests).
- **Non-destructive downward camera wrapper** (`x500_downcam`): single-level merge around PX4's `x500_base` with a low-load RGB camera (`480×360 @ 12 Hz`, `R8G8B8`, `hfov = 1.22`). Stock PX4 files remain unmodified.
- **Interactive pad path control** (`pad_controller` + `pad_gui`):
  - Preset modes: `road_loop`, `road_straight`, `line`, `square`, `circle`, `custom`, `manual`, plus `record` (drag-in-Gazebo trace & loop).
  - Compact dark-theme `tkinter` side panel to click/drag waypoints or draw freehand paths live on a 2D map of the road loop, play/pause/stop, adjust speed, monitor drone/pad status, and send force-disarm.
- **Pure OpenCV + NumPy perception & tracking** (`aruco_tracker`):
  - No PyTorch, YOLO, or heavy MPC solvers. Uses a 4-state constant-velocity Kalman filter (`[n, e, vn, ve]`) with ~`1.5 s` coasting during brief dropouts.
  - Annotated overlay on `/landing_target/annotated_image` drawn and published only while a viewer (such as `rqt_image_view`) is subscribed.
- **Autonomous landing state machine** (`precision_lander`): `WAIT_TELEMETRY` → `ARM_TAKEOFF` (`5.5 m` AGL) → `SEARCH_SCAN` → `TRACK_PREDICT` (velocity feedforward) → `DESCEND_LAND` → `DISARMING` (verified `CMD ACK` + `arming_state` check) → `LANDED` (stops offboard heartbeats so the drone rides with the moving pad).

---

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── landing_pad_gz/
│   ├── worlds/
│   │   └── pad_world.sdf
│   └── models/
│       ├── landing_pad/
│       │   ├── model.config
│       │   ├── model.sdf
│       │   └── textures/
│       │       └── aruco_nested.png
│       └── x500_downcam/
│           ├── model.config
│           └── model.sdf
└── ros2_ws/
    └── src/
        └── moving_platform_landing/
            ├── LICENSE
            ├── package.xml
            ├── setup.cfg
            ├── setup.py
            ├── resource/
            │   └── moving_platform_landing
            ├── moving_platform_landing/
            │   ├── __init__.py
            │   ├── aruco_tracker.py
            │   ├── pad_controller.py
            │   ├── pad_gui.py
            │   └── precision_lander.py
            └── test/
                ├── test_copyright.py
                ├── test_flake8.py
                └── test_pep257.py
```

---

## Required Software & Packages

### 1. Core Simulation Stack
| Component | Version / Source | Notes |
| --- | --- | --- |
| OS & Python | Ubuntu (tested with Python `3.12`) | Avoid NumPy 2.x in user site-packages (see note below) |
| ROS 2 | **Jazzy** (`/opt/ros/jazzy`) | Core middleware |
| Gazebo | **Harmonic** (`/usr/bin/gz`) | Uses `ogre2` sensors plugin |
| PX4 Autopilot (SITL) | `https://github.com/PX4/PX4-Autopilot.git` | Built with `make px4_sitl gz_x500` |
| Micro-XRCE-DDS-Agent | `https://github.com/eProsima/Micro-XRCE-DDS-Agent.git` | Installed at `/usr/local/bin/MicroXRCEAgent`, UDP port `8888` |

### 2. ROS 2 Workspace & Packages
| Package | Where / Purpose |
| --- | --- |
| `px4_msgs` | Clone `https://github.com/PX4/px4_msgs.git` into `~/px4_ros2_ws/src/` (match your PX4 commit so `_v1`/`_v2`/`_v5` topic versions align) |
| `px4_ros_com` | Optional companion repo (`https://github.com/PX4/px4_ros_com.git`) |
| `ros_gz_bridge` | Bridges `/model/landing_pad/cmd_vel`, `/model/landing_pad/odometry`, `/camera/image_raw`, and `/camera/camera_info` |
| `rclpy`, `std_msgs`, `geometry_msgs`, `nav_msgs`, `sensor_msgs` | Standard ROS 2 Jazzy Python and message packages |
| `rqt_image_view` | Lightweight viewer for `/landing_target/annotated_image` (`sudo apt install ros-jazzy-rqt-image-view`) |
| `python3-colcon-common-extensions` | Builds `moving_platform_landing` |
| `QGroundControl` *(optional)* | Not required; connects automatically on MAVLink UDP `14550` if installed |

### 3. System Python & GUI Packages
| Package | Tested Version | Purpose |
| --- | --- | --- |
| `python3-opencv` | `4.6.0` | ArUco detection (`cv2.aruco`), `solvePnP`, overlay HUD |
| `python3-numpy` | `1.26.4` | Image decoding (`rgb8`) and Kalman filter |
| `python3-tk` (`tkinter`) | `8.6` | Left-side `pad_gui` control panel |
| `cv_bridge` *(optional)* | ROS 2 Jazzy | Not needed at runtime (`aruco_tracker` decodes `Image` via NumPy directly) |

> **NumPy 2.x Conflict Note:** If NumPy 2.x is installed under `~/.local/lib/python3.12/site-packages`, it conflicts with system OpenCV `4.6.0` and `cv_bridge` (compiled against NumPy 1.x). Prefix ROS 2 runs with **`PYTHONNOUSERSITE=1`** so system NumPy `1.26.4` and OpenCV `4.6.0` are picked up.

---

## Installation & Setup

1. **Copy the custom Gazebo assets and ROS 2 package:**
   ```bash
   cp -r landing_pad_gz ~/landing_pad_gz
   cp -r ros2_ws/src/moving_platform_landing ~/px4_ros2_ws/src/moving_platform_landing
   ```

2. **Expose `x500_downcam` to PX4 SITL via symlink** (keeps stock PX4 files unmodified):
   ```bash
   ln -sfn ~/landing_pad_gz/models/x500_downcam ~/PX4-Autopilot/Tools/simulation/gz/models/x500_downcam
   ```

3. **Install viewer/GUI dependencies if missing:**
   ```bash
   sudo apt install python3-tk ros-jazzy-rqt-image-view
   ```

4. **Build `moving_platform_landing`:**
   ```bash
   cd ~/px4_ros2_ws
   PYTHONNOUSERSITE=1 colcon build --packages-select moving_platform_landing --symlink-install
   source ~/px4_ros2_ws/install/setup.bash
   ```

---

## Running the Simulation (Terminals 1–9)

Launch these in order with a single Gazebo instance. Arrange **`pad_gui`** on the left, **Gazebo** across the center/right, and **`rqt_image_view`** in the top-right corner.

**Step 0 — Clear leftover processes**
```bash
pkill -f "gz sim" || true
pkill -f "bin/px4" || true
pkill -f "MicroXRCEAgent" || true
pkill -f "ros_gz_bridge" || true
```

**Terminal 1 — Gazebo Harmonic (`pad_world.sdf`)**
```bash
source ~/PX4-Autopilot/build/px4_sitl_default/gz_env.sh
export GZ_SIM_RESOURCE_PATH=$HOME/landing_pad_gz/models:$GZ_SIM_RESOURCE_PATH
env -u GZ_CONFIG_PATH /usr/bin/gz sim -r ~/landing_pad_gz/worlds/pad_world.sdf
```

**Terminal 2 — MicroXRCEAgent (start BEFORE PX4)**
```bash
/usr/local/bin/MicroXRCEAgent udp4 -p 8888
```

**Terminal 3 — PX4 SITL (`x500_downcam_0`)**
```bash
cd ~/PX4-Autopilot
source build/px4_sitl_default/gz_env.sh
export GZ_SIM_RESOURCE_PATH=$HOME/landing_pad_gz/models:$GZ_SIM_RESOURCE_PATH
PX4_GZ_STANDALONE=1 PX4_GZ_WORLD=pad_world PX4_SYS_AUTOSTART=4001 \
  PX4_SIM_MODEL=gz_x500_downcam PX4_GZ_MODEL_POSE="-2,0,0.2,0,0,0" \
  PX4_UXRCE_DDS_HOST=127.0.0.1 PX4_UXRCE_DDS_PORT=8888 \
  ./build/px4_sitl_default/bin/px4
```
*Wait for `Ready for takeoff!` and pause ~3 seconds for EKF2 to settle.*

**Terminal 4 — `ros_gz_bridge`**
```bash
source /opt/ros/jazzy/setup.bash
source ~/px4_ros2_ws/install/setup.bash
ros2 run ros_gz_bridge parameter_bridge \
  /model/landing_pad/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist \
  /model/landing_pad/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry \
  /camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image \
  /camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo
```

**Terminal 5 — `pad_controller`**
```bash
source /opt/ros/jazzy/setup.bash
source ~/px4_ros2_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run moving_platform_landing pad_controller --ros-args -p path_type:=road_loop -p speed:=0.30
```
*Drag-to-record in Gazebo (no `cmd_vel` sent until you press `ENTER`):*
```bash
PYTHONNOUSERSITE=1 ros2 run moving_platform_landing pad_controller --ros-args -p path_type:=record -p record_spacing:=0.4 -p speed:=0.30
```

**Terminal 6 — `aruco_tracker`**
```bash
source /opt/ros/jazzy/setup.bash
source ~/px4_ros2_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run moving_platform_landing aruco_tracker
```

**Terminal 7 — `pad_gui` (left-side path & status panel)**
```bash
source /opt/ros/jazzy/setup.bash
source ~/px4_ros2_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run moving_platform_landing pad_gui
```

**Terminal 8 — `rqt_image_view` (annotated drone camera overlay)**
```bash
source /opt/ros/jazzy/setup.bash
PYTHONNOUSERSITE=1 ros2 run rqt_image_view rqt_image_view /landing_target/annotated_image
```

**Terminal 9 — `precision_lander` (launch when ready to fly)**
```bash
source /opt/ros/jazzy/setup.bash
source ~/px4_ros2_ws/install/setup.bash
PYTHONNOUSERSITE=1 ros2 run moving_platform_landing precision_lander
```

---

## Key ROS 2 Topics & Parameters

| Topic | Type | Direction / Purpose |
| --- | --- | --- |
| `/model/landing_pad/cmd_vel` | `geometry_msgs/msg/Twist` | ROS → Gazebo pad velocity command |
| `/model/landing_pad/odometry` | `nav_msgs/msg/Odometry` | Gazebo → ROS pad pose feedback |
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Downward RGB camera (`480×360 @ 12 Hz`) |
| `/camera/camera_info` | `sensor_msgs/msg/CameraInfo` | Camera intrinsics (`fx = fy = 343.4`) |
| `/landing_target/pose`, `velocity`, `visible`, `marker_id`, `confidence` | tracker outputs | Kalman-filtered target state & lock info |
| `/landing_target/annotated_image` | `sensor_msgs/msg/Image` (`rgb8`) | Live ArUco overlay (published only when viewed) |
| `/landing_pad/set_waypoints` | `nav_msgs/msg/Path` | Replace active path live from `pad_gui` |
| `/landing_pad/set_paused` / `set_loop` | `std_msgs/msg/Bool` | Pause/resume pad or toggle looping live |
| `/landing_pad/set_speed` | `std_msgs/msg/Float32` | Update pad speed live (`0.0–0.8 m/s`) |

**PX4 topics used** *(version suffixes vary by `px4_msgs` commit)*:
`/fmu/in/offboard_control_mode`, `/fmu/in/trajectory_setpoint`, `/fmu/in/vehicle_command_v1`, `/fmu/out/vehicle_local_position_v1`, `/fmu/out/vehicle_status_v5`, `/fmu/out/vehicle_land_detected`, `/fmu/out/vehicle_command_ack_v2`, `/fmu/out/vehicle_attitude`.

**Runtime parameters:**
- `pad_controller`: `path_type` (`road_loop` | `road_straight` | `line` | `square` | `circle` | `custom` | `manual` | `record`), `speed`, `loop`, `record_spacing`
- `aruco_tracker`: `publish_annotated` (default `true`), `annotated_topic`
- `precision_lander`: `use_odom_fallback` (default `false`), `force_disarm_on_touchdown` (default `true`, uses PX4 magic `param2 = 21196.0` for SITL moving-pad shutoff)

---

## Lightweight Monitoring & Troubleshooting

```bash
# Gazebo RTF & entity spawn check
source ~/PX4-Autopilot/build/px4_sitl_default/gz_env.sh
env -u GZ_CONFIG_PATH /usr/bin/gz topic -e -t /world/pad_world/stats -n 1 | grep real_time_factor
env -u GZ_CONFIG_PATH /usr/bin/gz topic -e -t /world/pad_world/pose/info -n 1 | grep -A 8 -E 'name: "(landing_pad|x500_downcam_0)"'

# Check camera rate & ArUco lock
source /opt/ros/jazzy/setup.bash
ros2 topic hz /camera/image_raw
ros2 topic echo /landing_target/marker_id --once
ros2 topic echo /landing_target/velocity --once

# Verify SDFs (requires SDF_PATH)
SDF_PATH="$HOME/landing_pad_gz/models:$HOME/PX4-Autopilot/Tools/simulation/gz/models" \
  env -u GZ_CONFIG_PATH /usr/bin/gz sdf -k ~/landing_pad_gz/models/x500_downcam/model.sdf
```

- **Plain `gz sim` prints help text:** Source `gz_env.sh` and run `env -u GZ_CONFIG_PATH /usr/bin/gz sim -r ...`.
- **`x500_downcam` double-nested merge failure:** Keep the single-level `<include merge='true'><uri>model://x500_base</uri></include>` inside `x500_downcam/model.sdf` (matching stock `x500`).
- **Expected startup warnings:** `XML Element[gz_frame_id]` and `gz magnetometer is in legacy mode` are typical here; `precision_lander` handles `heading_good_for_control` settling automatically.
- **Disarm rejected (`CMD ACK cmd=400 result=1`):** Standard disarm is typically rejected while airborne in Offboard mode; `force_disarm_on_touchdown:=true` performs SITL shutoff and stops heartbeats once `DISARMED` is confirmed.
- **CPU tip:** Closing `rqt_image_view` automatically pauses annotated overlay rendering inside `aruco_tracker`.

## Hardware Notes
- Keep `<shadows>false</shadows>` and camera at `480×360 @ 12 Hz` for smooth RTF on integrated graphics.
- Physics stays PX4-compatible (`max_step_size: 0.004`, `real_time_factor: 1.0`, `real_time_update_rate: 250`).
