# diffuser_nav (ROS 2)

ROS 2 `ament_python` package for recording Nav2 trajectories into Diffuser's `.npz` dataset and deploying the trained goal-conditioned Diffuser policy with RViz2 visualization.

## Build (on Ubuntu / Jetson Orin Nano with ROS 2 Humble/Jazzy)

```bash
cd ~/ros2_ws/src
ln -s /path/to/diffuser-main/ros2/diffuser_nav .
cd ~/ros2_ws
colcon build --packages-select diffuser_nav
source install/setup.bash
```

## 0. Build a Map First (slam_toolbox)

Drive the robot around via teleop while running `mapping.launch.py`:

```bash
ros2 launch diffuser_nav mapping.launch.py use_sim_time:=false
```

Once the map looks complete in RViz2, save it for Nav2:

```bash
ros2 run nav2_map_server map_saver_cli -f ~/maps/my_map
```

## 1. Collect Data Using Nav2

Launch your robot/simulator and Nav2 stack, then start the collector and RViz2:

```bash
ros2 launch diffuser_nav diffuser_nav.launch.py \
  mode:=collect \
  dataset_path:=/path/to/diffuser-main/data/mobile_robot_dataset.npz
```

Use RViz2's **2D Goal Pose** tool (`/goal_pose`) to send goals to Nav2. As Nav2 drives, the collector records 59-dim observations (including 48 resampled LiDAR rays) and normalized 2D actions, visualizes the recorded path on `/diffuser/recorded_path`, and appends completed episodes to `mobile_robot_dataset.npz`.

## 2. Run Trained Diffuser Policy with RViz2

Launch the policy node (stop Nav2's controller so only Diffuser publishes `/cmd_vel`):

```bash
ros2 launch diffuser_nav diffuser_nav.launch.py \
  mode:=infer \
  repo_root:=/path/to/diffuser-main \
  backend:=onnx \
  ddim_steps:=10 \
  control_mode:=actions
```

## 3. Wheeltec All-in-One Launch Files

### Deploy Diffuser Policy (Chassis + LiDAR + `slam_toolbox` + Policy + RViz2)
- **Physics-informed scoring** *(default)*:
  ```bash
  ros2 launch diffuser_nav wheeltec_diffuser.launch.py ddim_steps:=5 scoring_mode:=physics
  ```
- **Original scoring** *(baseline comparison)*:
  ```bash
  ros2 launch diffuser_nav wheeltec_diffuser.launch.py ddim_steps:=5 scoring_mode:=original
  ```
- Optional flags: `max_linear_vel:=0.15 max_angular_vel:=0.4 use_slam:=false use_camera:=true use_rviz:=false`

### Collect Real-World Dataset with Nav2 (Chassis + LiDAR + `slam_toolbox` + Nav2 + Collector + RViz2)
```bash
ros2 launch diffuser_nav wheeltec_collect_nav2.launch.py
```
Send goals with **2D Goal Pose** in RViz2; Nav2 drives the robot and successful episodes (`dist <= 0.45 m`) are appended to `data/mobile_robot_dataset.npz`.
