# Diffusion Mobile Robot Navigation

Goal-conditioned diffusion trajectory planner for mobile robot navigation in MuJoCo and ROS 2, featuring 48-beam planar LiDAR perception, deterministic DDIM acceleration, ONNX export for edge deployment (Jetson Orin Nano Super), and Nav2/slam_toolbox integration.

<p align="center">
  <img src="data/navigation_gui_demo.gif" width="48%" alt="MuJoCo Navigation GUI Demo" />
  <img src="data/diffusion_receding_horizon_rollout.png" width="44%" alt="Receding-Horizon Closed-Loop Rollout" />
</p>

## Overview

This repository adapts [Planning with Diffusion](https://diffusion-planning.github.io/) for planar mobile robot navigation (`MobileRobotNav-v0`):

- **Goal-Endpoint Conditioning**: `NavigationGoalDataset` and `apply_conditioning` pin the full 59-dimensional observation at $t=0$ (`[x, y, cos(theta), sin(theta), v, omega, goal_rel_x, goal_rel_y, goal_dist, goal_cos, goal_sin, lidar_0..47]`) and target world `(x, y)` at $t=127$, generating smooth 128-step trajectories without zero-padding artifacts.
- **48-Beam LiDAR Perception**: `MobileRobotEnv` simulates 48 ego-centric LiDAR rays (`7.5` degree spacing, `6.0 m` max range) and selects the safest trajectory among parallel candidate samples (`--n_candidates 4`) using LiDAR hit clearance.
- **Fast Inference (DDIM + ONNX)**: Deterministic DDIM (`ddim_sample_loop`) cuts denoising from 50 steps to 10 steps (`100%` closed-loop success across 5 test episodes in MuJoCo), and `data/temporal_unet.onnx` (`17.36 MB`) runs a single U-Net forward pass in `7.46 ms` on CPU.
- **ROS 2 Deployment (`ros2/diffuser_nav`)**: Includes `slam_toolbox` mapping, Nav2 trajectory collection into `data/mobile_robot_dataset.npz`, and real-time Diffuser policy inference with RViz2 path and LiDAR visualization.

<p align="center">
  <img src="data/dataset_sample_paths.png" width="45%" alt="A* Expert Dataset Trajectories" />
  <img src="data/diffusion_navigation_plans.png" width="45%" alt="Single-Shot Goal-Conditioned Plans" />
</p>

## Installation

```bash
conda env create -f environment.yml
conda activate diffuser
pip install -e .
```

## Training & Data Collection (MuJoCo)

Collect A* expert trajectories (`48` LiDAR rays, `3,000` episodes saved to `data/mobile_robot_dataset.npz`) and train the Temporal U-Net (`dim=64`, `dim_mults=(1, 2, 4)`, `horizon=128`, `n_diffusion_steps=50`):

```bash
python scripts/collect_navigation_data.py --num_episodes 3000 --max_path_length 320
python scripts/train.py --config config.navigation
```

## Evaluation & Visualization

Run single-shot or receding-horizon trajectory sampling:

```bash
python scripts/sample_navigation.py --n_samples 4 --output data/diffusion_navigation_plans.png
python scripts/sample_navigation.py --receding_horizon --output data/diffusion_receding_horizon_rollout.png
```

Run closed-loop MuJoCo simulation with interactive GUI or headless benchmarking:

```bash
# Interactive MuJoCo viewer with 10-step DDIM
python scripts/visualize_gui.py --episodes 5 --ddim --ddim_steps 10

# Headless evaluation + MP4 recording
python scripts/visualize_gui.py --headless --episodes 10 --ddim --ddim_steps 10 --save_video data/diffusion_sim_eval.mp4
```

## Optimization Benchmark

Run `python scripts/benchmark_optimization.py` to export `data/temporal_unet.onnx` and record metrics in `data/benchmark_results.json`. Measured on an NVIDIA GeForce GTX 1650 laptop and CPU:

| Configuration | Latency (ms) | Speedup vs DDPM | MuJoCo Success Rate |
| --- | --- | --- | --- |
| PyTorch DDPM (50 steps) | 1020.2 ms | 1.00x | 90.0% (9/10) |
| PyTorch DDIM (10 steps) | 214.1 ms | 4.76x | 100.0% (5/5) |
| PyTorch DDIM (5 steps) | 100.3 ms | 10.17x | - |
| PyTorch Warm-Start (4 steps) | 76.7 ms | 13.30x | 20.0% (1/5) |
| ONNX Runtime CPU (10-step DDIM est.) | 74.6 ms | 13.68x | - |
| ONNX Runtime CPU (5-step DDIM est.) | 37.3 ms | 27.35x | - |

## ROS 2 Package (`ros2/diffuser_nav`)

Build on Ubuntu / Jetson Orin Nano (ROS 2 Humble/Jazzy):

```bash
cd ~/ros2_ws/src
ln -s /path/to/diffuser-main/ros2/diffuser_nav .
cd ~/ros2_ws
colcon build --packages-select diffuser_nav
source install/setup.bash
```

1. **Map your environment (`slam_toolbox`)**:
   ```bash
   ros2 launch diffuser_nav mapping.launch.py use_sim_time:=false
   ros2 run nav2_map_server map_saver_cli -f ~/maps/my_map
   ```
2. **Collect Nav2 trajectories into `data/mobile_robot_dataset.npz`**:
   ```bash
   ros2 launch diffuser_nav diffuser_nav.launch.py mode:=collect dataset_path:=/path/to/diffuser-main/data/mobile_robot_dataset.npz
   ```
3. **Deploy the Diffuser policy on Wheeltec (all-in-one: chassis, LiDAR, `slam_toolbox`, policy, RViz2)**:
   - **Physics-informed scoring** *(default)*:
     ```bash
     ros2 launch diffuser_nav wheeltec_diffuser.launch.py ddim_steps:=5 scoring_mode:=physics
     ```
   - **Original scoring** *(baseline comparison)*:
     ```bash
     ros2 launch diffuser_nav wheeltec_diffuser.launch.py ddim_steps:=5 scoring_mode:=original
     ```
   - Optional overrides: `max_linear_vel:=0.15 max_angular_vel:=0.4 use_slam:=false use_rviz:=false`

4. **Collect real-world Nav2 episodes into `data/mobile_robot_dataset.npz` (all-in-one: chassis, LiDAR, `slam_toolbox`, Nav2, collector, RViz2)**:
   ```bash
   ros2 launch diffuser_nav wheeltec_collect_nav2.launch.py
   ```
   Use **2D Goal Pose** in RViz2; only successful episodes (`dist <= 0.45 m`) are appended to `data/mobile_robot_dataset.npz`.

5. **Standalone policy / collector launch** *(if bringing up robot & SLAM separately)*:
   ```bash
   ros2 launch diffuser_nav diffuser_nav.launch.py mode:=infer backend:=onnx ddim_steps:=5 scoring_mode:=physics
   ```
