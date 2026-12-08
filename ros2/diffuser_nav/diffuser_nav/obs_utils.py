import math
import os
import shutil
import numpy as np


def yaw_from_quaternion(q):
    """Extract planar yaw (rad) from a geometry_msgs/Quaternion-like object."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def resample_laserscan(scan_msg, n_beams=48, max_range=6.0):
    """
    Resample an arbitrary ROS 2 sensor_msgs/LaserScan into n_beams ego-centric
    ranges uniformly spaced over [0, 2*pi) with beam 0 pointing straight ahead.
    """
    raw = np.asarray(scan_msg.ranges, dtype=np.float32)
    n_raw = len(raw)
    if n_raw == 0:
        return np.full(n_beams, max_range, dtype=np.float32)

    valid_min = max(0.02, float(scan_msg.range_min))
    valid_max = min(float(max_range), float(scan_msg.range_max)) if scan_msg.range_max > 0 else float(max_range)

    # Replace inf / nan / out-of-range readings with max_range
    clean = np.where(
        np.isfinite(raw) & (raw >= valid_min) & (raw <= valid_max),
        raw,
        float(max_range),
    ).astype(np.float32)

    raw_angles = float(scan_msg.angle_min) + np.arange(n_raw, dtype=np.float32) * float(scan_msg.angle_increment)
    raw_angles = np.mod(raw_angles, 2.0 * np.pi)

    target_angles = np.linspace(0.0, 2.0 * np.pi, n_beams, endpoint=False, dtype=np.float32)
    half_bin = np.pi / float(n_beams)

    out = np.full(n_beams, float(max_range), dtype=np.float32)
    for i, ang in enumerate(target_angles):
        diff = np.abs(np.arctan2(np.sin(raw_angles - ang), np.cos(raw_angles - ang)))
        mask = diff <= half_bin
        if np.any(mask):
            out[i] = float(np.min(clean[mask]))
        else:
            nearest = int(np.argmin(diff))
            if diff[nearest] < 2.5 * half_bin:
                out[i] = float(clean[nearest])
    return np.clip(out, 0.0, float(max_range)).astype(np.float32)


def build_observation(x, y, theta, v_forward, omega, goal_x, goal_y, lidar_beams):
    """
    Build the 59-dim observation vector matching MobileRobotEnv._get_obs():
      [x, y, cos_th, sin_th, v_forward, omega,
       goal_rel_x, goal_rel_y, goal_dist, goal_cos, goal_sin,
       lidar_0..lidar_{n_beams-1}]
    """
    cos_th = math.cos(theta)
    sin_th = math.sin(theta)
    dx = float(goal_x) - float(x)
    dy = float(goal_y) - float(y)

    goal_rel_x = cos_th * dx + sin_th * dy
    goal_rel_y = -sin_th * dx + cos_th * dy
    goal_dist = math.hypot(dx, dy)
    goal_rel_ang = math.atan2(goal_rel_y, goal_rel_x)

    n_beams = len(lidar_beams)
    obs = np.empty(11 + n_beams, dtype=np.float32)
    obs[0] = float(x)
    obs[1] = float(y)
    obs[2] = cos_th
    obs[3] = sin_th
    obs[4] = float(v_forward)
    obs[5] = float(omega)
    obs[6] = goal_rel_x
    obs[7] = goal_rel_y
    obs[8] = goal_dist
    obs[9] = math.cos(goal_rel_ang)
    obs[10] = math.sin(goal_rel_ang)
    obs[11:] = np.asarray(lidar_beams, dtype=np.float32)
    return obs


def twist_to_action(linear_x, angular_z, max_linear_vel=1.0, max_angular_vel=2.0):
    """Normalize physical Twist velocities into Diffuser [-1, 1] action space."""
    a_v = float(np.clip(linear_x / max(max_linear_vel, 1e-4), -1.0, 1.0))
    a_w = float(np.clip(angular_z / max(max_angular_vel, 1e-4), -1.0, 1.0))
    return np.array([a_v, a_w], dtype=np.float32)


def action_to_twist(action, max_linear_vel=1.0, max_angular_vel=2.0):
    """Scale Diffuser [-1, 1] action into physical (linear_x, angular_z)."""
    v = float(np.clip(action[0], -1.0, 1.0)) * float(max_linear_vel)
    w = float(np.clip(action[1], -1.0, 1.0)) * float(max_angular_vel)
    return v, w


def append_episodes_to_npz(dataset_path, episodes):
    """
    Append a list of episode dicts ({observations, actions, rewards, terminals, timeouts})
    to an existing Diffuser .npz dataset, or create a new one if absent.
    """
    if not episodes:
        return 0

    new_obs = np.concatenate([ep['observations'] for ep in episodes], axis=0).astype(np.float32)
    new_act = np.concatenate([ep['actions'] for ep in episodes], axis=0).astype(np.float32)
    new_rew = np.concatenate([np.asarray(ep['rewards']).reshape(-1) for ep in episodes], axis=0).astype(np.float32)
    new_term = np.concatenate([np.asarray(ep['terminals']).reshape(-1) for ep in episodes], axis=0).astype(bool)
    new_to = np.concatenate([np.asarray(ep['timeouts']).reshape(-1) for ep in episodes], axis=0).astype(bool)

    if os.path.exists(dataset_path):
        backup_path = dataset_path.replace('.npz', '_pre_ros2_backup.npz')
        if not os.path.exists(backup_path):
            shutil.copy2(dataset_path, backup_path)

        with np.load(dataset_path) as data:
            if data['observations'].shape[1] != new_obs.shape[1]:
                raise ValueError(
                    f"Observation dim mismatch: dataset has {data['observations'].shape[1]}, "
                    f"new data has {new_obs.shape[1]}"
                )
            if data['rewards'].ndim == 2:
                new_rew = new_rew[:, None]
                new_term = new_term[:, None]
                new_to = new_to[:, None]
            obs_arr = np.concatenate([data['observations'], new_obs], axis=0)
            act_arr = np.concatenate([data['actions'], new_act], axis=0)
            rew_arr = np.concatenate([data['rewards'], new_rew], axis=0)
            term_arr = np.concatenate([data['terminals'], new_term], axis=0)
            to_arr = np.concatenate([data['timeouts'], new_to], axis=0)
    else:
        os.makedirs(os.path.dirname(os.path.abspath(dataset_path)), exist_ok=True)
        obs_arr, act_arr, rew_arr, term_arr, to_arr = new_obs, new_act, new_rew, new_term, new_to

    np.savez_compressed(
        dataset_path,
        observations=obs_arr,
        actions=act_arr,
        rewards=rew_arr,
        terminals=term_arr,
        timeouts=to_arr,
    )
    return len(new_obs)
