import math
import os
import sys
import time
import numpy as np

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Twist, Point
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformException

from .obs_utils import (
    yaw_from_quaternion,
    resample_laserscan,
    build_observation,
    action_to_twist,
)


class _ONNXDiffuserRunner:
    """Lightweight ONNX Runtime DDIM runner (no full PyTorch training stack required)."""

    def __init__(self, onnx_path, obs_mins, obs_maxs, act_mins, act_maxs, n_timesteps=50, horizon=128):
        import onnxruntime as ort

        providers = ort.get_available_providers()
        preferred = [p for p in ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider'] if p in providers]
        self.sess = ort.InferenceSession(onnx_path, providers=preferred or ['CPUExecutionProvider'])
        self.obs_mins = np.asarray(obs_mins, dtype=np.float32)
        self.obs_maxs = np.asarray(obs_maxs, dtype=np.float32)
        self.act_mins = np.asarray(act_mins, dtype=np.float32)
        self.act_maxs = np.asarray(act_maxs, dtype=np.float32)
        self.action_dim = len(self.act_mins)
        self.obs_dim = len(self.obs_mins)
        self.transition_dim = self.action_dim + self.obs_dim
        self.horizon = horizon
        self.n_timesteps = n_timesteps

        # Cosine beta schedule matching diffuser.models.helpers.cosine_beta_schedule
        steps = n_timesteps + 1
        x = np.linspace(0, steps, steps, dtype=np.float64)
        alphas_cumprod = np.cos(((x / steps) + 0.008) / 1.008 * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = np.clip(1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), 0.0, 0.999)
        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0).astype(np.float32)

    def normalize_obs(self, obs):
        return 2.0 * (obs - self.obs_mins) / np.maximum(self.obs_maxs - self.obs_mins, 1e-6) - 1.0

    def unnormalize_obs(self, normed_obs):
        return 0.5 * (normed_obs + 1.0) * (self.obs_maxs - self.obs_mins) + self.obs_mins

    def unnormalize_act(self, normed_act):
        return 0.5 * (normed_act + 1.0) * (self.act_maxs - self.act_mins) + self.act_mins

    def _apply_conditioning(self, x, cond):
        for t_idx, val in cond.items():
            dim = val.shape[-1]
            x[:, t_idx, self.action_dim:self.action_dim + dim] = val
        return x

    def sample_ddim(self, obs, goal_xy, n_candidates=4, ddim_steps=10):
        normed_obs = np.repeat(self.normalize_obs(obs)[None, :], n_candidates, axis=0)
        normed_goal = (2.0 * (goal_xy[:2] - self.obs_mins[:2]) / np.maximum(self.obs_maxs[:2] - self.obs_mins[:2], 1e-6) - 1.0)
        normed_goal = np.repeat(normed_goal[None, :], n_candidates, axis=0)
        cond = {0: normed_obs.astype(np.float32), self.horizon - 1: normed_goal.astype(np.float32)}

        x = np.random.randn(n_candidates, self.horizon, self.transition_dim).astype(np.float32)
        x = self._apply_conditioning(x, cond)

        times = np.round(np.linspace(0, self.n_timesteps - 1, ddim_steps)).astype(np.int64)
        for i in reversed(range(len(times))):
            t_val = int(times[i])
            t_prev_val = int(times[i - 1]) if i > 0 else -1
            t_arr = np.full((n_candidates,), t_val, dtype=np.int64)

            x_recon = self.sess.run(['output'], {'x': x, 'timesteps': t_arr})[0]
            x_recon = np.clip(x_recon, -1.0, 1.0)
            x_recon = self._apply_conditioning(x_recon, cond)

            alpha_t = self.alphas_cumprod[t_val]
            alpha_t_prev = self.alphas_cumprod[t_prev_val] if t_prev_val >= 0 else 1.0
            eps = (x - math.sqrt(alpha_t) * x_recon) / math.sqrt(max(1.0 - alpha_t, 1e-8))
            dir_xt = math.sqrt(max(1.0 - alpha_t_prev, 0.0)) * eps
            x = math.sqrt(alpha_t_prev) * x_recon + dir_xt
            x = self._apply_conditioning(x, cond)

        acts = self.unnormalize_act(x[:, :, :self.action_dim])
        preds = self.unnormalize_obs(x[:, :, self.action_dim:])
        return acts, preds


class DiffuserPolicyNode(Node):
    """
    ROS 2 Diffuser policy deployment & RViz2 visualization node.
    Subscribes to /goal_pose (from RViz2 2D Goal Pose or scripts), /odom, and /scan,
    plans 128-step goal-conditioned trajectories using DDIM, publishes /cmd_vel,
    and visualizes planned + executed paths and 48-beam LiDAR in RViz2.
    """

    def __init__(self):
        super().__init__('diffuser_policy')

        self.declare_parameter('repo_root', '.')
        self.declare_parameter('backend', 'pytorch')
        self.declare_parameter('logdir', 'logs/MobileRobotNav-v0/diffusion/navigation_H128_T50')
        self.declare_parameter('onnx_path', 'data/temporal_unet.onnx')
        self.declare_parameter('dataset_path', 'data/mobile_robot_dataset.npz')
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('odom_topic', '/odom_combined')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('control_hz', 10.0)
        self.declare_parameter('plan_stride', 6)
        self.declare_parameter('ddim_steps', 10)
        self.declare_parameter('n_candidates', 4)
        self.declare_parameter('control_mode', 'actions')
        self.declare_parameter('waypoint_lookahead', 0.45)
        self.declare_parameter('n_lidar_beams', 48)
        self.declare_parameter('lidar_max_range', 6.0)
        self.declare_parameter('goal_threshold', 0.45)
        self.declare_parameter('max_linear_vel', 0.25)
        self.declare_parameter('max_angular_vel', 0.6)
        self.declare_parameter('auto_start_goal', False)
        self.declare_parameter('initial_goal_x', 2.5)
        self.declare_parameter('initial_goal_y', 2.5)

        repo_root = os.path.abspath(self.get_parameter('repo_root').value)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        self.backend = self.get_parameter('backend').value
        self.global_frame = self.get_parameter('global_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.control_hz = float(self.get_parameter('control_hz').value)
        self.plan_stride = int(self.get_parameter('plan_stride').value)
        self.ddim_steps = int(self.get_parameter('ddim_steps').value)
        self.n_candidates = int(self.get_parameter('n_candidates').value)
        self.control_mode = self.get_parameter('control_mode').value
        self.waypoint_lookahead = float(self.get_parameter('waypoint_lookahead').value)
        self.n_lidar_beams = int(self.get_parameter('n_lidar_beams').value)
        self.lidar_max_range = float(self.get_parameter('lidar_max_range').value)
        self.goal_threshold = float(self.get_parameter('goal_threshold').value)
        self.max_linear_vel = float(self.get_parameter('max_linear_vel').value)
        self.max_angular_vel = float(self.get_parameter('max_angular_vel').value)

        logdir = self._resolve(repo_root, self.get_parameter('logdir').value)
        onnx_path = self._resolve(repo_root, self.get_parameter('onnx_path').value)
        dataset_path = self._resolve(repo_root, self.get_parameter('dataset_path').value)

        self._load_policy(logdir, onnx_path, dataset_path)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.latest_odom = None
        self.latest_scan = None
        self.active_goal = None
        if bool(self.get_parameter('auto_start_goal').value):
            self.active_goal = np.array([
                float(self.get_parameter('initial_goal_x').value),
                float(self.get_parameter('initial_goal_y').value),
            ], dtype=np.float32)

        self.current_plan = None
        self.action_queue = []
        self._plan_step_count = 0
        self._wp_idx = 3
        self.executed_poses = []

        self.create_subscription(PoseStamped, self.get_parameter('goal_topic').value, self._goal_cb, 10)
        self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self._odom_cb, 20)
        self.create_subscription(LaserScan, self.get_parameter('scan_topic').value, self._scan_cb, 10)

        self.cmd_pub = self.create_publisher(Twist, self.get_parameter('cmd_vel_topic').value, 10)
        self.planned_path_pub = self.create_publisher(Path, '/diffuser/planned_path', 10)
        self.executed_path_pub = self.create_publisher(Path, '/diffuser/executed_path', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/diffuser/markers', 10)

        self.timer = self.create_timer(1.0 / self.control_hz, self._control_step)
        self.get_logger().info(
            f'DiffuserPolicyNode ready (backend={self.backend}, ddim_steps={self.ddim_steps}, '
            f'control_mode={self.control_mode}). Send a goal to {self.get_parameter("goal_topic").value}.'
        )

    @staticmethod
    def _resolve(root, path):
        return path if os.path.isabs(path) else os.path.join(root, path)

    def _load_policy(self, logdir, onnx_path, dataset_path):
        if self.backend == 'onnx':
            with np.load(dataset_path) as data:
                obs_arr = data['observations']
                act_arr = data['actions']
                obs_mins = np.min(obs_arr, axis=0)
                obs_maxs = np.max(obs_arr, axis=0)
                act_mins = np.min(act_arr, axis=0)
                act_maxs = np.max(act_arr, axis=0)
            self.onnx_runner = _ONNXDiffuserRunner(onnx_path, obs_mins, obs_maxs, act_mins, act_maxs)
            self.diffusion = None
            self.dataset = None
        else:
            import torch
            import diffuser.utils as utils

            self.torch = torch
            self.utils = utils
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model_config = utils.load_config(logdir, 'model_config.pkl')
            diffusion_config = utils.load_config(logdir, 'diffusion_config.pkl')
            dataset_config = utils.load_config(logdir, 'dataset_config.pkl')

            model = model_config()
            diffusion = diffusion_config(model)
            self.dataset = dataset_config()
            trainer = utils.Trainer(
                diffusion_model=diffusion,
                dataset=self.dataset,
                renderer=None,
                results_folder=logdir,
            )
            trainer.load('latest')
            self.diffusion = trainer.ema_model.to(self.device).eval()
            self.onnx_runner = None

    def _goal_cb(self, msg: PoseStamped):
        gx = float(msg.pose.position.x)
        gy = float(msg.pose.position.y)
        self.active_goal = np.array([gx, gy], dtype=np.float32)
        self.current_plan = None
        self.action_queue.clear()
        self._plan_step_count = 0
        self.executed_poses.clear()
        self.get_logger().info(f'Received new goal ({gx:.2f}, {gy:.2f})')

    def _odom_cb(self, msg: Odometry):
        self.latest_odom = msg

    def _scan_cb(self, msg: LaserScan):
        self.latest_scan = msg

    def _get_robot_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.global_frame, self.base_frame, rclpy.time.Time()
            )
            return (
                float(tf.transform.translation.x),
                float(tf.transform.translation.y),
                yaw_from_quaternion(tf.transform.rotation),
            )
        except TransformException:
            if self.latest_odom is None:
                return None
            p = self.latest_odom.pose.pose.position
            q = self.latest_odom.pose.pose.orientation
            return float(p.x), float(p.y), yaw_from_quaternion(q)

    def _score_candidate(self, pts, obs):
        x, y = float(obs[0]), float(obs[1])
        theta = math.atan2(float(obs[3]), float(obs[2]))
        lidar = obs[11:]
        angles = theta + np.linspace(0.0, 2.0 * np.pi, len(lidar), endpoint=False)
        valid = lidar < (self.lidar_max_range - 0.15)
        cost = 0.0
        near_pts = pts[:min(48, len(pts))]
        if np.any(valid):
            hits = np.stack([
                x + lidar[valid] * np.cos(angles[valid]),
                y + lidar[valid] * np.sin(angles[valid]),
            ], axis=-1)
            dists = np.linalg.norm(near_pts[:, None, :] - hits[None, :, :], axis=-1)
            viol = np.maximum(0.72 - np.min(dists, axis=1), 0.0)
            cost += 120.0 * float(np.sum(viol ** 2)) + 20.0 * float(np.max(viol))
        diffs = np.diff(near_pts, axis=0)
        cost += 2.0 * float(np.sum(diffs ** 2))
        return cost

    def _plan(self, obs):
        t0 = time.time()
        if self.backend == 'onnx':
            acts_batch, preds_batch = self.onnx_runner.sample_ddim(
                obs, self.active_goal, n_candidates=self.n_candidates, ddim_steps=self.ddim_steps
            )
        else:
            torch = self.torch
            normed_obs = self.dataset.normalizer(obs[None, :], 'observations')
            obs_cond = torch.tensor(normed_obs, device=self.device, dtype=torch.float32).repeat(self.n_candidates, 1)
            obs_norm = self.dataset.normalizer.normalizers['observations']
            normed_goal_xy = 2.0 * (self.active_goal[:2] - obs_norm.mins[:2]) / (obs_norm.maxs[:2] - obs_norm.mins[:2]) - 1.0
            goal_cond = torch.tensor(normed_goal_xy[None, :], device=self.device, dtype=torch.float32).repeat(self.n_candidates, 1)
            conditions = {0: obs_cond, self.diffusion.horizon - 1: goal_cond}
            shape = (self.n_candidates, self.diffusion.horizon, self.diffusion.transition_dim)
            with torch.no_grad():
                samples = self.diffusion.ddim_sample_loop(shape, conditions, n_ddim_steps=self.ddim_steps)
            trajs = self.utils.to_np(samples.trajectories)
            acts_batch = self.dataset.normalizer.unnormalize(trajs[:, :, :self.dataset.action_dim], 'actions')
            preds_batch = self.dataset.normalizer.unnormalize(trajs[:, :, self.dataset.action_dim:], 'observations')

        best_idx = 0
        if self.n_candidates > 1:
            best_cost = float('inf')
            for k in range(self.n_candidates):
                c = self._score_candidate(preds_batch[k, :, :2], obs)
                if c < best_cost:
                    best_cost = c
                    best_idx = k

        self.current_plan = preds_batch[best_idx]
        acts = acts_batch[best_idx]
        self.action_queue = [acts[i] for i in range(min(self.plan_stride, len(acts)))]
        self._plan_step_count = 0
        self._wp_idx = min(3, len(self.current_plan) - 1)
        self.get_logger().info(f'Replanned {len(acts)} steps in {(time.time() - t0)*1000:.1f} ms | dist={obs[8]:.2f} m')

    def _track_waypoints(self, obs):
        x, y = float(obs[0]), float(obs[1])
        theta = math.atan2(float(obs[3]), float(obs[2]))
        omega = float(obs[5])
        dist_goal = float(obs[8])
        robot_pos = np.array([x, y], dtype=np.float32)

        waypoints = self.current_plan[:, :2]
        while self._wp_idx < len(waypoints) - 1:
            if np.linalg.norm(robot_pos - waypoints[self._wp_idx]) < self.waypoint_lookahead:
                self._wp_idx += 1
            else:
                break

        vec = waypoints[self._wp_idx] - robot_pos
        desired_theta = math.atan2(vec[1], vec[0])
        angle_err = math.atan2(math.sin(desired_theta - theta), math.cos(desired_theta - theta))
        steer_cmd = float(np.clip(3.2 * angle_err - 0.35 * omega, -1.0, 1.0))
        speed = 0.95 if dist_goal > 0.8 else max(0.35, dist_goal / 0.8)
        min_fwd = 0.0 if abs(angle_err) > 1.05 else 0.15
        forward_cmd = float(np.clip(math.cos(angle_err) * speed, min_fwd, 1.0))
        self._plan_step_count += 1
        return np.array([forward_cmd, steer_cmd], dtype=np.float32)

    def _control_step(self):
        if self.active_goal is None or self.latest_odom is None or self.latest_scan is None:
            return

        pose = self._get_robot_pose()
        if pose is None:
            return
        x, y, theta = pose
        v_fwd = float(self.latest_odom.twist.twist.linear.x)
        omega = float(self.latest_odom.twist.twist.angular.z)
        lidar_48 = resample_laserscan(self.latest_scan, self.n_lidar_beams, self.lidar_max_range)
        obs = build_observation(x, y, theta, v_fwd, omega, self.active_goal[0], self.active_goal[1], lidar_48)
        self.executed_poses.append((x, y))

        if float(obs[8]) <= self.goal_threshold:
            self.cmd_pub.publish(Twist())
            self.get_logger().info(f'Goal reached ({obs[8]:.2f} m <= {self.goal_threshold:.2f} m). Stopping robot.')
            self._publish_rviz(x, y, theta, lidar_48)
            self.active_goal = None
            return

        need_replan = (
            self.current_plan is None
            or (self.control_mode == 'actions' and not self.action_queue)
            or (self.control_mode == 'waypoints' and self._plan_step_count >= self.plan_stride)
        )
        if need_replan:
            self._plan(obs)

        action = self._track_waypoints(obs) if self.control_mode == 'waypoints' else self.action_queue.pop(0)
        lin_v, ang_w = action_to_twist(action, self.max_linear_vel, self.max_angular_vel)
        cmd = Twist()
        cmd.linear.x = lin_v
        cmd.angular.z = ang_w
        self.cmd_pub.publish(cmd)
        self._publish_rviz(x, y, theta, lidar_48)

    def _publish_rviz(self, x, y, theta, lidar_48):
        now = self.get_clock().now().to_msg()

        if self.current_plan is not None:
            plan_msg = Path()
            plan_msg.header.stamp = now
            plan_msg.header.frame_id = self.global_frame
            for pt in self.current_plan:
                ps = PoseStamped()
                ps.header = plan_msg.header
                ps.pose.position.x = float(pt[0])
                ps.pose.position.y = float(pt[1])
                ps.pose.position.z = 0.05
                ps.pose.orientation.w = 1.0
                plan_msg.poses.append(ps)
            self.planned_path_pub.publish(plan_msg)

        exec_msg = Path()
        exec_msg.header.stamp = now
        exec_msg.header.frame_id = self.global_frame
        for ex, ey in self.executed_poses:
            ps = PoseStamped()
            ps.header = exec_msg.header
            ps.pose.position.x = float(ex)
            ps.pose.position.y = float(ey)
            ps.pose.position.z = 0.03
            ps.pose.orientation.w = 1.0
            exec_msg.poses.append(ps)
        self.executed_path_pub.publish(exec_msg)

        markers = MarkerArray()
        goal_m = Marker()
        goal_m.header = exec_msg.header
        goal_m.ns = 'diffuser_goal'
        goal_m.id = 0
        goal_m.type = Marker.SPHERE
        goal_m.action = Marker.ADD
        goal_m.pose.position.x = float(self.active_goal[0])
        goal_m.pose.position.y = float(self.active_goal[1])
        goal_m.pose.position.z = 0.15
        goal_m.pose.orientation.w = 1.0
        goal_m.scale.x = goal_m.scale.y = goal_m.scale.z = 0.35
        goal_m.color.g = 1.0
        goal_m.color.a = 0.9
        markers.markers.append(goal_m)

        rays = Marker()
        rays.header = exec_msg.header
        rays.ns = 'diffuser_lidar_48'
        rays.id = 1
        rays.type = Marker.LINE_LIST
        rays.action = Marker.ADD
        rays.scale.x = 0.015
        rays.color.r = 0.1
        rays.color.g = 0.85
        rays.color.b = 1.0
        rays.color.a = 0.55
        angles = theta + np.linspace(0.0, 2.0 * np.pi, self.n_lidar_beams, endpoint=False)
        for d, ang in zip(lidar_48, angles):
            rays.points.append(Point(x=float(x), y=float(y), z=0.20))
            rays.points.append(Point(x=float(x + d * math.cos(ang)), y=float(y + d * math.sin(ang)), z=0.20))
        markers.markers.append(rays)
        self.marker_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = DiffuserPolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cmd_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
