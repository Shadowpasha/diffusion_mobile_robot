import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import argparse
import numpy as np
import torch
import mujoco
import mujoco.viewer
import imageio

from diffuser import utils
from diffuser.environments.mobile_robot import MobileRobotEnv, NavigationExpertPolicy
from diffuser.sampling import AnalyticalNavigationGuide, n_step_guided_p_sample


def add_sphere(scene, pos, radius=0.04, rgba=[0.1, 0.8, 1.0, 0.9]):
    """Adds a visual sphere to an mjvScene."""
    if scene.ngeom >= scene.maxgeom:
        return
    geom = scene.geoms[scene.ngeom]
    mat = np.eye(3).flatten()
    size = np.array([radius, radius, radius])
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        size,
        np.array(pos, dtype=np.float64),
        mat,
        np.array(rgba, dtype=np.float32)
    )
    scene.ngeom += 1


def add_capsule(scene, p1, p2, radius=0.015, rgba=[0.1, 0.9, 0.2, 0.7]):
    """Adds an oriented visual cylinder/capsule between two 3D points in an mjvScene."""
    if scene.ngeom >= scene.maxgeom:
        return
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    diff = p2 - p1
    length = float(np.linalg.norm(diff))
    if length < 1e-5:
        return
    mid = 0.5 * (p1 + p2)
    z = diff / length
    if abs(z[0]) < 0.9:
        x = np.cross([1.0, 0.0, 0.0], z)
    else:
        x = np.cross([0.0, 1.0, 0.0], z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.column_stack([x, y, z]).flatten()
    size = np.array([radius, length * 0.5, 0.0])
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        size,
        mid,
        mat,
        np.array(rgba, dtype=np.float32)
    )
    scene.ngeom += 1


def draw_visual_overlays(
    scene,
    env,
    obs,
    current_plan=None,
    show_lidar=True,
    show_path=True,
):
    """
    Renders visual debug overlays into a MuJoCo scene:
    1. Active 2D LiDAR range perception beams (green for open space, orange/red for hits).
    2. Planned 32-step trajectory from the Diffuser model (cyan path with waypoint markers).
    """
    x = float(env.data.qpos[0])
    y = float(env.data.qpos[1])
    theta = float(env.data.qpos[2])

    # 1. Visualize 2D LiDAR beams
    if show_lidar and len(obs) >= 11 + env.n_lidar_beams:
        p_origin = np.array([x, y, 0.20], dtype=np.float64)
        ranges = obs[11:11 + env.n_lidar_beams]
        for i in range(len(ranges)):
            ang = theta + env._lidar_angles[i]
            d = float(ranges[i])
            hit = d < (env.lidar_max_range - 0.05)
            p_end = p_origin + np.array([d * np.cos(ang), d * np.sin(ang), 0.0], dtype=np.float64)

            if hit:
                # Obstacle or wall contact: warm orange ray with glowing red contact point
                add_capsule(scene, p_origin, p_end, radius=0.007, rgba=[1.0, 0.35, 0.05, 0.75])
                add_sphere(scene, p_end, radius=0.028, rgba=[1.0, 0.15, 0.0, 0.95])
            else:
                # Clear ray: semi-transparent green
                add_capsule(scene, p_origin, p_end, radius=0.004, rgba=[0.1, 0.85, 0.3, 0.25])

    # 2. Visualize Diffuser Planned Trajectory
    if show_path and current_plan is not None and len(current_plan) > 0:
        prev_p = np.array([x, y, 0.12], dtype=np.float64)
        horizon = len(current_plan)
        for t in range(horizon):
            pt_x = float(current_plan[t, 0])
            pt_y = float(current_plan[t, 1])
            curr_p = np.array([pt_x, pt_y, 0.12], dtype=np.float64)

            # Progressive color gradient along the horizon from bright cyan to deep blue
            alpha = max(0.25, 0.85 * (1.0 - 0.5 * (t / horizon)))
            col_capsule = [0.0, 0.8, 1.0, alpha]

            add_capsule(scene, prev_p, curr_p, radius=0.014, rgba=col_capsule)

            # Waypoint markers
            if (t + 1) % 4 == 0 or t == horizon - 1:
                is_endpoint = (t == horizon - 1)
                radius_wp = 0.038 if is_endpoint else 0.022
                col_wp = [1.0, 0.8, 0.0, 0.95] if is_endpoint else [0.2, 0.9, 1.0, 0.85]
                add_sphere(scene, curr_p, radius=radius_wp, rgba=col_wp)

            prev_p = curr_p


class DiffusionPolicy:
    """
    Receding-horizon navigation policy using trained Diffuser model.
    Conditions on current observation (t=0) and fixed goal position (t=H-1),
    generating waypoints/actions and replanning every `plan_stride` steps.
    """
    def __init__(
        self,
        logdir='logs/MobileRobotNav-v0/diffusion/navigation_H128_T50',
        epoch='latest',
        plan_stride=6,
        guided=False,
        guide_scale=0.05,
        n_guide_steps=2,
        tie_endpoint=True,
        control_mode='actions',
        waypoint_lookahead=0.45,
        n_candidates=8,
        use_ddim=False,
        ddim_steps=10,
        use_warm_start=False,
        warm_start_step=12,
        warm_steps=4,
        scoring_mode='physics_informed',
        device=None,
    ):
        if scoring_mode not in ('original', 'physics_informed'):
            raise ValueError(f"Unsupported scoring_mode: {scoring_mode!r}. Expected 'original' or 'physics_informed'.")
        self.scoring_mode = scoring_mode
        self.plan_stride = plan_stride
        self.guided = guided
        self.guide_scale = guide_scale
        self.n_guide_steps = n_guide_steps
        self.tie_endpoint = tie_endpoint
        self.control_mode = control_mode
        self.waypoint_lookahead = waypoint_lookahead
        self.n_candidates = max(1, int(n_candidates))
        self.use_ddim = use_ddim
        self.ddim_steps = ddim_steps
        self.use_warm_start = use_warm_start
        self.warm_start_step = warm_start_step
        self.warm_steps = warm_steps
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dt = 0.1
        self.action_queue = []
        self.current_plan = None
        self.current_raw_traj = None
        self.current_goal = None
        self.current_obstacles = None
        self._plan_step_count = 0
        self._wp_idx = 1

        print(f'[ DiffusionPolicy ] Loading checkpoint from {logdir} (epoch: {epoch}) on {self.device}...')
        model_config = utils.load_config(logdir, 'model_config.pkl')
        diffusion_config = utils.load_config(logdir, 'diffusion_config.pkl')
        dataset_config = utils.load_config(logdir, 'dataset_config.pkl')

        self.model = model_config()
        self.diffusion = diffusion_config(self.model)
        self.dataset = dataset_config()

        trainer = utils.Trainer(
            diffusion_model=self.diffusion,
            dataset=self.dataset,
            renderer=None,
            results_folder=logdir,
        )

        if epoch == 'latest' and not os.path.exists(os.path.join(logdir, 'state_latest.pt')):
            import glob, re
            pts = glob.glob(os.path.join(logdir, 'state_*.pt'))
            steps = []
            for p in pts:
                m = re.search(r'state_(\d+)\.pt', os.path.basename(p))
                if m:
                    steps.append(int(m.group(1)))
            epoch = max(steps) if steps else 0

        trainer.load(epoch)
        self.diffusion = trainer.ema_model
        self.diffusion.to(self.device)
        self.diffusion.eval()

        self.guide = None
        if self.guided:
            self.guide = AnalyticalNavigationGuide(
                normalizer=self.dataset.normalizer,
                action_dim=self.dataset.action_dim,
                safe_margin=0.98,
                w_goal=3.0,
                w_obs=8.0,
                w_wall=4.0,
                w_smooth=0.8,
                w_physics=2.0,
            ).to(self.device)

        print(f'[ DiffusionPolicy ] Ready on {self.device} (Guided: {self.guided}, Tie Endpoint: {self.tie_endpoint}, Mode: {self.control_mode}).')

    def reset(self, goal=None, obstacles=None):
        self.action_queue.clear()
        self.current_plan = None
        self.current_raw_traj = None
        self._plan_step_count = 0
        self._wp_idx = 1
        if goal is not None:
            self.current_goal = np.array(goal, dtype=np.float32)
        if obstacles is not None:
            self.current_obstacles = np.array(obstacles, dtype=np.float32)
        if self.guided and self.guide is not None:
            self.guide.set_targets(goal=self.current_goal, obstacles=self.current_obstacles)

    def _score_candidate_plan_original(self, pts, obs):
        """Original candidate scoring: LiDAR obstacle hits, arena bounds, and xy smoothness."""
        pts = np.asarray(pts, dtype=np.float32)[:, :2]
        x, y = float(obs[0]), float(obs[1])
        theta = np.arctan2(float(obs[3]), float(obs[2]))
        lidar = obs[11:]
        n_beams = len(lidar)
        angles = theta + np.linspace(0, 2 * np.pi, n_beams, endpoint=False)
        max_range = max(float(np.max(lidar)), 1.0)
        valid = lidar < (max_range - 0.15)
        cost = 0.0

        near_pts = pts[:min(48, len(pts))]
        if np.any(valid):
            hits = np.stack([
                x + lidar[valid] * np.cos(angles[valid]),
                y + lidar[valid] * np.sin(angles[valid]),
            ], axis=-1)
            dists = np.linalg.norm(near_pts[:, None, :] - hits[None, :, :], axis=-1)
            min_surface_dist = np.min(dists, axis=1)
            # Robot enclosing radius is 0.44m; penalize predicted positions within 0.72m of any LiDAR hit
            clearance_violation = np.maximum(0.72 - min_surface_dist, 0.0)
            cost += 120.0 * float(np.sum(clearance_violation ** 2)) + 20.0 * float(np.max(clearance_violation))

        wall_violation = np.maximum(np.abs(near_pts) - 3.55, 0.0)
        cost += 50.0 * float(np.sum(wall_violation ** 2))

        diffs = np.diff(near_pts, axis=0)
        cost += 2.0 * float(np.sum(diffs ** 2))
        return cost

    def _score_candidate_plan(self, pts, obs, acts=None):
        if self.scoring_mode == 'original':
            return self._score_candidate_plan_original(pts, obs)
        return self._score_candidate_plan_physics(pts, obs, acts=acts)

    def _rollout_actions(self, obs, acts, n_steps=24):
        """
        Roll out predicted actions (a_v, a_omega) through an analytical 2D non-holonomic
        unicycle model calibrated to MobileRobotEnv dynamics.
        """
        n_roll = min(int(n_steps), len(acts))
        x = float(obs[0])
        y = float(obs[1])
        th = float(np.arctan2(float(obs[3]), float(obs[2])))
        vf = float(obs[4])
        om = float(obs[5])

        substeps = 5
        dt_s = self.dt / substeps
        roll_pos = np.empty((n_roll, 2), dtype=np.float32)
        roll_vel = np.empty(n_roll, dtype=np.float32)

        for t in range(n_roll):
            av = float(np.clip(acts[t, 0], -1.0, 1.0))
            aw = float(np.clip(acts[t, 1], -1.0, 1.0))
            for _ in range(substeps):
                vf = vf + dt_s * (1.85 * av - 1.25 * vf)
                om = om + dt_s * (18.0 * aw - 21.0 * om)
                th = th + dt_s * om
                x = x + dt_s * vf * np.cos(th)
                y = y + dt_s * vf * np.sin(th)
            roll_pos[t, 0] = x
            roll_pos[t, 1] = y
            roll_vel[t] = vf
        return roll_pos, roll_vel

    def _score_candidate_plan_physics(self, pts, obs, acts=None):
        """
        Score a candidate trajectory using a physics-informed loss combining:
        1. Collision-free safety (swept-segment LiDAR clearance with velocity-aware
           braking margin, known obstacle centers, and arena wall bounds).
        2. Non-holonomic kinematic & dynamic feasibility (initial-state continuity,
           zero lateral slip, forward/yaw ODE residuals, and acceleration/jerk smoothness).
        3. Fast convergence speed (time-averaged & terminal goal distance, near-horizon
           progress, and path-efficiency / anti-meandering penalty).

        Supports both full observation trajectories (H, obs_dim) and legacy (H, 2) xy paths.
        """
        pts = np.asarray(pts, dtype=np.float32)
        pos = pts[:, :2]
        has_full_state = (pts.ndim == 2 and pts.shape[1] >= 6)

        x, y = float(obs[0]), float(obs[1])
        theta = np.arctan2(float(obs[3]), float(obs[2]))
        lidar = obs[11:]
        n_beams = len(lidar)
        angles = theta + np.linspace(0, 2 * np.pi, n_beams, endpoint=False)
        max_range = max(float(np.max(lidar)), 1.0)
        valid = lidar < (max_range - 0.15)
        cost = 0.0

        n_near = min(48, len(pos))
        near_pos = pos[:n_near]

        # Swept-segment sample points (waypoints + midpoints) to prevent obstacle tunneling
        if n_near > 1:
            mid_pos = 0.5 * (near_pos[:-1] + near_pos[1:])
            swept_pos = np.concatenate([near_pos, mid_pos], axis=0)
        else:
            swept_pos = near_pos

        # 1. Collision-free safety loss (LiDAR hits + velocity-aware braking margin)
        if np.any(valid):
            hits = np.stack([
                x + lidar[valid] * np.cos(angles[valid]),
                y + lidar[valid] * np.sin(angles[valid]),
            ], axis=-1)
            dists = np.linalg.norm(swept_pos[:, None, :] - hits[None, :, :], axis=-1)
            min_surface_dist = np.min(dists, axis=1)

            # Robot enclosing radius is 0.44m; base safe clearance 0.72m + braking margin
            if has_full_state:
                v_near = np.abs(pts[:n_near, 4])
                v_mid = 0.5 * (v_near[:-1] + v_near[1:]) if n_near > 1 else np.empty(0, dtype=np.float32)
                v_swept = np.concatenate([v_near, v_mid], axis=0)
                safe_dist = 0.72 + np.minimum(0.12 * v_swept, 0.25)
            else:
                safe_dist = 0.72

            clearance_violation = np.maximum(safe_dist - min_surface_dist, 0.0)
            cost += 150.0 * float(np.sum(clearance_violation ** 2)) + 30.0 * float(np.max(clearance_violation))

        # Complement LiDAR with known obstacle centers (handles occluded back-faces)
        if self.current_obstacles is not None and len(self.current_obstacles) > 0:
            obs_centers = np.asarray(self.current_obstacles, dtype=np.float32)
            dists_obs = np.linalg.norm(swept_pos[:, None, :] - obs_centers[None, :, :], axis=-1)
            # Physical contact radius = 0.35 + 0.44 = 0.79m; enforce 0.98m safe clearance
            center_violation = np.maximum(0.98 - dists_obs, 0.0)
            cost += 180.0 * float(np.sum(center_violation ** 2)) + 45.0 * float(np.max(center_violation))

            # Discrete-time Control Barrier Function (CBF) penalty on fast approach toward obstacles
            if n_near > 1:
                r_cbf = 1.02
                alpha_cbf = 0.25
                d2 = np.sum((near_pos[:, None, :] - obs_centers[None, :, :]) ** 2, axis=-1)
                h = d2 - (r_cbf ** 2)
                cbf_viol = np.maximum(-(h[1:] - (1.0 - alpha_cbf) * h[:-1]), 0.0)
                cost += 15.0 * float(np.sum(cbf_viol ** 2))

        wall_violation = np.maximum(np.abs(near_pos) - 3.45, 0.0)
        cost += 60.0 * float(np.sum(wall_violation ** 2)) + 15.0 * float(np.max(wall_violation))

        # Action-rollout verification: ensure the actual executed actions stay safe & match the plan
        if acts is not None and len(acts) > 1:
            roll_pos, roll_vel = self._rollout_actions(obs, acts, n_steps=min(24, n_near))
            n_roll = len(roll_pos)
            roll_swept = np.concatenate([roll_pos, 0.5 * (roll_pos[:-1] + roll_pos[1:])], axis=0) if n_roll > 1 else roll_pos

            if np.any(valid):
                r_dists = np.linalg.norm(roll_swept[:, None, :] - hits[None, :, :], axis=-1)
                r_min_dist = np.min(r_dists, axis=1)
                r_v = np.abs(roll_vel)
                r_vmid = 0.5 * (r_v[:-1] + r_v[1:]) if n_roll > 1 else np.empty(0, dtype=np.float32)
                r_vswept = np.concatenate([r_v, r_vmid], axis=0)
                r_safe = 0.74 + np.minimum(0.14 * r_vswept, 0.25)
                r_viol = np.maximum(r_safe - r_min_dist, 0.0)
                cost += 200.0 * float(np.sum(r_viol ** 2)) + 40.0 * float(np.max(r_viol))

            if self.current_obstacles is not None and len(self.current_obstacles) > 0:
                r_obs_dists = np.linalg.norm(roll_swept[:, None, :] - obs_centers[None, :, :], axis=-1)
                r_obs_viol = np.maximum(0.98 - r_obs_dists, 0.0)
                cost += 220.0 * float(np.sum(r_obs_viol ** 2)) + 50.0 * float(np.max(r_obs_viol))

                if n_roll > 1:
                    r_d2 = np.sum((roll_pos[:, None, :] - obs_centers[None, :, :]) ** 2, axis=-1)
                    r_h = r_d2 - (1.02 ** 2)
                    r_cbf_viol = np.maximum(-(r_h[1:] - 0.75 * r_h[:-1]), 0.0)
                    cost += 20.0 * float(np.sum(r_cbf_viol ** 2))

            r_wall_viol = np.maximum(np.abs(roll_pos) - 3.45, 0.0)
            cost += 80.0 * float(np.sum(r_wall_viol ** 2))

            # Penalize divergence between action rollout and planned xy trajectory
            if n_near > 1:
                plan_ref = near_pos[1:n_roll + 1] if len(near_pos) > n_roll else near_pos[:n_roll]
                m = min(len(roll_pos), len(plan_ref))
                if m > 0:
                    roll_mismatch = np.sum((roll_pos[:m] - plan_ref[:m]) ** 2, axis=-1)
                    cost += 20.0 * float(np.mean(roll_mismatch))

        # 2. Physics-informed non-holonomic kinematic & dynamic feasibility loss
        dp = np.diff(near_pos, axis=0) if n_near > 1 else np.zeros((0, 2), dtype=np.float32)
        if has_full_state and n_near > 1:
            cos_th = pts[:n_near, 2]
            sin_th = pts[:n_near, 3]
            v_fwd = pts[:n_near, 4]
            omega = pts[:n_near, 5]

            # Initial-state continuity with current observation
            init_pos_err = float(np.sum((near_pos[0] - obs[:2]) ** 2))
            init_head_err = float((cos_th[0] - obs[2]) ** 2 + (sin_th[0] - obs[3]) ** 2)
            cost += 25.0 * init_pos_err + 10.0 * init_head_err

            # Non-holonomic zero-lateral-slip & unicycle velocity ODE residual
            c_prev = cos_th[:-1]
            s_prev = sin_th[:-1]
            lat_slip = -dp[:, 0] * s_prev + dp[:, 1] * c_prev
            fwd_disp = dp[:, 0] * c_prev + dp[:, 1] * s_prev
            vel_residual = fwd_disp - v_fwd[:-1] * self.dt

            # Signed heading increment dtheta = atan2(sin(th[t+1]-th[t]), cos(th[t+1]-th[t]))
            sin_dth = sin_th[1:] * c_prev - cos_th[1:] * s_prev
            cos_dth = cos_th[1:] * c_prev + sin_th[1:] * s_prev
            dtheta = np.arctan2(sin_dth, cos_dth)
            omega_residual = dtheta - omega[:-1] * self.dt

            cost += 80.0 * float(np.sum(lat_slip ** 2))
            cost += 40.0 * float(np.sum(vel_residual ** 2))
            cost += 20.0 * float(np.sum(omega_residual ** 2))

            # Dynamic smoothness: linear/angular acceleration & control smoothness
            dv = np.diff(v_fwd)
            domega = np.diff(omega)
            cost += 1.5 * float(np.sum(dv ** 2)) + 0.8 * float(np.sum(domega ** 2))

        if len(dp) > 0:
            cost += 2.0 * float(np.sum(dp ** 2))
        if n_near > 2:
            ddp = np.diff(near_pos, n=2, axis=0)
            cost += 8.0 * float(np.sum(ddp ** 2))
        if acts is not None and len(acts) > 1:
            da = np.diff(acts[:n_near], axis=0)
            cost += 1.0 * float(np.sum(da ** 2))

        # 3. Fast convergence speed loss (goal progress & path efficiency)
        goal = self.current_goal
        if goal is None and len(obs) >= 8:
            cos_0, sin_0 = float(obs[2]), float(obs[3])
            gx = x + cos_0 * float(obs[6]) - sin_0 * float(obs[7])
            gy = y + sin_0 * float(obs[6]) + cos_0 * float(obs[7])
            goal = np.array([gx, gy], dtype=np.float32)

        if goal is not None and len(pos) > 0:
            goal_dists = np.linalg.norm(pos - goal[None, :], axis=-1)
            n_prog = min(24, len(pos))
            d0 = float(np.linalg.norm(obs[:2] - goal))
            progress = d0 - float(goal_dists[n_prog - 1])
            arc_len = float(np.sum(np.linalg.norm(np.diff(pos[:n_prog], axis=0), axis=-1))) if n_prog > 1 else 0.0
            excess_len = max(arc_len - max(progress, 0.0), 0.0)

            cost += 4.0 * float(np.mean(goal_dists))
            cost += 6.0 * float(goal_dists[n_prog - 1])
            cost += 4.0 * float(goal_dists[-1])
            cost += 2.5 * excess_len

        return cost

    def _track_waypoints(self, obs):
        x, y = float(obs[0]), float(obs[1])
        cos_th, sin_th = float(obs[2]), float(obs[3])
        theta = np.arctan2(sin_th, cos_th)
        omega = float(obs[5])
        dist_goal = float(obs[8])
        robot_pos = np.array([x, y], dtype=np.float32)

        waypoints = self.current_plan[:, :2]
        while self._wp_idx < len(waypoints) - 1:
            if np.linalg.norm(robot_pos - waypoints[self._wp_idx]) < self.waypoint_lookahead:
                self._wp_idx += 1
            else:
                break

        target_pt = waypoints[self._wp_idx]
        vec = target_pt - robot_pos
        desired_theta = np.arctan2(vec[1], vec[0])
        angle_err = np.arctan2(np.sin(desired_theta - theta), np.cos(desired_theta - theta))

        steer_cmd = np.clip(3.2 * angle_err - 0.35 * omega, -1.0, 1.0)
        speed = 0.95 if dist_goal > 0.8 else max(0.35, dist_goal / 0.8)
        min_fwd = 0.0 if abs(angle_err) > 1.05 else 0.15
        forward_cmd = np.clip(np.cos(angle_err) * speed, min_fwd, 1.0)
        self._plan_step_count += 1
        return np.array([forward_cmd, steer_cmd], dtype=np.float32)

    def act(self, obs, goal=None, obstacles=None):
        need_replan = (
            self.current_plan is None
            or (self.control_mode == 'actions' and not self.action_queue)
            or (self.control_mode == 'waypoints' and self._plan_step_count >= self.plan_stride)
        )
        if need_replan:
            t0 = time.time()
            if goal is not None:
                self.current_goal = np.array(goal, dtype=np.float32)
            if obstacles is not None:
                self.current_obstacles = np.array(obstacles, dtype=np.float32)

            # Recover world goal from ego-centric observation if not provided
            if self.current_goal is None and len(obs) >= 8:
                x, y = float(obs[0]), float(obs[1])
                cos_th, sin_th = float(obs[2]), float(obs[3])
                goal_rel_x, goal_rel_y = float(obs[6]), float(obs[7])
                gx = x + cos_th * goal_rel_x - sin_th * goal_rel_y
                gy = y + sin_th * goal_rel_x + cos_th * goal_rel_y
                self.current_goal = np.array([gx, gy], dtype=np.float32)

            if self.guided and self.guide is not None:
                self.guide.set_targets(goal=self.current_goal, obstacles=self.current_obstacles)

            batch_size = self.n_candidates
            normed_obs = self.dataset.normalizer(obs[None, :], 'observations')
            obs_cond = torch.tensor(normed_obs, device=self.device, dtype=torch.float32).repeat(batch_size, 1)
            conditions = {0: obs_cond}

            # Endpoint tying: pin terminal (x, y) directly to the goal position
            if self.tie_endpoint and self.current_goal is not None:
                obs_norm = self.dataset.normalizer.normalizers['observations']
                mins_xy = obs_norm.mins[:2]
                maxs_xy = obs_norm.maxs[:2]
                normed_goal_xy = 2.0 * (self.current_goal[:2] - mins_xy) / (maxs_xy - mins_xy) - 1.0
                goal_cond = torch.tensor(
                    normed_goal_xy[None, :], device=self.device, dtype=torch.float32
                ).repeat(batch_size, 1)
                conditions[self.diffusion.horizon - 1] = goal_cond

            shape = (batch_size, self.diffusion.horizon, self.diffusion.transition_dim)
            if self.guided and self.guide is not None:
                samples = self.diffusion.p_sample_loop(
                    shape,
                    conditions,
                    sample_fn=n_step_guided_p_sample,
                    guide=self.guide,
                    scale=self.guide_scale,
                    n_guide_steps=self.n_guide_steps,
                    scale_grad_by_std=True,
                    verbose=False,
                )
            else:
                with torch.no_grad():
                    if self.use_warm_start and self.current_raw_traj is not None:
                        samples = self.diffusion.warm_start_sample_loop(
                            self.current_raw_traj,
                            conditions,
                            stride=self.plan_stride,
                            warm_start_step=self.warm_start_step,
                            n_warm_steps=self.warm_steps,
                        )
                    elif self.use_ddim:
                        samples = self.diffusion.ddim_sample_loop(
                            shape,
                            conditions,
                            n_ddim_steps=self.ddim_steps,
                        )
                    else:
                        samples = self.diffusion(conditions, verbose=False)

            trajectories = utils.to_np(samples.trajectories)
            best_idx = 0
            if batch_size > 1:
                best_cost = float('inf')
                for k in range(batch_size):
                    cand_acts = self.dataset.normalizer.unnormalize(
                        trajectories[k, :, :self.dataset.action_dim], 'actions'
                    )
                    cand_obs = self.dataset.normalizer.unnormalize(
                        trajectories[k, :, self.dataset.action_dim:], 'observations'
                    )
                    cand_cost = self._score_candidate_plan(cand_obs, obs, acts=cand_acts)
                    if cand_cost < best_cost:
                        best_cost = cand_cost
                        best_idx = k

            self.current_raw_traj = samples.trajectories[best_idx:best_idx+1].repeat(batch_size, 1, 1)
            normed_acts = trajectories[best_idx, :, :self.dataset.action_dim]
            acts = self.dataset.normalizer.unnormalize(normed_acts, 'actions')
            normed_preds = trajectories[best_idx, :, self.dataset.action_dim:]
            self.current_plan = self.dataset.normalizer.unnormalize(normed_preds, 'observations')

            effective_stride = self.plan_stride
            if self.scoring_mode == 'physics_informed' and len(obs) > 11:
                min_lidar = float(np.min(obs[11:]))
                if min_lidar < 1.05:
                    effective_stride = 1
                elif min_lidar < 1.35:
                    effective_stride = min(self.plan_stride, 2)

            num_to_queue = min(effective_stride, len(acts))
            self.action_queue = [acts[i] for i in range(num_to_queue)]
            self._plan_step_count = 0
            self._wp_idx = min(3, len(self.current_plan) - 1)
            gen_time = time.time() - t0
            print(f'  [Replanned {len(acts)} steps in {gen_time:.2f}s] Mode: {self.control_mode} | Current goal dist: {obs[8]:.2f}m')

        if self.control_mode == 'waypoints':
            return self._track_waypoints(obs)
        return self.action_queue.pop(0)


class TeleopPolicy:
    """
    Keyboard teleoperation policy for manual driving in MuJoCo.
    Uses Arrow keys so MuJoCo's built-in W/A/S/D viewer hotkeys are not triggered:
      Up Arrow    : Forward
      Down Arrow  : Reverse
      Left Arrow  : Steer Left
      Right Arrow : Steer Right
      Backspace   : Discard & restart current episode
    """
    def __init__(self):
        self.reset_requested = False
        self.current_plan = None
        self._is_windows = (os.name == 'nt')
        if self._is_windows:
            import ctypes
            self._user32 = ctypes.windll.user32

    def reset(self, goal=None, obstacles=None):
        self.reset_requested = False

    def _key_down(self, vk_code):
        if not self._is_windows:
            return False
        return bool(self._user32.GetAsyncKeyState(vk_code) & 0x8000)

    def key_callback(self, keycode):
        # GLFW keycode: Backspace=259
        if keycode == 259:
            self.reset_requested = True

    def act(self, obs, goal=None, obstacles=None):
        if self._key_down(0x08):  # Backspace
            self.reset_requested = True

        fwd = 0.0
        steer = 0.0
        if self._key_down(0x26):  # Up Arrow
            fwd += 0.85
        if self._key_down(0x28):  # Down Arrow
            fwd -= 0.65
        if self._key_down(0x25):  # Left Arrow
            steer += 0.85
        if self._key_down(0x27):  # Right Arrow
            steer -= 0.85

        return np.array([fwd, steer], dtype=np.float32)


def _append_manual_episodes(dataset_path, episodes, repeat=1):
    """Append manual episodes to Diffuser's .npz dataset (backing up original first)."""
    if not episodes:
        return 0
    expanded = episodes * max(1, int(repeat))
    new_obs = np.concatenate([ep['observations'] for ep in expanded], axis=0).astype(np.float32)
    new_act = np.concatenate([ep['actions'] for ep in expanded], axis=0).astype(np.float32)
    new_rew = np.concatenate([np.asarray(ep['rewards']).reshape(-1) for ep in expanded], axis=0).astype(np.float32)
    new_term = np.concatenate([np.asarray(ep['terminals']).reshape(-1) for ep in expanded], axis=0).astype(bool)
    new_to = np.concatenate([np.asarray(ep['timeouts']).reshape(-1) for ep in expanded], axis=0).astype(bool)

    if os.path.exists(dataset_path):
        import shutil
        backup_path = dataset_path.replace('.npz', '_pre_manual_backup.npz')
        if not os.path.exists(backup_path):
            shutil.copy2(dataset_path, backup_path)
            print(f'Backed up dataset before manual append to: {backup_path}')
        with np.load(dataset_path) as data:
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


def run_simulation_test(
    num_episodes=3,
    max_steps=160,
    policy_type='diffusion',
    logdir='logs/MobileRobotNav-v0/diffusion/navigation_H128_T50',
    plan_stride=4,
    guided=False,
    guide_scale=0.05,
    tie_endpoint=True,
    control_mode='actions',
    n_candidates=8,
    use_ddim=False,
    ddim_steps=10,
    use_warm_start=False,
    warm_start_step=12,
    warm_steps=4,
    scoring_mode='physics_informed',
    step_delay=0.05,
    headless=False,
    save_video_path=None,
    terminate_on_collision=False,
    show_lidar=True,
    show_path=True,
    save_dataset=False,
    dataset_path='data/mobile_robot_dataset.npz',
    repeat_manual=1,
):
    print(f'=== Starting MuJoCo Simulation Test ===')
    print(f'Policy: {policy_type.upper()} | Episodes: {num_episodes} | Max steps: {max_steps} | Headless: {headless}')
    print(f'Guided: {guided} (scale: {guide_scale}) | Tie Endpoint: {tie_endpoint} | Control Mode: {control_mode}')
    print(f'DDIM: {use_ddim} (steps: {ddim_steps}) | Warm-Start: {use_warm_start} (noise step: {warm_start_step}, steps: {warm_steps})')
    print(f'Visualizations: LiDAR={show_lidar} | Diffuser Path={show_path}')

    if policy_type == 'diffusion':
        policy = DiffusionPolicy(
            logdir=logdir,
            plan_stride=plan_stride,
            guided=guided,
            guide_scale=guide_scale,
            tie_endpoint=tie_endpoint,
            control_mode=control_mode,
            n_candidates=n_candidates,
            use_ddim=use_ddim,
            ddim_steps=ddim_steps,
            use_warm_start=use_warm_start,
            warm_start_step=warm_start_step,
            warm_steps=warm_steps,
            scoring_mode=scoring_mode,
        )
        n_lidar_beams = max(1, policy.dataset.observation_dim - 11)
        env = MobileRobotEnv(
            max_episode_steps=max_steps,
            terminate_on_collision=terminate_on_collision,
            n_lidar_beams=n_lidar_beams,
            randomize_obstacles=True,
        )
    elif policy_type == 'teleop':
        env = MobileRobotEnv(
            max_episode_steps=max_steps,
            terminate_on_collision=True,
            n_lidar_beams=48,
            lidar_max_range=6.0,
            randomize_obstacles=True,
        )
        policy = TeleopPolicy()
        print('[ TeleopPolicy ] Controls: Arrow Keys (Up/Down/Left/Right), Backspace (Discard & restart episode).')
        print('[ TeleopPolicy ] Collisions automatically end and discard the episode; only collision-free goal reaches are saved.')
    else:
        env = MobileRobotEnv(
            max_episode_steps=max_steps,
            terminate_on_collision=terminate_on_collision,
            randomize_obstacles=True,
        )
        policy = NavigationExpertPolicy(env, noise_std=0.05)

    recorded_frames = []
    collected_episodes = []
    stats = {
        'episodes': 0,
        'successes': 0,
        'collisions': 0,
        'steps': [],
        'final_dists': [],
    }

    viewer_ctx = None
    if not headless:
        key_cb = getattr(policy, 'key_callback', None)
        viewer_ctx = mujoco.viewer.launch_passive(env.model, env.data, key_callback=key_cb)
        viewer_ctx.cam.distance = 9.0
        viewer_ctx.cam.elevation = -45.0
        viewer_ctx.cam.azimuth = 90.0
        viewer_ctx.cam.lookat[:] = [0.0, 0.0, 0.2]

    # Pre-initialize offscreen renderer if saving video
    offscreen_renderer = None
    if save_video_path is not None:
        offscreen_renderer = mujoco.Renderer(env.model, height=480, width=640)

    try:
        for ep in range(num_episodes):
            if viewer_ctx is not None and not viewer_ctx.is_running():
                print('Viewer closed by user.')
                break

            obs = env.reset()
            policy.reset(goal=env.current_goal.copy(), obstacles=env.obstacles.copy())

            start_pos = env.data.qpos[:2].copy()
            goal_pos = env.current_goal.copy()
            initial_dist = float(np.linalg.norm(goal_pos - start_pos))
            print(f'\n--- Episode {ep + 1}/{num_episodes} ---')
            print(f'Start: [{start_pos[0]:.2f}, {start_pos[1]:.2f}] -> Goal: [{goal_pos[0]:.2f}, {goal_pos[1]:.2f}] (Distance: {initial_dist:.2f} m)')

            had_collision = False
            ep_obs, ep_act, ep_rew, ep_term, ep_to = [], [], [], [], []
            started_moving = (policy_type != 'teleop')
            for step in range(max_steps):
                if viewer_ctx is not None and not viewer_ctx.is_running():
                    break

                step_start = time.time()

                action = policy.act(obs, goal=env.current_goal, obstacles=env.obstacles)
                if getattr(policy, 'reset_requested', False):
                    print('Episode reset requested by user (R). Discarding.')
                    break

                next_obs, reward, done, info = env.step(action)

                if not started_moving and np.any(np.abs(action) > 1e-3):
                    started_moving = True
                if started_moving:
                    ep_obs.append(obs.copy())
                    ep_act.append(np.asarray(action, dtype=np.float32))
                    ep_rew.append([float(reward)])
                    ep_term.append([bool(info['reached_goal'])])
                    ep_to.append([bool(done and not info['reached_goal'])])

                obs = next_obs
                if info['collision']:
                    had_collision = True

                # Retrieve current plan for visual overlay
                current_plan = getattr(policy, 'current_plan', None)

                # Update interactive 3D desktop viewer
                if viewer_ctx is not None:
                    viewer_ctx.user_scn.ngeom = 0
                    draw_visual_overlays(
                        viewer_ctx.user_scn,
                        env,
                        obs,
                        current_plan=current_plan,
                        show_lidar=show_lidar,
                        show_path=show_path,
                    )
                    viewer_ctx.sync()

                # Record offscreen RGB frame with visual overlays
                if offscreen_renderer is not None:
                    offscreen_renderer.update_scene(env.data, camera='overview')
                    draw_visual_overlays(
                        offscreen_renderer.scene,
                        env,
                        obs,
                        current_plan=current_plan,
                        show_lidar=show_lidar,
                        show_path=show_path,
                    )
                    frame = offscreen_renderer.render()
                    recorded_frames.append(frame)

                if not headless and step_delay > 0:
                    elapsed = time.time() - step_start
                    if elapsed < step_delay:
                        time.sleep(step_delay - elapsed)

                if done:
                    break

            stats['episodes'] += 1
            stats['steps'].append(step + 1)
            stats['final_dists'].append(info['dist_to_goal'])
            if info['reached_goal']:
                stats['successes'] += 1
                outcome = 'SUCCESS (Goal Reached)'
            elif info['collision']:
                outcome = 'COLLISION'
            else:
                outcome = 'TIMEOUT'

            if had_collision:
                stats['collisions'] += 1

            print(f'Result: {outcome} | Steps: {step + 1}/{max_steps} | Final Dist: {info["dist_to_goal"]:.2f} m | Collided: {had_collision}')
            if save_dataset and info['reached_goal'] and not had_collision and len(ep_obs) >= 5:
                collected_episodes.append({
                    'observations': np.asarray(ep_obs, dtype=np.float32),
                    'actions': np.asarray(ep_act, dtype=np.float32),
                    'rewards': np.asarray(ep_rew, dtype=np.float32),
                    'terminals': np.asarray(ep_term, dtype=bool),
                    'timeouts': np.asarray(ep_to, dtype=bool),
                })
                print(f'  [Recorded clean episode ({len(ep_obs)} steps) for dataset]')
            elif save_dataset and (had_collision or not info['reached_goal']):
                print('  [Skipped saving episode because it did not reach goal collision-free]')
            if not headless:
                time.sleep(0.5)

    finally:
        if viewer_ctx is not None:
            viewer_ctx.close()
        if offscreen_renderer is not None:
            offscreen_renderer.close()
        env.close()

    if save_dataset and len(collected_episodes) > 0:
        added = _append_manual_episodes(dataset_path, collected_episodes, repeat=repeat_manual)
        print(f'\nAppended {len(collected_episodes)} episode(s) (x{repeat_manual} = {added} transitions) to: {dataset_path}')

    # Save recorded video if requested
    if save_video_path and len(recorded_frames) > 0:
        os.makedirs(os.path.dirname(os.path.abspath(save_video_path)), exist_ok=True)
        try:
            imageio.mimsave(save_video_path, recorded_frames, fps=20)
            print(f'\nSaved simulation video with visual overlays to: {save_video_path}')
        except ValueError as e:
            gif_path = os.path.splitext(save_video_path)[0] + '.gif'
            try:
                imageio.mimsave(gif_path, recorded_frames, fps=20)
                print(f'\n[Warning] MP4 backend unavailable ({e}); saved GIF instead to: {gif_path}')
            except Exception as gif_err:
                print(f'\n[Warning] Could not save video ({e}); GIF fallback also failed ({gif_err}).')

    # Print summary evaluation metrics
    print(f'\n================ Evaluation Summary ================')
    print(f'Total Episodes Tested: {stats["episodes"]}')
    if stats["episodes"] > 0:
        succ_rate = 100.0 * stats['successes'] / stats['episodes']
        col_rate = 100.0 * stats['collisions'] / stats['episodes']
        mean_steps = np.mean(stats['steps'])
        mean_final_dist = np.mean(stats['final_dists'])
        print(f'Success Rate:         {succ_rate:.1f}% ({stats["successes"]}/{stats["episodes"]})')
        print(f'Collision Rate:       {col_rate:.1f}% ({stats["collisions"]}/{stats["episodes"]})')
        print(f'Mean Steps to Goal:   {mean_steps:.1f}')
        print(f'Mean Final Distance:  {mean_final_dist:.2f} m')
    print(f'====================================================')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MuJoCo Simulation Testing for Navigation Policy')
    parser.add_argument('--policy', type=str, default='diffusion', choices=['diffusion', 'expert', 'teleop'], help='Policy to evaluate (diffusion, expert, or manual keyboard teleop)')
    parser.add_argument('--logdir', type=str, default='logs/MobileRobotNav-v0/diffusion/navigation_H128_T50', help='Trained model log directory')
    parser.add_argument('--episodes', type=int, default=3, help='Number of test episodes')
    parser.add_argument('--max_steps', type=int, default=160, help='Maximum steps per episode')
    parser.add_argument('--stride', type=int, default=4, help='Replanning stride (number of steps executed per plan generation)')
    parser.add_argument('--delay', type=float, default=0.05, help='Playback delay between simulation steps')
    parser.add_argument('--headless', action='store_true', help='Run headless without launching desktop GUI window')
    parser.add_argument('--save_video', type=str, default='data/diffusion_sim_eval.mp4', help='Path to save MP4 evaluation recording')
    parser.add_argument('--terminate_on_collision', action='store_true', help='Immediately terminate episode on obstacle collision')
    parser.add_argument('--no_lidar', action='store_true', help='Disable LiDAR beam visualization')
    parser.add_argument('--no_path', action='store_true', help='Disable predicted diffuser path visualization')
    parser.add_argument('--guide', action='store_true', help='Enable analytical cost guidance')
    parser.add_argument('--no_guide', action='store_true', help='Disable analytical cost guidance (default)')
    parser.add_argument('--guide_scale', type=float, default=0.05, help='Scale of analytical cost guidance gradient')
    parser.add_argument('--no_tie_endpoint', action='store_true', help='Disable fixing terminal step to goal')
    parser.add_argument('--control_mode', type=str, default='actions', choices=['actions', 'waypoints'], help='Execute predicted actions directly or follow generated waypoints via PD tracker')
    parser.add_argument('--n_candidates', type=int, default=8, help='Parallel candidate trajectories scored by LiDAR clearance per replan (unguided)')
    parser.add_argument('--ddim', action='store_true', help='Use fast deterministic DDIM sampling instead of 50-step DDPM')
    parser.add_argument('--ddim_steps', type=int, default=10, help='Number of DDIM steps (e.g. 5 to 10)')
    parser.add_argument('--warm_start', action='store_true', help='Warm-start replanning from shifted previous trajectory')
    parser.add_argument('--warm_step', type=int, default=12, help='Warm-start noise injection step')
    parser.add_argument('--warm_denoise_steps', type=int, default=4, help='Number of reverse steps for warm-start')
    parser.add_argument('--scoring_mode', type=str, default='physics_informed', choices=['original', 'physics_informed'], help='Candidate path selection scoring mode')
    parser.add_argument('--save_dataset', action='store_true', help='Append clean successful episodes to --dataset_path')
    parser.add_argument('--dataset_path', type=str, default='data/mobile_robot_dataset.npz', help='Dataset .npz path for --save_dataset')
    parser.add_argument('--repeat_manual', type=int, default=1, help='Repeat saved manual episodes N times to balance dataset weight')

    args = parser.parse_args()
    run_simulation_test(
        num_episodes=args.episodes,
        max_steps=args.max_steps,
        policy_type=args.policy,
        logdir=args.logdir,
        plan_stride=args.stride,
        guided=args.guide and not args.no_guide,
        guide_scale=args.guide_scale,
        tie_endpoint=not args.no_tie_endpoint,
        control_mode=args.control_mode,
        n_candidates=args.n_candidates,
        use_ddim=args.ddim,
        ddim_steps=args.ddim_steps,
        use_warm_start=args.warm_start,
        warm_start_step=args.warm_step,
        warm_steps=args.warm_denoise_steps,
        scoring_mode=args.scoring_mode,
        step_delay=args.delay,
        headless=args.headless,
        save_video_path=args.save_video,
        terminate_on_collision=args.terminate_on_collision,
        show_lidar=not args.no_lidar,
        show_path=not args.no_path,
        save_dataset=args.save_dataset,
        dataset_path=args.dataset_path,
        repeat_manual=args.repeat_manual,
    )

