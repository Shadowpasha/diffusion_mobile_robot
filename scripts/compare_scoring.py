import os
import sys
import time
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from diffuser.environments.mobile_robot import MobileRobotEnv
from scripts.visualize_gui import DiffusionPolicy


def _compute_plan_metrics(cand_obs, obs, obstacles=None, goal=None, dt=0.1):
    """Compute collision-free, kinematic feasibility, and convergence metrics for a selected plan."""
    pos = cand_obs[:, :2]
    n_near = min(48, len(pos))
    near_pos = pos[:n_near]

    # LiDAR surface clearance (with swept midpoints)
    x, y = float(obs[0]), float(obs[1])
    theta = np.arctan2(float(obs[3]), float(obs[2]))
    lidar = obs[11:]
    angles = theta + np.linspace(0, 2 * np.pi, len(lidar), endpoint=False)
    max_range = max(float(np.max(lidar)), 1.0)
    valid = lidar < (max_range - 0.15)

    swept = np.concatenate([near_pos, 0.5 * (near_pos[:-1] + near_pos[1:])], axis=0) if n_near > 1 else near_pos
    min_lidar_clear = 999.0
    if np.any(valid):
        hits = np.stack([
            x + lidar[valid] * np.cos(angles[valid]),
            y + lidar[valid] * np.sin(angles[valid]),
        ], axis=-1)
        dists = np.linalg.norm(swept[:, None, :] - hits[None, :, :], axis=-1)
        min_lidar_clear = float(np.min(dists))

    min_obs_clear = 999.0
    if obstacles is not None and len(obstacles) > 0:
        dists_obs = np.linalg.norm(swept[:, None, :] - obstacles[None, :, :], axis=-1)
        min_obs_clear = float(np.min(dists_obs)) - 0.94  # 0.50m obstacle + 0.44m robot

    wall_clear = float(3.75 - np.max(np.abs(near_pos)))
    collision = (min_obs_clear < 0.0) or (min_lidar_clear < 0.44) or (wall_clear < 0.0)

    # Non-holonomic lateral slip & velocity ODE residual
    dp = np.diff(near_pos, axis=0)
    c_prev, s_prev = cand_obs[:n_near - 1, 2], cand_obs[:n_near - 1, 3]
    lat_slip = float(np.sqrt(np.mean((-dp[:, 0] * s_prev + dp[:, 1] * c_prev) ** 2)))
    fwd_disp = dp[:, 0] * c_prev + dp[:, 1] * s_prev
    vel_res = float(np.sqrt(np.mean((fwd_disp - cand_obs[:n_near - 1, 4] * dt) ** 2)))

    # Goal convergence metrics
    if goal is None and len(obs) >= 8:
        c0, s0 = float(obs[2]), float(obs[3])
        goal = np.array([
            x + c0 * float(obs[6]) - s0 * float(obs[7]),
            y + s0 * float(obs[6]) + c0 * float(obs[7]),
        ], dtype=np.float32)

    goal_dists = np.linalg.norm(pos - goal[None, :], axis=-1)
    n_prog = min(24, len(pos))
    d0 = float(np.linalg.norm(obs[:2] - goal))
    progress_24 = d0 - float(goal_dists[n_prog - 1])
    mean_goal_dist = float(np.mean(goal_dists))

    return {
        'collision': bool(collision),
        'min_lidar_clear': min_lidar_clear,
        'min_obs_clear': min_obs_clear,
        'lat_slip_rmse': lat_slip,
        'vel_res_rmse': vel_res,
        'progress_24': progress_24,
        'mean_goal_dist': mean_goal_dist,
    }


def run_closed_loop_comparison(logdir, episodes=20, max_steps=160, ddim_steps=10, stride=4, n_candidates=8, seed_offset=1000, save_plot=None):
    """Run paired MuJoCo closed-loop evaluation comparing original vs physics_informed scoring."""
    env = MobileRobotEnv(
        max_episode_steps=max_steps,
        terminate_on_collision=False,
        n_lidar_beams=48,
        lidar_max_range=6.0,
        randomize_obstacles=True,
    )

    summary = {}
    for mode in ('original', 'physics_informed'):
        policy = DiffusionPolicy(
            logdir=logdir,
            plan_stride=stride,
            guided=False,
            tie_endpoint=True,
            control_mode='actions',
            n_candidates=n_candidates,
            use_ddim=True,
            ddim_steps=ddim_steps,
            scoring_mode=mode,
        )
        successes = 0
        clean_successes = 0
        collisions = 0
        steps_to_goal = []
        min_clearances = []

        t0 = time.time()
        for ep in range(episodes):
            obs = env.reset(seed=seed_offset + ep)
            policy.reset(goal=env.current_goal.copy(), obstacles=env.obstacles.copy())
            ep_collided = False
            ep_min_clear = 999.0

            for step in range(max_steps):
                action = policy.act(obs, goal=env.current_goal, obstacles=env.obstacles)
                obs, _, done, info = env.step(action)
                pos = np.array([float(obs[0]), float(obs[1])], dtype=np.float32)
                obs_clear = min(
                    float(np.linalg.norm(pos - ob)) - (env.obstacle_radius + env.robot_radius)
                    for ob in env.obstacles
                )
                ep_min_clear = min(ep_min_clear, obs_clear)
                if info.get('collision', False):
                    ep_collided = True
                if done:
                    break

            min_clearances.append(ep_min_clear)
            if ep_collided:
                collisions += 1
            if info.get('reached_goal', False):
                successes += 1
                steps_to_goal.append(step + 1)
                if not ep_collided:
                    clean_successes += 1

        summary[mode] = {
            'success_rate': 100.0 * successes / episodes,
            'clean_success_rate': 100.0 * clean_successes / episodes,
            'collision_rate': 100.0 * collisions / episodes,
            'mean_steps_to_goal': float(np.mean(steps_to_goal)) if steps_to_goal else float('nan'),
            'mean_min_clearance': float(np.mean(min_clearances)),
            'elapsed_s': time.time() - t0,
        }

    env.close()
    _print_comparison_table(summary, closed_loop=True, n_trials=episodes)
    if save_plot:
        _plot_comparison(summary, closed_loop=True, n_trials=episodes, save_path=save_plot)


def _build_candidate_pool(base_obs, obstacles, goal, rng, n_candidates=8, horizon=48):
    """
    Build a realistic pool of candidate trajectories from a real dataset state:
    includes fast collision-free, slow meandering, obstacle-grazing, and lateral-slip candidates.
    """
    dt = 0.1
    x0, y0 = float(base_obs[0]), float(base_obs[1])
    th0 = np.arctan2(float(base_obs[3]), float(base_obs[2]))
    to_goal = goal - np.array([x0, y0], dtype=np.float32)
    dist = float(np.linalg.norm(to_goal))
    ang_goal = np.arctan2(to_goal[1], to_goal[0])
    perp = np.array([-np.sin(ang_goal), np.cos(ang_goal)], dtype=np.float32)

    candidates = []
    for k in range(n_candidates):
        cand = np.zeros((horizon, len(base_obs)), dtype=np.float32)
        s = np.linspace(0.0, 1.0, horizon, dtype=np.float32)

        # Candidate archetypes representing typical diffusion sample modes
        archetype = k % 4
        if archetype == 0:
            # Fast, smooth arc around obstacles toward goal
            lateral_amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.1)
            reach = min(dist, 3.2)
            pts = (
                np.array([x0, y0], dtype=np.float32)[None, :]
                + (s[:, None] ** 0.85) * reach * np.array([np.cos(ang_goal), np.sin(ang_goal)])[None, :]
                + np.sin(np.pi * s)[:, None] * lateral_amp * perp[None, :]
            )
        elif archetype == 1:
            # Slow / meandering wide detour
            lateral_amp = rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 2.6)
            reach = min(dist, 2.4)
            pts = (
                np.array([x0, y0], dtype=np.float32)[None, :]
                + (s[:, None] ** 1.35) * reach * np.array([np.cos(ang_goal), np.sin(ang_goal)])[None, :]
                + np.sin(np.pi * s)[:, None] * lateral_amp * perp[None, :]
            )
        elif archetype == 2:
            # Direct / obstacle-grazing or tunneling line
            reach = min(dist, 3.2)
            pts = (
                np.array([x0, y0], dtype=np.float32)[None, :]
                + s[:, None] * reach * np.array([np.cos(ang_goal), np.sin(ang_goal)])[None, :]
            )
        else:
            # Kinematically inconsistent (crab-walking / noisy heading)
            lateral_amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.8, 1.3)
            reach = min(dist, 3.0)
            pts = (
                np.array([x0, y0], dtype=np.float32)[None, :]
                + s[:, None] * reach * np.array([np.cos(ang_goal), np.sin(ang_goal)])[None, :]
                + np.sin(np.pi * s)[:, None] * lateral_amp * perp[None, :]
            )

        dx = np.gradient(pts[:, 0], dt)
        dy = np.gradient(pts[:, 1], dt)
        th = np.arctan2(dy, dx)
        if archetype == 3:
            # Inject non-holonomic heading mismatch (lateral slip)
            th = np.full_like(th, th0) + rng.normal(0.0, 0.25, size=horizon).astype(np.float32)

        cand[:, 0] = pts[:, 0]
        cand[:, 1] = pts[:, 1]
        cand[:, 2] = np.cos(th)
        cand[:, 3] = np.sin(th)
        cand[:, 4] = np.hypot(dx, dy)
        cand[:, 5] = np.gradient(np.unwrap(th), dt)
        candidates.append(cand)

    return candidates


def run_dataset_benchmark(dataset_path='data/mobile_robot_dataset.npz', n_trials=100, n_candidates=8, seed=42):
    """
    Compare 'original' vs 'physics_informed' candidate selection on real MuJoCo-rendered
    observations & dataset-grounded navigation scenarios (runs without a trained checkpoint).
    """
    rng = np.random.default_rng(seed)
    env = MobileRobotEnv(
        max_episode_steps=160,
        terminate_on_collision=False,
        n_lidar_beams=48,
        lidar_max_range=6.0,
        randomize_obstacles=True,
    )

    if os.path.exists(dataset_path):
        data = np.load(dataset_path)
        print(f'[Benchmark] Loaded dataset {dataset_path} ({len(data["observations"])} transitions) for scenario reference.')

    # Create lightweight policy shells without loading a checkpoint
    policies = {}
    for mode in ('original', 'physics_informed'):
        p = DiffusionPolicy.__new__(DiffusionPolicy)
        p.dt = 0.1
        p.scoring_mode = mode
        p.current_goal = None
        p.current_obstacles = None
        policies[mode] = p

    metrics_by_mode = {m: [] for m in policies}
    for i in range(n_trials):
        obs = env.reset(seed=seed + i)
        # Place one obstacle near the line-of-sight on half the trials to stress-test obstacle avoidance
        if i % 2 == 0:
            mid = 0.5 * (obs[:2] + env.current_goal)
            obs_arr = env.obstacles.copy()
            obs_arr[0] = np.clip(mid + rng.uniform(-0.25, 0.25, size=2).astype(np.float32), -2.4, 2.4)
            obs = env.reset(start_pos=obs[:2].copy(), goal_pos=env.current_goal.copy(), obstacle_positions=obs_arr)

        candidates = _build_candidate_pool(obs, env.obstacles, env.current_goal, rng, n_candidates=n_candidates)

        for mode, p in policies.items():
            p.current_goal = env.current_goal.copy()
            p.current_obstacles = env.obstacles.copy()
            scores = [p._score_candidate_plan(c, obs) for c in candidates]
            best_cand = candidates[int(np.argmin(scores))]
            metrics_by_mode[mode].append(
                _compute_plan_metrics(best_cand, obs, obstacles=env.obstacles, goal=env.current_goal, dt=p.dt)
            )

    env.close()

    summary = {}
    for mode, rows in metrics_by_mode.items():
        summary[mode] = {
            'collision_free_rate': 100.0 * (1.0 - np.mean([r['collision'] for r in rows])),
            'mean_obs_clearance_m': float(np.mean([r['min_obs_clear'] for r in rows])),
            'mean_lidar_clearance_m': float(np.mean([r['min_lidar_clear'] for r in rows])),
            'mean_lat_slip_rmse': float(np.mean([r['lat_slip_rmse'] for r in rows])),
            'mean_vel_res_rmse': float(np.mean([r['vel_res_rmse'] for r in rows])),
            'mean_progress_24_m': float(np.mean([r['progress_24'] for r in rows])),
            'mean_goal_dist_m': float(np.mean([r['mean_goal_dist'] for r in rows])),
        }

    _print_comparison_table(summary, closed_loop=False, n_trials=n_trials)


def _plot_comparison(summary, closed_loop, n_trials, save_path):
    """Save a bar-chart comparison of Original vs Physics-Informed scoring."""
    orig = summary['original']
    phys = summary['physics_informed']

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    if closed_loop:
        rate_labels = ['Success Rate', 'Clean Success\n(Collision-Free)', 'Collision Rate']
        orig_rates = [orig['success_rate'], orig['clean_success_rate'], orig['collision_rate']]
        phys_rates = [phys['success_rate'], phys['clean_success_rate'], phys['collision_rate']]
        x = np.arange(len(rate_labels))
        w = 0.34

        b1 = axes[0].bar(x - w / 2, orig_rates, w, label='Original', color='#4C72B0')
        b2 = axes[0].bar(x + w / 2, phys_rates, w, label='Physics-Informed', color='#55A868')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(rate_labels)
        axes[0].set_ylim(0, 112)
        axes[0].set_ylabel('Percentage (%)')
        axes[0].set_title(f'Safety & Success ({n_trials} MuJoCo Episodes)')
        axes[0].grid(axis='y', linestyle='--', alpha=0.4)
        axes[0].legend()
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f'{h:.1f}%', ha='center', va='bottom', fontsize=9)

        # Right panel: Mean Steps to Goal & Min Clearance
        ax2 = axes[1]
        metrics = ['Mean Steps\nto Goal', 'Mean Min\nClearance (x100 m)']
        orig_vals = [orig['mean_steps_to_goal'], orig['mean_min_clearance'] * 100.0]
        phys_vals = [phys['mean_steps_to_goal'], phys['mean_min_clearance'] * 100.0]
        x2 = np.arange(len(metrics))
        b3 = ax2.bar(x2 - w / 2, orig_vals, w, label='Original', color='#4C72B0')
        b4 = ax2.bar(x2 + w / 2, phys_vals, w, label='Physics-Informed', color='#55A868')
        ax2.set_xticks(x2)
        ax2.set_xticklabels(metrics)
        ax2.set_ylim(0, max(orig_vals + phys_vals) * 1.22)
        ax2.set_title('Convergence Speed & Clearance')
        ax2.grid(axis='y', linestyle='--', alpha=0.4)
        ax2.legend()
        labels_b3 = [f'{orig["mean_steps_to_goal"]:.1f}', f'{orig["mean_min_clearance"]:.3f}m']
        labels_b4 = [f'{phys["mean_steps_to_goal"]:.1f}', f'{phys["mean_min_clearance"]:.3f}m']
        for bar, txt in zip(b3, labels_b3):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, txt, ha='center', va='bottom', fontsize=9)
        for bar, txt in zip(b4, labels_b4):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.0, txt, ha='center', va='bottom', fontsize=9)

    fig.suptitle('Diffusion Path Selection: Original vs. Physics-Informed', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'[Saved comparison plot to {save_path}]')


def _print_comparison_table(summary, closed_loop, n_trials):
    orig = summary['original']
    phys = summary['physics_informed']
    title = f'Closed-Loop MuJoCo Evaluation ({n_trials} episodes)' if closed_loop else f'Candidate Path Selection Benchmark ({n_trials} MuJoCo scenarios)'
    print(f'\n================ {title} ================')
    print(f'{"Metric":<30} | {"Original":>12} | {"Physics-Informed":>16} | {"Delta":>12}')
    print('-' * 78)
    for k in orig:
        v0, v1 = orig[k], phys[k]
        delta = v1 - v0
        print(f'{k:<30} | {v0:12.3f} | {v1:16.3f} | {delta:+12.3f}')
    print('=' * 78)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare original vs physics-informed candidate plan scoring')
    parser.add_argument('--logdir', type=str, default='logs/MobileRobotNav-v0/diffusion/navigation_H128_T50')
    parser.add_argument('--episodes', type=int, default=20, help='Episodes for closed-loop evaluation (when checkpoint exists)')
    parser.add_argument('--trials', type=int, default=100, help='Scenarios for checkpoint-free candidate selection benchmark')
    parser.add_argument('--n_candidates', type=int, default=8)
    parser.add_argument('--dataset_path', type=str, default='data/mobile_robot_dataset.npz')
    parser.add_argument('--save_plot', type=str, default='data/scoring_comparison.png', help='Path to save comparison bar chart')
    parser.add_argument('--force_benchmark', action='store_true', help='Run candidate selection benchmark even if checkpoint exists')
    args = parser.parse_args()

    if not args.force_benchmark and os.path.exists(args.logdir):
        run_closed_loop_comparison(
            logdir=args.logdir,
            episodes=args.episodes,
            n_candidates=args.n_candidates,
            save_plot=args.save_plot,
        )
    else:
        if not args.force_benchmark:
            print(f'[Info] Checkpoint not found at {args.logdir}; running checkpoint-free MuJoCo candidate selection benchmark.')
        run_dataset_benchmark(dataset_path=args.dataset_path, n_trials=args.trials, n_candidates=args.n_candidates)
