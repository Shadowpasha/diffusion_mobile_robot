import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from diffuser.environments.mobile_robot import MobileRobotEnv
from scripts.visualize_gui import DiffusionPolicy


def run_eval_100(
    episodes=100,
    max_steps=160,
    ddim_steps=10,
    stride=4,
    n_candidates=8,
    guided=False,
    guide_scale=0.05,
    scoring_mode='physics_informed',
    seed_offset=1000,
    output_json='data/eval_100_results.json',
    output_png='data/eval_100_failures.png',
):
    env = MobileRobotEnv(
        max_episode_steps=max_steps,
        terminate_on_collision=False,
        n_lidar_beams=48,
        lidar_max_range=6.0,
        randomize_obstacles=True,
    )
    policy = DiffusionPolicy(
        logdir='logs/MobileRobotNav-v0/diffusion/navigation_H128_T50',
        plan_stride=stride,
        guided=guided,
        guide_scale=guide_scale,
        tie_endpoint=True,
        control_mode='actions',
        n_candidates=n_candidates,
        use_ddim=not guided,
        ddim_steps=ddim_steps,
        scoring_mode=scoring_mode,
    )

    results = []
    successes = 0
    collisions = 0
    timeouts = 0
    clean_successes = 0

    t_start = time.time()
    for ep in range(episodes):
        seed = seed_offset + ep
        obs = env.reset(seed=seed)
        policy.reset(goal=env.current_goal.copy(), obstacles=env.obstacles.copy())

        traj = [[float(obs[0]), float(obs[1]), float(np.arctan2(obs[3], obs[2])), float(obs[4]), float(obs[5])]]
        min_obs_clear = 999.0
        min_wall_clear = 999.0
        collision_step = None
        collision_pos = None
        collision_type = None
        plan_at_collision = None
        last_plan = None

        for step in range(max_steps):
            action = policy.act(obs, goal=env.current_goal, obstacles=env.obstacles)
            if policy.current_plan is not None:
                last_plan = policy.current_plan[:, :2].copy()

            obs, reward, done, info = env.step(action)
            x, y = float(obs[0]), float(obs[1])
            traj.append([x, y, float(np.arctan2(obs[3], obs[2])), float(obs[4]), float(obs[5])])

            obs_clear = min(
                float(np.linalg.norm(np.array([x, y]) - ob)) - (env.obstacle_radius + env.robot_radius)
                for ob in env.obstacles
            )
            wall_clear = float((env.arena_limit + 0.35) - max(abs(x), abs(y)))
            min_obs_clear = min(min_obs_clear, obs_clear)
            min_wall_clear = min(min_wall_clear, wall_clear)

            if info['collision'] and collision_step is None:
                collision_step = step + 1
                collision_pos = [x, y]
                collision_type = 'wall' if wall_clear <= 0.0 else 'obstacle'
                plan_at_collision = last_plan.tolist() if last_plan is not None else None

            if done:
                break

        reached = bool(info['reached_goal'])
        had_col = collision_step is not None
        if reached:
            successes += 1
            if not had_col:
                clean_successes += 1
        else:
            timeouts += 1
        if had_col:
            collisions += 1

        ep_rec = {
            'episode': ep,
            'seed': seed,
            'start_pos': traj[0][:2],
            'goal_pos': [float(env.current_goal[0]), float(env.current_goal[1])],
            'obstacles': env.obstacles.tolist(),
            'reached_goal': reached,
            'collided': had_col,
            'collision_step': collision_step,
            'collision_pos': collision_pos,
            'collision_type': collision_type,
            'steps': step + 1,
            'final_dist': float(info['dist_to_goal']),
            'min_obs_clearance_m': round(min_obs_clear, 4),
            'min_wall_clearance_m': round(min_wall_clear, 4),
            'trajectory': traj,
            'plan_at_collision': plan_at_collision,
        }
        results.append(ep_rec)

        if (ep + 1) % 10 == 0 or not reached or had_col:
            status = 'CLEAN' if (reached and not had_col) else ('GOAL+COL' if reached else 'FAIL')
            print(
                f'[{ep+1:3d}/{episodes}] {status:8s} | steps={step+1:3d} | '
                f'dist={info["dist_to_goal"]:.2f}m | min_obs_clr={min_obs_clear:+.3f}m | '
                f'running_succ={100*successes/(ep+1):.1f}% clean={100*clean_successes/(ep+1):.1f}%',
                flush=True,
            )

    elapsed = time.time() - t_start
    summary = {
        'episodes': episodes,
        'elapsed_sec': round(elapsed, 1),
        'success_rate': round(successes / episodes, 4),
        'clean_success_rate': round(clean_successes / episodes, 4),
        'collision_rate': round(collisions / episodes, 4),
        'timeout_rate': round(timeouts / episodes, 4),
        'mean_steps_success': round(float(np.mean([r['steps'] for r in results if r['reached_goal']])) if successes else 0.0, 2),
        'mean_final_dist': round(float(np.mean([r['final_dist'] for r in results])), 3),
        'collision_by_type': {
            'obstacle': sum(1 for r in results if r['collision_type'] == 'obstacle'),
            'wall': sum(1 for r in results if r['collision_type'] == 'wall'),
        },
        'episodes_data': results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print('\n' + '=' * 55)
    print(f'100-EPISODE EVALUATION SUMMARY ({elapsed:.1f}s)')
    print('=' * 55)
    print(f'Success Rate (Reached Goal): {100*summary["success_rate"]:.1f}% ({successes}/{episodes})')
    print(f'Clean Success (Zero Coll):   {100*summary["clean_success_rate"]:.1f}% ({clean_successes}/{episodes})')
    print(f'Collision Rate:              {100*summary["collision_rate"]:.1f}% ({collisions}/{episodes})')
    print(f'  - Obstacle collisions:     {summary["collision_by_type"]["obstacle"]}')
    print(f'  - Wall collisions:         {summary["collision_by_type"]["wall"]}')
    print(f'Mean Steps (Successful):     {summary["mean_steps_success"]:.1f}')
    print(f'Mean Final Distance:         {summary["mean_final_dist"]:.3f} m')
    print(f'Saved full log to:           {output_json}')
    print('=' * 55)

    # Plot up to 9 failing or colliding episodes
    bad = [r for r in results if (not r['reached_goal']) or r['collided']]
    if bad:
        plot_eps = bad[:9]
        cols_grid = min(3, len(plot_eps))
        rows_grid = (len(plot_eps) + cols_grid - 1) // cols_grid
        fig, axes = plt.subplots(rows_grid, cols_grid, figsize=(5 * cols_grid, 5 * rows_grid))
        axes = np.atleast_1d(axes).flatten()
        for ax, r in zip(axes, plot_eps):
            ax.set_xlim(-4.1, 4.1)
            ax.set_ylim(-4.1, 4.1)
            ax.set_aspect('equal')
            for ox, oy in r['obstacles']:
                ax.add_patch(plt.Circle((ox, oy), env.obstacle_radius, color='red', alpha=0.45))
                ax.add_patch(plt.Circle((ox, oy), env.obstacle_radius + env.robot_radius, color='red', fill=False, linestyle='--', alpha=0.35))
            pts = np.array([p[:2] for p in r['trajectory']])
            ax.plot(pts[:, 0], pts[:, 1], 'b-', linewidth=2, label='Executed')
            if r['plan_at_collision']:
                pp = np.array(r['plan_at_collision'])
                ax.plot(pp[:, 0], pp[:, 1], 'g--', linewidth=1.5, alpha=0.8, label='Plan@Col')
            ax.plot(r['start_pos'][0], r['start_pos'][1], 'bo', markersize=7)
            ax.plot(r['goal_pos'][0], r['goal_pos'][1], 'g*', markersize=11)
            if r['collision_pos']:
                ax.plot(r['collision_pos'][0], r['collision_pos'][1], 'rx', markersize=10, markeredgewidth=2.5)
            tag = 'TIMEOUT' if not r['reached_goal'] else 'GOAL+COL'
            ax.set_title(f'Ep {r["episode"]} (seed {r["seed"]}) {tag}@{r["collision_step"]}')
        for ax in axes[len(plot_eps):]:
            ax.axis('off')
        plt.tight_layout()
        plt.savefig(output_png, dpi=140)
        print(f'Saved failure analysis plot to: {output_png}')

    env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--ddim_steps', type=int, default=10)
    parser.add_argument('--stride', type=int, default=4)
    parser.add_argument('--n_candidates', type=int, default=8)
    parser.add_argument('--guided', action='store_true', help='Enable physics-informed reverse diffusion guidance')
    parser.add_argument('--guide_scale', type=float, default=0.05)
    parser.add_argument('--scoring_mode', type=str, default='physics_informed', choices=['original', 'physics_informed'])
    args = parser.parse_args()
    run_eval_100(
        episodes=args.episodes,
        ddim_steps=args.ddim_steps,
        stride=args.stride,
        n_candidates=args.n_candidates,
        guided=args.guided,
        guide_scale=args.guide_scale,
        scoring_mode=args.scoring_mode,
    )
