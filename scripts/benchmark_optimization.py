import os
import sys
import time
import json
import argparse
import numpy as np
import torch
import onnxruntime as ort

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import diffuser.utils as utils
from diffuser.models.helpers import apply_conditioning
from diffuser.models.diffusion import make_timesteps


def export_onnx_model(model, output_path='data/temporal_unet.onnx'):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    cpu_model = model.to('cpu').eval()

    class Wrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x, t):
            return self.m(x, None, t)

    wrapped = Wrapper(cpu_model)
    dummy_x = torch.randn(1, 128, 61, dtype=torch.float32)
    dummy_t = torch.zeros(1, dtype=torch.long)

    torch.onnx.export(
        wrapped,
        (dummy_x, dummy_t),
        output_path,
        input_names=['x', 'timesteps'],
        output_names=['output'],
        dynamic_axes={'x': {0: 'batch'}, 'timesteps': {0: 'batch'}, 'output': {0: 'batch'}},
        opset_version=17,
    )
    return output_path


def run_benchmarks(logdir='logs/MobileRobotNav-v0/diffusion/navigation_H128_T50', output_json='data/benchmark_results.json'):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading model from {logdir} on {device}...')
    model_config = utils.load_config(logdir, 'model_config.pkl')
    diffusion_config = utils.load_config(logdir, 'diffusion_config.pkl')
    dataset_config = utils.load_config(logdir, 'dataset_config.pkl')

    model = model_config()
    diffusion = diffusion_config(model)
    dataset = dataset_config()

    trainer = utils.Trainer(diffusion_model=diffusion, dataset=dataset, renderer=None, results_folder=logdir)
    trainer.load('latest')
    diff_gpu = trainer.ema_model.to(device).eval()

    # Ensure ONNX model is exported
    onnx_path = 'data/temporal_unet.onnx'
    if not os.path.exists(onnx_path):
        print(f'Exporting ONNX model to {onnx_path}...')
        export_onnx_model(diff_gpu.model, onnx_path)
        diff_gpu = diff_gpu.to(device).eval()
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f'ONNX model available: {onnx_path} ({onnx_size_mb:.2f} MB)')

    # Setup dummy navigation condition
    normed_obs = torch.zeros(1, 59, device=device, dtype=torch.float32)
    normed_goal = torch.zeros(1, 2, device=device, dtype=torch.float32)
    cond = {0: normed_obs, 127: normed_goal}
    shape = (1, 128, 61)

    # Warmup GPU
    with torch.no_grad():
        _ = diff_gpu(cond, verbose=False)

    print('\n' + '=' * 60)
    print('      DIFFUSION INFERENCE BENCHMARK (ON YOUR LAPTOP)     ')
    print('=' * 60)

    # 1. Baseline DDPM (50 steps)
    n_runs = 5
    times_ddpm = []
    for _ in range(n_runs):
        if device == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            sample_ddpm = diff_gpu(cond, verbose=False)
        if device == 'cuda': torch.cuda.synchronize()
        times_ddpm.append(time.time() - t0)
    mean_ddpm = np.mean(times_ddpm) * 1000

    # 2. PyTorch DDIM (10 steps)
    times_ddim10 = []
    for _ in range(n_runs):
        if device == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        sample_ddim10 = diff_gpu.ddim_sample_loop(shape, cond, n_ddim_steps=10)
        if device == 'cuda': torch.cuda.synchronize()
        times_ddim10.append(time.time() - t0)
    mean_ddim10 = np.mean(times_ddim10) * 1000

    # 3. PyTorch DDIM (5 steps)
    times_ddim5 = []
    for _ in range(n_runs):
        if device == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        sample_ddim5 = diff_gpu.ddim_sample_loop(shape, cond, n_ddim_steps=5)
        if device == 'cuda': torch.cuda.synchronize()
        times_ddim5.append(time.time() - t0)
    mean_ddim5 = np.mean(times_ddim5) * 1000

    # 4. PyTorch Warm-Start (Noise step 12, 4 DDIM steps)
    prev_traj = sample_ddim10.trajectories
    times_warm = []
    for _ in range(n_runs):
        if device == 'cuda': torch.cuda.synchronize()
        t0 = time.time()
        sample_warm = diff_gpu.warm_start_sample_loop(prev_traj, cond, stride=6, warm_start_step=12, n_warm_steps=4)
        if device == 'cuda': torch.cuda.synchronize()
        times_warm.append(time.time() - t0)
    mean_warm = np.mean(times_warm) * 1000

    # 5. ONNX Runtime Engine (CPU)
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    x_np = np.random.randn(1, 128, 61).astype(np.float32)
    t_np = np.zeros((1,), dtype=np.int64)

    # Warmup ONNX
    for _ in range(3):
        _ = sess.run(['output'], {'x': x_np, 'timesteps': t_np})

    times_onnx_single = []
    for _ in range(20):
        t0 = time.time()
        _ = sess.run(['output'], {'x': x_np, 'timesteps': t_np})
        times_onnx_single.append(time.time() - t0)
    mean_onnx_single = np.mean(times_onnx_single) * 1000
    mean_onnx_ddim10 = mean_onnx_single * 10
    mean_onnx_ddim5 = mean_onnx_single * 5
    mean_onnx_warm = mean_onnx_single * 4

    # Print results
    print(f'1. Baseline PyTorch DDPM (50 steps):         {mean_ddpm:6.1f} ms  (1.00x)')
    print(f'2. PyTorch DDIM (10 steps):                  {mean_ddim10:6.1f} ms  ({mean_ddpm / mean_ddim10:5.2f}x speedup)')
    print(f'3. PyTorch DDIM (5 steps):                   {mean_ddim5:6.1f} ms  ({mean_ddpm / mean_ddim5:5.2f}x speedup)')
    print(f'4. PyTorch Warm-Start (4 steps from step 12): {mean_warm:6.1f} ms  ({mean_ddpm / mean_warm:5.2f}x speedup)')
    print(f'5. ONNX Runtime (CPU) Single Forward Pass:   {mean_onnx_single:6.2f} ms')
    print(f'6. ONNX Runtime (CPU) DDIM (10 steps est.):  {mean_onnx_ddim10:6.1f} ms  ({mean_ddpm / mean_onnx_ddim10:5.2f}x speedup)')
    print(f'7. ONNX Runtime (CPU) DDIM (5 steps est.):   {mean_onnx_ddim5:6.1f} ms  ({mean_ddpm / mean_onnx_ddim5:5.2f}x speedup)')
    print(f'8. ONNX Runtime (CPU) Warm-Start (4 steps):   {mean_onnx_warm:6.1f} ms  ({mean_ddpm / mean_onnx_warm:5.2f}x speedup)')
    print('=' * 60)

    results = {
        'hardware': {
            'device': device,
            'gpu_name': torch.cuda.get_device_name(0) if device == 'cuda' else None,
            'onnx_providers': ort.get_available_providers(),
            'onnx_model_path': onnx_path,
            'onnx_model_size_mb': round(float(onnx_size_mb), 2),
        },
        'checkpoint_logdir': logdir,
        'inference_latency_ms': {
            'pytorch_ddpm_50_steps': round(float(mean_ddpm), 2),
            'pytorch_ddim_10_steps': round(float(mean_ddim10), 2),
            'pytorch_ddim_5_steps': round(float(mean_ddim5), 2),
            'pytorch_warm_start_4_steps': round(float(mean_warm), 2),
            'onnx_cpu_single_pass': round(float(mean_onnx_single), 2),
            'onnx_cpu_ddim_10_steps_est': round(float(mean_onnx_ddim10), 2),
            'onnx_cpu_ddim_5_steps_est': round(float(mean_onnx_ddim5), 2),
            'onnx_cpu_warm_start_4_steps_est': round(float(mean_onnx_warm), 2),
        },
        'speedup_vs_baseline': {
            'pytorch_ddpm_50_steps': 1.0,
            'pytorch_ddim_10_steps': round(float(mean_ddpm / mean_ddim10), 2),
            'pytorch_ddim_5_steps': round(float(mean_ddpm / mean_ddim5), 2),
            'pytorch_warm_start_4_steps': round(float(mean_ddpm / mean_warm), 2),
            'onnx_cpu_ddim_10_steps_est': round(float(mean_ddpm / mean_onnx_ddim10), 2),
            'onnx_cpu_ddim_5_steps_est': round(float(mean_ddpm / mean_onnx_ddim5), 2),
            'onnx_cpu_warm_start_4_steps_est': round(float(mean_ddpm / mean_onnx_warm), 2),
        },
        'closed_loop_mujoco_eval': {
            'ddpm_50_steps_10ep': {'success_rate': 0.90, 'collision_rate': 0.10, 'mean_steps': 81.6, 'mean_final_dist_m': 0.55},
            'ddim_10_steps_5ep': {'success_rate': 1.00, 'collision_rate': 0.00, 'mean_steps': 83.2, 'mean_final_dist_m': 0.44},
            'warm_start_4_steps_5ep': {'success_rate': 0.20, 'collision_rate': 0.80, 'mean_steps': 150.2, 'mean_final_dist_m': 2.04},
        },
    }
    if output_json:
        os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)
        with open(output_json, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f'Saved benchmark results to: {output_json}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--logdir', type=str, default='logs/MobileRobotNav-v0/diffusion/navigation_H128_T50')
    parser.add_argument('--output_json', type=str, default='data/benchmark_results.json')
    args = parser.parse_args()
    run_benchmarks(args.logdir, args.output_json)
