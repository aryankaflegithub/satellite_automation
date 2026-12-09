import argparse
import numpy as np
from pathlib import Path
from typing import Optional
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environment import SatelliteAttitudeEnv
from pid_controller import CascadePIDController, run_pid_episode
from visualization import (
    SatelliteVisualizer, 
    visualize_comparison, 
    plot_multiple_episodes
)

def run_rl_episode_vecenv(
    model: PPO,
    env,  # VecEnv (possibly VecNormalize wrapped)
    deterministic: bool = True,
    initial_obs: Optional[np.ndarray] = None
) -> dict:
    """Run episode with a VecEnv (compatible with VecNormalize)."""
    if initial_obs is not None:
        obs = initial_obs
    else:
        obs = env.reset()
    
    total_reward = 0
    errors = []
    actions = []
    angular_vels = []
    quaternions = []
    
    done = False
    step = 0
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, rewards, dones, infos = env.step(action)
        
        reward = rewards[0] if hasattr(rewards, '__len__') else rewards
        done = dones[0] if hasattr(dones, '__len__') else dones
        info = infos[0] if isinstance(infos, list) else infos
        
        total_reward += reward
        errors.append(info['angular_error_deg'])
        actions.append(action[0].tolist() if len(action.shape) > 1 else action.tolist())
        angular_vels.append(info['angular_velocity'])
        quaternions.append(info['quaternion'])
        
        step += 1
    
    return {
        'reward': total_reward,
        'length': step,
        'final_error': errors[-1],
        'min_error': min(errors),
        'mean_error': np.mean(errors),
        'errors': errors,
        'actions': actions,
        'angular_vels': angular_vels,
        'quaternions': quaternions,
        'success': errors[-1] < 5.0,
        'success_score': max(0.0, 100.0 * (1.0 - errors[-1] / 180.0))
    }


def compare_controllers(
    model_path: Optional[str] = None,
    stats_path: Optional[str] = None,
    n_episodes: int = 200,
    sensor_noise: bool = True,
    save_dir: str = "./comparison_results",
    seed: int = 42,
    failure_threshold_deg: float = 180.0
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("Controller Comparison: Untrained PPO vs Trained PPO vs Cascade PID")
    print(f"Episodes: {n_episodes}")
    print(f"Sensor noise: {'Enabled' if sensor_noise else 'Disabled'}")
    if model_path:
        print(f"Trained RL Model: {model_path}")
    if stats_path:
        print(f"VecNormalize Stats: {stats_path}")
    
    def make_env():
        return SatelliteAttitudeEnv(
            random_initial_state=True,
            max_steps=500,
            sensor_noise=sensor_noise,
            failure_threshold_deg=180.0  # Don't terminate early for fair comparison
        )
    
    cascade_pid = CascadePIDController()
    
    # Load trained model
    trained_model = None
    vec_normalize_stats = None
    if model_path:
        model_path = Path(model_path)
        if not model_path.exists() and not model_path.with_suffix('.zip').exists():
            print(f"Warning: Model not found at {model_path}")
        else:
            if not model_path.suffix:
                model_path = model_path.with_suffix('.zip')
            print(f"\nLoading trained RL model from {model_path}")
            trained_model = PPO.load(str(model_path))
            print("Model loaded successfully!")
            
            # Try to find VecNormalize stats
            if stats_path is None:
                # Auto-detect stats path based on model path
                possible_stats = [
                    model_path.parent / f"{model_path.stem}_vecnormalize.pkl",
                    model_path.parent / f"{model_path.stem.replace('_final', '')}_final_vecnormalize.pkl",
                ]
                for p in possible_stats:
                    if p.exists():
                        stats_path = str(p)
                        print(f"Auto-detected VecNormalize stats: {stats_path}")
                        break
            
            if stats_path and Path(stats_path).exists():
                vec_normalize_stats = stats_path
                print(f"Using VecNormalize stats from: {stats_path}")
            else:
                print("WARNING: VecNormalize stats not found! Trained model may perform poorly.")
                print("  Use --stats to specify the .pkl file path")
    
    print("\nRunning comparison episodes")
    
    untrained_ppo_results = []
    trained_ppo_results = []
    cascade_pid_results = []
    
    for ep in range(n_episodes):
        # Create fresh environments for each episode
        
        # --- Run Untrained PPO ---
        env = DummyVecEnv([make_env])
        # Reset with seed
        base_env = env.envs[0]
        base_env.reset(seed=seed + ep)
        env.reset()
        
        untrained_model = PPO("MlpPolicy", env, verbose=0)
        result = run_rl_episode_vecenv(untrained_model, env, deterministic=False)
        untrained_ppo_results.append(result)
        env.close()
        
        # --- Run Trained PPO (with VecNormalize if available) ---
        if trained_model:
            env = DummyVecEnv([make_env])
            if vec_normalize_stats:
                env = VecNormalize.load(vec_normalize_stats, env)
                env.training = False
                env.norm_reward = False
            
            # Reset with seed
            if hasattr(env, 'venv'):
                base_env = env.venv.envs[0]
            else:
                base_env = env.envs[0]
            base_env.reset(seed=seed + ep)
            env.reset()
            
            result = run_rl_episode_vecenv(trained_model, env, deterministic=True)
            trained_ppo_results.append(result)
            env.close()
        
        # --- Run Cascade PID ---
        env_pid = make_env()
        env_pid.reset(seed=seed + ep)
        cascade_pid.reset()
        result = run_pid_episode(env_pid, cascade_pid)
        cascade_pid_results.append(result)
        env_pid.close()
        
        print(f"  Episode {ep + 1}/{n_episodes} completed")
    
    def aggregate_results(results_list, name):
        rewards = [r['reward'] for r in results_list]
        final_errors = [r['final_error'] for r in results_list]
        min_errors = [r['min_error'] for r in results_list]
        lengths = [r['length'] for r in results_list]
        successes = [r['success'] for r in results_list]
        success_scores = [r.get('success_score', max(0.0, 100.0 * (1.0 - r['final_error'] / 180.0))) for r in results_list]
        
        return {
            'name': name,
            'mean_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'mean_final_error': np.mean(final_errors),
            'std_final_error': np.std(final_errors),
            'mean_min_error': np.mean(min_errors),
            'mean_length': np.mean(lengths),
            'std_length': np.std(lengths),
            'success_rate': np.mean(successes) * 100,
            'alignment_score': np.mean(success_scores),
            'all_results': results_list
        }
    
    # Build summary in desired order
    summary = {}
    summary['Untrained PPO'] = aggregate_results(untrained_ppo_results, 'Untrained PPO')
    if trained_ppo_results:
        summary['Trained PPO'] = aggregate_results(trained_ppo_results, 'Trained PPO')
    summary['Cascade PID'] = aggregate_results(cascade_pid_results, 'Cascade PID')
    
    # Print table in requested format
    print("\n" + "=" * 100)
    print("COMPARISON SUMMARY")
    print("=" * 100)
    print(f"{'Controller':<15} {'Mean Final Error':<20} {'Success Rate (<5°)':<20} {'Alignment Score':<16} {'Mean Reward':<18} {'Mean Episode Length':<20}")
    print("-" * 100)
    
    for name, stats in summary.items():
        final_err_str = f"{stats['mean_final_error']:.1f}° ± {stats['std_final_error']:.1f}°"
        success_str = f"{stats['success_rate']:.1f}%"
        alignment_str = f"{stats['alignment_score']:.1f}%"
        reward_str = f"{stats['mean_reward']:.1f} ± {stats['std_reward']:.1f}"
        length_str = f"{stats['mean_length']:.0f} steps"
        
        print(f"{name:<15} {final_err_str:<20} {success_str:<20} {alignment_str:<16} {reward_str:<18} {length_str:<20}")
    
    print("=" * 100)
    
    print("\nGenerating comparison plots")
    
    # Prepare results for plotting
    results_to_plot = [untrained_ppo_results[0]]
    labels = ['Untrained PPO']
    
    if trained_ppo_results:
        results_to_plot.append(trained_ppo_results[0])
        labels.append('Trained PPO')
    
    results_to_plot.append(cascade_pid_results[0])
    labels.append('Cascade PID')
    
    fig = plot_multiple_episodes(
        results_to_plot, 
        labels,
        save_path=str(save_dir / 'controller_comparison.png')
    )
    plt.close(fig)
    
    if trained_ppo_results:
        # Run a DEDICATED comparison episode with IDENTICAL initial conditions
        print("\nRunning dedicated comparison episode with identical initial conditions...")
        
        # Step 1: Create a reference environment to get initial conditions
        ref_env = make_env()
        ref_obs, ref_info = ref_env.reset(seed=seed)
        initial_quaternion = ref_env.dynamics.quaternion.copy()
        initial_angular_velocity = ref_env.dynamics.angular_velocity.copy()
        target_direction = ref_env.target_direction.copy()
        # Convert target direction back to lat/lon for reset options
        target_lat = np.degrees(np.arcsin(target_direction[2]))
        target_lon = np.degrees(np.arctan2(target_direction[1], target_direction[0]))
        initial_error = ref_info['angular_error_deg']
        print(f"  Initial error: {initial_error:.1f}°")
        ref_env.close()
        
        # Step 2: Run PID with these exact initial conditions
        # Step 2: Run PID with these exact initial conditions
        env_pid = make_env()
        obs_pid, info_pid = env_pid.reset(options={
            'initial_quaternion': initial_quaternion.tolist(),
            'initial_angular_velocity': initial_angular_velocity.tolist(),
            'target_lat': target_lat,
            'target_lon': target_lon
        })
        cascade_pid.reset()
        
        # Inline PID execution to prevent re-resetting
        pid_total_reward = 0
        pid_errors = []
        pid_actions = []
        pid_angular_vels = []
        
        pid_done = False
        pid_step = 0
        while not pid_done:
            # Extract state from observation
            # Obs: [qx, qy, qz, qw, wx, wy, wz, tx, ty, tz, err]
            # But the PID controller expects raw values usually passed from env wrapper?
            # Wait, PID controller computes control from quaternion, angular_velocity, target_direction
            # which are available in obs.
            
            p_quaternion = obs_pid[:4]
            p_angular_velocity = obs_pid[4:7]
            p_target_direction = obs_pid[7:10]
            
            p_action = cascade_pid.compute_control(p_quaternion, p_angular_velocity, p_target_direction)
            obs_pid, p_reward, p_terminated, p_truncated, info_pid = env_pid.step(p_action)
            
            pid_total_reward += p_reward
            pid_errors.append(info_pid['angular_error_deg'])
            pid_actions.append(p_action.tolist())
            pid_angular_vels.append(info_pid['angular_velocity'])
            
            if p_terminated or p_truncated:
                pid_done = True
            
            pid_step += 1
            if pid_step >= 500: # Safety break
                pid_done = True
        
        pid_result_matched = {
            'reward': pid_total_reward,
            'length': pid_step,
            'final_error': pid_errors[-1],
            'min_error': min(pid_errors),
            'mean_error': np.mean(pid_errors),
            'errors': pid_errors,
            'actions': pid_actions,
            'angular_vels': pid_angular_vels,
            'success': pid_errors[-1] < 5.0
        }
        env_pid.close()
        
        # Step 3: Run Trained RL with same initial conditions
        env_rl = DummyVecEnv([make_env])
        if vec_normalize_stats:
            env_rl = VecNormalize.load(vec_normalize_stats, env_rl)
            env_rl.training = False
            env_rl.norm_reward = False
        
        if hasattr(env_rl, 'venv'):
            base_env_rl = env_rl.venv.envs[0]
        else:
            base_env_rl = env_rl.envs[0]
            
        # First reset to initialize everything
        env_rl.reset()
        
        # Now force the exact state we want on the underlying environment
        # We access the underlying env directly to bypass VecNormalize's potential interference during reset
        obs_exact, _ = base_env_rl.reset(options={
            'initial_quaternion': initial_quaternion.tolist(),
            'initial_angular_velocity': initial_angular_velocity.tolist(),
            'target_lat': target_lat,
            'target_lon': target_lon
        })
        
        # Since we're using VecNormalize, strict manual observation update might be needed
        # But for DummyVecEnv with 1 env, we can just feed the raw observation through normalize_obs
        if isinstance(env_rl, VecNormalize):
            obs_exact = env_rl.normalize_obs(obs_exact)
        
        # Wrap in batch dimension
        obs_exact = np.expand_dims(obs_exact, axis=0)
        
        rl_result_matched = run_rl_episode_vecenv(
            trained_model, 
            env_rl, 
            deterministic=True,
            initial_obs=obs_exact
        )
        env_rl.close()
        
        print(f"  PID final error: {pid_result_matched['final_error']:.1f}°")
        print(f"  RL final error: {rl_result_matched['final_error']:.1f}°")
        
        fig = visualize_comparison(
            pid_result_matched,
            rl_result_matched,
            save_path=str(save_dir / 'pid_vs_rl_detailed.png')
        )
        plt.close(fig)
    
    # Box plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    ax = axes[0]
    data = [[r['final_error'] for r in untrained_ppo_results]]
    labels_box = ['Untrained PPO']
    if trained_ppo_results:
        data.append([r['final_error'] for r in trained_ppo_results])
        labels_box.append('Trained PPO')
    data.append([r['final_error'] for r in cascade_pid_results])
    labels_box.append('Cascade PID')
    
    bp = ax.boxplot(data, tick_labels=labels_box, patch_artist=True)
    colors = ['#d62728', '#2ca02c', '#1f77b4']
    for patch, color in zip(bp['boxes'], colors[:len(data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('Final Error (degrees)')
    ax.set_title('Final Error Distribution')
    ax.grid(True, alpha=0.3, axis='y')
    
    ax = axes[1]
    data = [[r['reward'] for r in untrained_ppo_results]]
    if trained_ppo_results:
        data.append([r['reward'] for r in trained_ppo_results])
    data.append([r['reward'] for r in cascade_pid_results])
    
    bp = ax.boxplot(data, tick_labels=labels_box, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors[:len(data)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel('Total Reward')
    ax.set_title('Reward Distribution')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'distribution_comparison.png', dpi=150)
    print(f"Saved: {save_dir / 'distribution_comparison.png'}")
    plt.close()
    
    viz = SatelliteVisualizer()
    
    best_cascade = min(cascade_pid_results, key=lambda r: r['final_error'])
    best_idx = cascade_pid_results.index(best_cascade)
    
    env = make_env()
    obs, info = env.reset(seed=seed + best_idx)
    cascade_pid.reset()
    
    quaternions = [info['quaternion']]
    target_dirs = [env.target_direction.tolist()]
    errors = []
    
    done = False
    while not done:
        quaternion = obs[:4]
        angular_velocity = obs[4:7]
        target_direction = obs[7:10]
        
        action = cascade_pid.compute_control(
            quaternion, angular_velocity, target_direction
        )
        obs, reward, terminated, truncated, info = env.step(action)
        
        quaternions.append(info['quaternion'])
        target_dirs.append(target_direction.tolist())
        errors.append(info['angular_error_deg'])
        done = terminated or truncated
    
    fig = viz.plot_static(
        quaternion=np.array(quaternions[-1]),
        target_direction=np.array(target_dirs[-1]),
        errors=errors,
        title="Cascade PID Final State"
    )
    plt.savefig(save_dir / 'cascade_pid_final_state.png', dpi=150)
    print(f"Saved: {save_dir / 'cascade_pid_final_state.png'}")
    plt.close()
    
    env.close()
    
    print(f"\nAll results saved to: {save_dir}")
    
    return summary


def main():
    parser = argparse.ArgumentParser(
        description='Compare Untrained PPO, Trained PPO, and Cascade PID controllers for satellite attitude control'
    )
    
    parser.add_argument('--model', type=str, default=None, help='Path to trained RL model (.zip file)')
    parser.add_argument('--stats', type=str, default=None, help='Path to VecNormalize stats (.pkl file)')
    parser.add_argument('--n-episodes', type=int, default=200, help='Number of episodes per controller (default: 10)')
    parser.add_argument('--no-noise', action='store_true', help='Disable sensor noise')
    parser.add_argument('--save-dir', type=str, default='./comparison_results', help='Directory to save results')
    parser.add_argument('--seed', type=int, default=2024, help='Random seed')
    parser.add_argument('--failure-threshold', type=float, default=180.0, help='Failure threshold in degrees (default: 180)')
    
    args = parser.parse_args()
    
    compare_controllers(
        model_path=args.model,
        stats_path=args.stats,
        n_episodes=args.n_episodes,
        sensor_noise=not args.no_noise,
        save_dir=args.save_dir,
        seed=args.seed,
        failure_threshold_deg=args.failure_threshold
    )


if __name__ == "__main__":
    main()
