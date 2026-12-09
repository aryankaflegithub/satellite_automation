import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from environment import SatelliteAttitudeEnv

def diagnose_episode(model_path, stats_path=None):
    # Create env
    def make_env():
        return SatelliteAttitudeEnv(max_steps=500, random_initial_state=True, terminate_on_success=False)
    
    env = DummyVecEnv([make_env])
    
    # Load stats if available
    if stats_path and Path(stats_path).exists():
        print(f"Loading stats from {stats_path}")
        env = VecNormalize.load(stats_path, env)
        env.training = False
        env.norm_reward = False
        
    # Load model
    print(f"Loading model from {model_path}")
    model = PPO.load(model_path)
    
    # Run episode
    obs = env.reset()
    
    errors = []
    velocities = []
    actions = []
    rewards = []
    
    print("Running diagnostic episode...")
    for i in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        
        info = info[0]
        errors.append(info['angular_error_deg'])
        velocities.append(info['angular_velocity'])
        actions.append(np.linalg.norm(action[0]))
        rewards.append(reward[0])
        
        if done[0]:
            break
            
    # Plotting
    print("Generating plots...")
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
    
    steps = range(len(errors))
    
    # 1. Angular Error
    axes[0].plot(steps, errors, color='#4472C4', linewidth=2)
    axes[0].axhline(0, color='black', linestyle='--', alpha=0.3)
    axes[0].set_ylabel('Error (°)')
    axes[0].set_title('Angular Error (Overshoot check)')
    axes[0].grid(True, alpha=0.3)
    
    # 2. Angular Velocity
    axes[1].plot(steps, velocities, color='#ED7D31', linewidth=2)
    axes[1].axhline(0, color='black', linestyle='--', alpha=0.3)
    axes[1].set_ylabel('Velocity (rad/s)')
    axes[1].set_title('Angular Velocity (Stability check)')
    axes[1].grid(True, alpha=0.3)
    
    # 3. Action Magnitude
    axes[2].plot(steps, actions, color='#70AD47', linewidth=2)
    axes[2].set_ylabel('Action Norm')
    axes[2].set_title('Control Effort (Bang-bang check)')
    axes[2].grid(True, alpha=0.3)
    
    # 4. Reward
    axes[3].plot(steps, rewards, color='#A5A5A5', linewidth=2)
    axes[3].set_ylabel('Reward')
    axes[3].set_xlabel('Step')
    axes[3].set_title('Instantaneous Reward (Dominant term check)')
    axes[3].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = 'diagnostic_plot.png'
    plt.savefig(output_file, dpi=150)
    print(f"Saved diagnostic plot to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to .zip model file')
    parser.add_argument('--stats', help='Path to .pkl stats file')
    args = parser.parse_args()
    
    diagnose_episode(args.model, args.stats)
