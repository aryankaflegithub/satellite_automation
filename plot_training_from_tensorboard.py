from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
import numpy as np
import os

# Your log directory
log_dir = "./logs/ppo_satellite_20251222_173226_1/"

# Find event file
event_files = [f for f in os.listdir(log_dir) if f.startswith('events.out.tfevents')]
event_path = os.path.join(log_dir, event_files[0])

# Load data
ea = EventAccumulator(event_path)
ea.Reload()

# Extract data
ep_reward = ea.Scalars('rollout/ep_rew_mean')
ep_len = ea.Scalars('rollout/ep_len_mean')

reward_steps = np.array([x.step for x in ep_reward])
reward_values = np.array([x.value for x in ep_reward])

len_steps = np.array([x.step for x in ep_len])
len_values = np.array([x.value for x in ep_len])

# Convert steps to millions for x-axis
reward_steps_M = reward_steps / 1e6
len_steps_M = len_steps / 1e6

# Try to get custom error metric
has_error = 'custom/mean_angular_error_deg' in ea.Tags()['scalars']
if has_error:
    angular_error = ea.Scalars('custom/mean_angular_error_deg')
    error_steps = np.array([x.step for x in angular_error]) / 1e6
    error_values = np.array([x.value for x in angular_error])

# Create figure
if has_error:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
else:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Reward
ax = axes[0]
ax.plot(reward_steps_M, reward_values, linewidth=2, color='#2E86AB')
ax.set_xlabel('Timesteps (Millions)', fontsize=12)
ax.set_ylabel('Mean Episode Reward', fontsize=12)
ax.set_title('Training Progress: Episode Reward', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)

# Add final value annotation at top right
final_reward = reward_values[-1]
ax.text(0.95, 0.95, f'Final: {final_reward:.2f}', 
        transform=ax.transAxes,
        fontsize=11, 
        color='black',
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

# Plot 2: Episode Length
ax = axes[1]
ax.plot(len_steps_M, len_values, linewidth=2, color='#A23B72')
ax.set_xlabel('Timesteps (Millions)', fontsize=12)
ax.set_ylabel('Mean Episode Length (steps)', fontsize=12)
ax.set_title('Training Progress: Episode Length', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3)

# Add final value annotation at top right
final_len = len_values[-1]
ax.text(0.95, 0.95, f'Final: {final_len:.1f} steps', 
        transform=ax.transAxes,
        fontsize=11, 
        color='black',
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

# Plot 3: Angular Error (if available)
if has_error:
    ax = axes[2]
    ax.plot(error_steps, error_values, linewidth=2, color='#F18F01')
    ax.set_xlabel('Timesteps (Millions)', fontsize=12)
    ax.set_ylabel('Mean Angular Error (degrees)', fontsize=12)
    ax.set_title('Training Progress: Angular Error', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add final value annotation at top right
    final_error = error_values[-1]
    ax.text(0.95, 0.95, f'Final: {final_error:.2f}°', 
            transform=ax.transAxes,
            fontsize=11, 
            color='black',
            verticalalignment='top',
            horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='black'))

plt.tight_layout()
plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: training_curves.png")
print(f"\nFigure shows training over {reward_steps[-1]/1e6:.1f}M timesteps")
plt.show()