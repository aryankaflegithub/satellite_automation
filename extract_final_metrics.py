from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import os

# Your log directory
log_dir = "./logs/ppo_satellite_20251222_173226_1/"

# Find the event file
event_files = [f for f in os.listdir(log_dir) if f.startswith('events.out.tfevents')]

if not event_files:
    print("ERROR: No event files found!")
    exit()

event_path = os.path.join(log_dir, event_files[0])
print(f"Loading: {event_path}\n")

# Load the data
ea = EventAccumulator(event_path)
ea.Reload()

# Print available metrics
print("=== AVAILABLE METRICS ===")
scalar_tags = ea.Tags()['scalars']
for tag in scalar_tags:
    print(f"  - {tag}")

print("\n" + "="*50)
print("=== FINAL TRAINING METRICS ===")
print("="*50 + "\n")

# Extract final values
try:
    # Episode reward
    ep_reward = ea.Scalars('rollout/ep_rew_mean')
    print(f"Final Episode Reward: {ep_reward[-1].value:.2f}")
    print(f"  (at timestep: {ep_reward[-1].step:,})")
    
    # Episode length
    ep_len = ea.Scalars('rollout/ep_len_mean')
    print(f"\nFinal Episode Length: {ep_len[-1].value:.1f} steps")
    
    # Try to get custom metrics
    if 'custom/mean_angular_error_deg' in scalar_tags:
        angular_error = ea.Scalars('custom/mean_angular_error_deg')
        print(f"\nFinal Mean Angular Error: {angular_error[-1].value:.2f}°")
    
    # Success rate if available
    if 'rollout/success_rate' in scalar_tags:
        success = ea.Scalars('rollout/success_rate')
        print(f"\nFinal Success Rate: {success[-1].value*100:.1f}%")
    
    # Training losses
    if 'train/policy_loss' in scalar_tags:
        policy_loss = ea.Scalars('train/policy_loss')
        print(f"\nFinal Policy Loss: {policy_loss[-1].value:.4f}")
    
    if 'train/value_loss' in scalar_tags:
        value_loss = ea.Scalars('train/value_loss')
        print(f"Final Value Loss: {value_loss[-1].value:.4f}")
    
    # Total timesteps
    print(f"\n{'='*50}")
    print(f"Total Training Timesteps: {ep_reward[-1].step:,}")
    print(f"{'='*50}")
    
    # Initial vs Final comparison
    print(f"\n=== LEARNING PROGRESS ===")
    print(f"Initial Reward (step 0): {ep_reward[0].value:.2f}")
    print(f"Final Reward: {ep_reward[-1].value:.2f}")
    print(f"Improvement: {ep_reward[-1].value - ep_reward[0].value:.2f} ({((ep_reward[-1].value / ep_reward[0].value - 1) * 100):.1f}% increase)")

except KeyError as e:
    print(f"\nMetric not found: {e}")
    print("\nAvailable metrics:")
    for tag in scalar_tags:
        print(f"  - {tag}")