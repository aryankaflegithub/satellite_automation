import numpy as np
import matplotlib.pyplot as plt

def robust_reward(error_rad, velocity_rad_s):
    # 1. Global Guide (Linear) - Provides gradient EVERYWHERE
    # Range: [0, 1]
    global_guide = 1.0 - (error_rad / np.pi)
    
    # 2. Precision Guide (Exponential) - Strong pull near target
    # Range: [0, 1]
    # Using -2.0 gives a wider basin than -5.0
    precision = np.exp(-2.0 * error_rad)
    
    # 3. Damping (Velocity Penalty)
    # Scaled to be significant (e.g., 0.1 at 1 rad/s)
    damping = 0.1 * velocity_rad_s
    
    return 0.5 * global_guide + 0.5 * precision - damping

def plot_reward_landscape():
    errors = np.linspace(0, np.pi, 100)
    velocities = [0.0, 0.5, 1.0]
    
    plt.figure(figsize=(10, 6))
    
    for v in velocities:
        rewards = [robust_reward(e, v) for e in errors]
        plt.plot(np.degrees(errors), rewards, label=f'Vel = {v} rad/s')
        
    plt.xlabel('Error (deg)')
    plt.ylabel('Reward')
    plt.title('Robust Reward Landscape')
    plt.grid(True)
    plt.legend()
    plt.savefig('reward_landscape.png')
    print("Saved reward_landscape.png")

    # Check values
    print(f"Reward at 180 deg, 0 vel: {robust_reward(np.pi, 0):.3f} (Should be low but > -inf)")
    print(f"Reward at 90 deg, 0 vel:  {robust_reward(np.pi/2, 0):.3f}")
    print(f"Reward at 10 deg, 0 vel:  {robust_reward(np.radians(10), 0):.3f}")
    print(f"Reward at 0 deg, 0 vel:   {robust_reward(0, 0):.3f} (Max)")
    
    # Check stopping incentive
    # At 10 deg, is it better to be stopped or moving fast?
    r_slow = robust_reward(np.radians(10), 0.1)
    r_fast = robust_reward(np.radians(10), 1.0)
    print(f"\nAt 10 degrees:")
    print(f"  Reward (Vel=0.1): {r_slow:.3f}")
    print(f"  Reward (Vel=1.0): {r_fast:.3f}")
    if r_slow > r_fast:
        print("  PASS: Agent prefers slowing down.")
    else:
        print("  FAIL: Agent prefers going fast.")

if __name__ == "__main__":
    plot_reward_landscape()
