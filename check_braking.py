import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from environment import SatelliteAttitudeEnv

def check_braking_physics(model_path, stats_path=None):
    # 1. Setup Environment
    def make_env():
        # Ensure we use the same config as training
        return SatelliteAttitudeEnv(max_steps=500, random_initial_state=True)
    
    env = DummyVecEnv([make_env])
    if stats_path:
        env = VecNormalize.load(stats_path, env)
        env.training = False
        env.norm_reward = False

    model = PPO.load(model_path)
    
    # 2. Physics Constants (from environment default config)
    MAX_TORQUE = 1.0
    INERTIA = 1.0  # approximate if diagonal is [1,1,1]
    MAX_ACCEL = MAX_TORQUE / INERTIA
    
    print(f"Physics Config: Max Accel = {MAX_ACCEL} rad/s²")
    
    # 3. Run Episode
    obs = env.reset()
    violations = 0
    
    print("\nChecking Braking Distance vs Distance to Target...")
    print(f"{'Step':<5} {'Error(°)' :<10} {'Vel(°/s)':<10} {'StopDist(°)' :<12} {'Status'}")
    print("-" * 50)
    
    
    for i in range(500):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        info = info[0]
        
        # Get true state from info
        error_rad = np.radians(info['angular_error_deg'])
        error_deg = info['angular_error_deg']
        
        # Velocity magnitude
        w = info['angular_velocity'] # rad/s
        w_deg = np.degrees(w)
        
        # Required stopping distance: d = v^2 / (2*a)
        # Using 90% of max accel to be safe
        stopping_dist_rad = (w ** 2) / (2 * (0.9 * MAX_ACCEL))
        stopping_dist_deg = np.degrees(stopping_dist_rad)
        
        status = "OK"
        if stopping_dist_rad > error_rad:
            status = "VIOLATION - CANNOT STOP IN TIME"
            violations += 1
            
        if i % 20 == 0 or status.startswith("VIOLATION"):
            # Only print every 20 steps OR if violation
            if errors_deg := info['angular_error_deg'] > 1.0: # Only care if error > 1 degree
                 print(f"{i:<5} {error_deg:<10.2f} {w_deg:<10.2f} {stopping_dist_deg:<12.2f} {status}")

        if done[0]:
            break
            
    print(f"\nTotal Steps: {i+1}")
    print(f"Braking Violations: {violations}")
    if violations > 0:
        print("CONCLUSION: The agent drives too fast to physically stop at the target.")
    else:
        print("CONCLUSION: The agent respects physics limits.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--stats', default=None)
    args = parser.parse_args()
    
    check_braking_physics(args.model, args.stats)
