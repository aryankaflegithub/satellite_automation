import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from environment import SatelliteAttitudeEnv
from pid_controller import PIDController, CascadePIDController
from dynamics import latlon_to_direction


def run_controller_episode(
    env,  # Can be SatelliteAttitudeEnv or VecEnv
    controller,
    controller_type: str = "pid",
    model: Optional[PPO] = None,
    max_steps: int = 300,
    initial_obs: Optional[np.ndarray] = None
) -> Dict:
    """Run a controller episode and collect trajectory data.
    
    Uses info['angular_error_deg'], info['quaternion'], info['angular_velocity'] 
    from each step for reliable data collection.
    """
    if initial_obs is not None:
        obs = initial_obs
    else:
        obs = env.reset()
        # Handle different return types
        if isinstance(obs, tuple):
            obs, _ = obs
    
    if controller_type == "pid" and controller is not None:
        controller.reset()
    
    # Access target_direction safely
    if hasattr(env, 'get_attr'):
        target_dir = env.get_attr('target_direction')[0]
    elif hasattr(env, 'venv'):
        target_dir = env.venv.envs[0].target_direction
    elif hasattr(env, 'envs'):
        target_dir = env.envs[0].target_direction
    else:
        target_dir = env.target_direction

    trajectory = {
        'quaternions': [],
        'angular_velocities': [],
        'errors': [],
        'rewards': [],
        'actions': [],
        'cumulative_reward': [],
        'target_direction': target_dir.tolist(),
        'steps': 0
    }
    
    total_reward = 0
    done = False
    step = 0
    
    while not done and step < max_steps:
        
        # --- SELECT ACTION ---
        if controller_type == "rl" and model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            # Handle observations for PID (might be vectorized or single)
            current_obs = obs
            if isinstance(obs, np.ndarray) and len(obs.shape) > 1:
                current_obs = obs[0]
            
            quaternion = current_obs[:4]
            angular_velocity = current_obs[4:7]
            target_direction = current_obs[7:10]
            action = controller.compute_control(
                quaternion, angular_velocity, target_direction
            )
            
            # If env is vectorized, action needs to be a list/array for step
            if isinstance(obs, np.ndarray) and len(obs.shape) > 1:
                action = np.array([action])

        # --- STEP ENVIRONMENT ---
        step_result = env.step(action)
        
        # Handle different step return signatures
        if len(step_result) == 5:
            # Gymnasium: obs, reward, terminated, truncated, info
            obs, reward, terminated, truncated, info = step_result
            done = terminated or truncated
        else:
            # SB3 VecEnv: obs, reward, done, info
            obs, reward, done_arr, info = step_result
            done = done_arr[0] if hasattr(done_arr, '__len__') else done_arr
        
        # Handle vectorized returns
        if isinstance(reward, (list, np.ndarray)):
            reward = reward[0]
        if isinstance(info, list):
            info = info[0]
        
        # --- STORE DATA FROM INFO (reliable method) ---
        # Convert to native Python types for JSON serialization
        quat = info['quaternion']
        quat = quat.tolist() if hasattr(quat, 'tolist') else list(quat)
        ang_vel = info['angular_velocity']
        ang_vel = ang_vel.tolist() if hasattr(ang_vel, 'tolist') else list(ang_vel)
        error = float(info['angular_error_deg'])
        
        trajectory['quaternions'].append(quat)
        trajectory['angular_velocities'].append(ang_vel)
        trajectory['errors'].append(error)
        
        action_log = action
        if hasattr(action, "__len__") and len(action) == 1 and isinstance(action[0], (list, np.ndarray)):
            action_log = action[0]
        trajectory['actions'].append(action_log.tolist() if hasattr(action_log, 'tolist') else list(action_log))
        
        total_reward += float(reward)
        trajectory['rewards'].append(float(reward))
        trajectory['cumulative_reward'].append(float(total_reward))
        
        step += 1
    
    trajectory['steps'] = int(step)
    trajectory['final_error'] = float(trajectory['errors'][-1]) if trajectory['errors'] else 180.0
    trajectory['total_reward'] = float(total_reward)
    trajectory['success'] = bool(trajectory['final_error'] < 5.0)
    
    return trajectory


def generate_trajectories_for_targets(
    targets: List[Dict],
    model_path: Optional[str] = None,
    output_dir: str = "./visualize/data",
    max_steps: int = 300,
    seed: int = 42
) -> Dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create a factory function for consistent env creation
    def make_env():
        return SatelliteAttitudeEnv(
            random_initial_state=False,
            max_steps=max_steps,
            sensor_noise=False
        )
    
    # RL environment setup (with VecNormalize if stats available)
    rl_model = None
    rl_env = None
    stats_path = None
    
    if model_path:
        model_path = Path(model_path)
        if model_path.exists() or model_path.with_suffix('.zip').exists():
            if not model_path.suffix:
                model_path = model_path.with_suffix('.zip')
            print(f"Loading RL model from {model_path}...")
            rl_model = PPO.load(str(model_path))
            print("Model loaded!")
            
            # Check for normalization stats
            possible_stats = [
                model_path.parent / f"{model_path.stem}_vecnormalize.pkl",
                model_path.with_suffix('.pkl'),
                Path(str(model_path).replace("_final.zip", "_final_vecnormalize.pkl"))
            ]
            
            for p in possible_stats:
                if p.exists():
                    stats_path = p
                    break
            
            if stats_path:
                print(f"Loading normalization stats from {stats_path}")
                
                # Create VecEnv wrapped with VecNormalize for RL
                rl_env = DummyVecEnv([make_env])
                rl_env = VecNormalize.load(str(stats_path), rl_env)
                rl_env.training = False
                rl_env.norm_reward = False
                print("Normalization stats loaded and applied.")
            else:
                print("WARNING: No normalization stats found! Model might perform poorly.")
                rl_env = DummyVecEnv([make_env])
    
    pid = CascadePIDController()
    
    all_data = {
        'trajectories': [],
        'metadata': {
            'max_steps': max_steps,
            'dt': 0.01,
            'has_rl': rl_model is not None
        }
    }

    for i, target in enumerate(targets):
        lat, lon = target['lat'], target['lon']
        print(f"Generating trajectory {i+1}/{len(targets)}: lat={lat}, lon={lon}")
        
        target_dir = latlon_to_direction(lat, lon)
        
        options = {
            'target_lat': lat,
            'target_lon': lon,
            'initial_quaternion': [1.0, 0.0, 0.0, 0.0],
            'initial_angular_velocity': [0.0, 0.0, 0.0]
        }
        
        trajectory_data = {
            'target': {'lat': lat, 'lon': lon},
            'target_direction': target_dir.tolist(),
            'pid': None,
            'rl': None
        }
        
        # --- PID RUN (on raw environment) ---
        pid_env = make_env()
        obs, info = pid_env.reset(seed=seed + i, options=options)
        pid.reset()
        trajectory_data['pid'] = run_controller_episode(
            pid_env, pid, controller_type="pid", max_steps=max_steps, initial_obs=obs
        )
        pid_env.close()
        
        # --- TRAINED RL RUN (on VecNormalize environment) ---
        if rl_model and rl_env is not None:
            # Reset the underlying env with options
            base_env = rl_env.venv.envs[0] if hasattr(rl_env, 'venv') else rl_env.envs[0]
            raw_obs, info = base_env.reset(seed=seed + i, options=options)
            
            # Normalize the observation for RL
            if hasattr(rl_env, 'normalize_obs'):
                obs = rl_env.normalize_obs(raw_obs)
            else:
                obs = raw_obs
            obs = np.expand_dims(obs, axis=0)  # Batch dimension
            
            trajectory_data['rl'] = run_controller_episode(
                rl_env, None, controller_type="rl", model=rl_model, max_steps=max_steps, initial_obs=obs
            )
            
            # --- UNTRAINED RL RUN ---
            print(f"Generating untrained RL trajectory...")
            from stable_baselines3 import PPO as PPO_untrained
            untrained_model = PPO_untrained("MlpPolicy", rl_env, verbose=0)
            
            raw_obs, info = base_env.reset(seed=seed + i, options=options)
            if hasattr(rl_env, 'normalize_obs'):
                obs = rl_env.normalize_obs(raw_obs)
            else:
                obs = raw_obs
            obs = np.expand_dims(obs, axis=0)
            
            trajectory_data['untrained'] = run_controller_episode(
                rl_env, None, controller_type="rl", model=untrained_model, max_steps=max_steps, initial_obs=obs
            )
        
        all_data['trajectories'].append(trajectory_data)
    
    if rl_env is not None:
        rl_env.close()
    
    output_file = output_dir / "trajectories.json"
    with open(output_file, 'w') as f:
        json.dump(all_data, f, indent=2)
    print(f"\nTrajectories saved to {output_file}")
    
    return all_data


def generate_grid_trajectories(
    lat_range: tuple = (-60, 60),
    lon_range: tuple = (-180, 180),
    lat_step: int = 30,
    lon_step: int = 45,
    model_path: Optional[str] = None,
    output_dir: str = "./visualize/data"
):

    targets = []
    for lat in range(lat_range[0], lat_range[1] + 1, lat_step):
        for lon in range(lon_range[0], lon_range[1] + 1, lon_step):
            targets.append({'lat': lat, 'lon': lon})
    
    print(f"Generating {len(targets)} trajectories...")
    return generate_trajectories_for_targets(targets, model_path, output_dir)


def main():
    parser = argparse.ArgumentParser(
        description='Export RL/PID trajectories for web visualization'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default=None,
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./visualize/data',
    )
    parser.add_argument(
        '--grid',
        action='store_true',
    )
    parser.add_argument(
        '--lat',
        type=float,
        default=27.7172,
    )
    parser.add_argument(
        '--lon',
        type=float,
        default=85.3240,
    )
    parser.add_argument(
        '--max-steps',
        type=int,
        default=300,
    )
    
    args = parser.parse_args()
    
    if args.grid:
        generate_grid_trajectories(
            model_path=args.model,
            output_dir=args.output_dir
        )
    else:
        targets = [
            {'lat': args.lat, 'lon': args.lon},
            {'lat': 27.7172, 'lon': 85.3240},
            {'lat': 0, 'lon': 0},
            {'lat': 40.7128, 'lon': -74.0060},
            {'lat': -33.8688, 'lon': 151.2093},
            {'lat': 35.6762, 'lon': 139.6503},
        ]
        generate_trajectories_for_targets(
            targets,
            model_path=args.model,
            output_dir=args.output_dir,
            max_steps=args.max_steps
        )


if __name__ == "__main__":
    main()
