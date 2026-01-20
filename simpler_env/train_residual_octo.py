"""
Training script for residual RL on Octo policy for SimplerEnv.
Adapted from train_libero_residual.py for SimplerEnv.
"""

import os
os.environ["DISPLAY"] = ""

import argparse
import numpy as np
import torch

import simpler_env
from simpler_env.wrappers.residual_octo_wrapper import SimplerEnvGymWrapper, ResidualOctoEnvWrapper
import sys
sys.path.append("/home/raymond112514/SimplerEnv")
sys.path.append("/home/raymond112514/SimplerEnv/stable_baselines3")
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available, logging will be disabled")


def collect_rollouts(model, env, num_rollouts, max_steps, log_data=False):
    """
    Collect rollouts using the environment and compute success rate.
    
    Args:
        model: RL model (can be None for zero residual actions)
        env: Environment with residual wrapper
        num_rollouts: Number of rollouts to collect
        max_steps: Maximum steps per episode
        log_data: Whether to log data to replay buffer
    
    Returns:
        success_rate: Mean success rate across all rollouts
        success_transitions: List of successful transitions
        failed_transitions: List of failed transitions
    """
    success = []
    success_transitions = []
    failed_transitions = []
    
    for i in range(num_rollouts):
        print(f"Rollout {i+1}/{num_rollouts}")
        obs = env.reset()
        trajectory = [[] for _ in range(env.num_envs)]
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        
        for step in range(max_steps):
            # Use step_rand to get next observation and residual action
            next_obs, reward, done, info, action_residual_out = env.step_rand(model=model)
            
            # Process action residual output
            if len(action_residual_out.shape) > 2:
                action_residual_out = action_residual_out.reshape(-1, action_residual_out.shape[1] * action_residual_out.shape[2])
            elif len(action_residual_out.shape) == 1 and env.num_envs > 1:
                action_residual_out = action_residual_out.reshape(env.num_envs, -1)
            
            # Scale action if model is provided
            if model is not None:
                action_residual_out = model.policy.scale_action(action_residual_out)
            
            # Log data to replay buffer if requested
            if log_data and model is not None:
                model.replay_buffer.add(
                    obs=obs,
                    next_obs=next_obs,
                    action=action_residual_out,
                    reward=reward,
                    done=done,
                    infos=info,
                )
            
            # Store transitions
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(
                        obs=obs[k] if len(obs.shape) > 1 else obs,
                        action=action_residual_out[k] if len(action_residual_out.shape) > 1 else action_residual_out,
                        reward=reward[k] if isinstance(reward, np.ndarray) else reward,
                        next_obs=next_obs[k] if len(next_obs.shape) > 1 else next_obs,
                        done=done[k] if isinstance(done, np.ndarray) else done
                    )
                    trajectory[k].append(transition)
            
            # Check for success (in SimplerEnv, success is in info dict)
            success_flags = np.zeros(env.num_envs, dtype=bool)
            for k in range(env.num_envs):
                if isinstance(info, list) and k < len(info):
                    # Check info dict for success flag
                    if 'success' in info[k]:
                        success_flags[k] = bool(info[k]['success'])
                    elif 'episode_stats' in info[k] and 'success' in info[k]['episode_stats']:
                        success_flags[k] = bool(info[k]['episode_stats']['success'])
                elif isinstance(info, dict):
                    # Single environment case
                    if 'success' in info:
                        success_flags[0] = bool(info['success'])
                    elif 'episode_stats' in info and 'success' in info['episode_stats']:
                        success_flags[0] = bool(info['episode_stats']['success'])
            
            is_success = is_success | success_flags
            
            obs = next_obs
            
            # Accumulate rewards
            if reward_total is None:
                reward_total = reward.copy() if isinstance(reward, np.ndarray) else np.array([reward])
            else:
                if isinstance(reward, np.ndarray):
                    reward_total += reward
                else:
                    reward_total += np.array([reward])
            
            # Early termination if all environments succeeded
            if all(is_success):
                break
        
        # Determine final success for each environment from the last info
        # Use the success flags we've been tracking, but also check final info
        final_success_flags = is_success.copy()
        
        # Double-check with final info dict
        for k in range(env.num_envs):
            if isinstance(info, list) and k < len(info):
                if 'success' in info[k]:
                    final_success_flags[k] = bool(info[k]['success'])
                elif 'episode_stats' in info[k] and 'success' in info[k]['episode_stats']:
                    final_success_flags[k] = bool(info[k]['episode_stats']['success'])
            elif isinstance(info, dict) and k == 0:
                # Single environment case
                if 'success' in info:
                    final_success_flags[0] = bool(info['success'])
                elif 'episode_stats' in info and 'success' in info['episode_stats']:
                    final_success_flags[0] = bool(info['episode_stats']['success'])
        
        success_flags = final_success_flags
        print(f"Success flags: {success_flags}, Reward total: {reward_total}")
        
        # Store transitions
        for k in range(env.num_envs):
            if success_flags[k] if isinstance(success_flags, np.ndarray) else success_flags:
                success_transitions.extend(trajectory[k])
            else:
                failed_transitions.extend(trajectory[k])
        
        # Compute success rate for this rollout
        success_rate = np.mean(success_flags) if isinstance(success_flags, np.ndarray) else float(success_flags)
        success.append(success_rate)
        print(f"Rollout {i+1} success rate: {success_rate:.2%}")
    
    # Finalize replay buffer if logging
    if log_data and model is not None:
        model.replay_buffer.final_offline_step()
    
    overall_success_rate = np.mean(success)
    print(f"\nOverall success rate: {overall_success_rate:.2%} ({np.sum(success)}/{len(success)} successful)")
    
    return overall_success_rate, success_transitions, failed_transitions


def init_zero_residual_weights(model):
    """Initialize residual policy weights to zero."""
    actor = model.policy.actor
    if hasattr(actor, 'mu'):
        if isinstance(actor.mu, torch.nn.Linear):
            torch.nn.init.zeros_(actor.mu.weight)
            if actor.mu.bias is not None:
                torch.nn.init.zeros_(actor.mu.bias)
        elif isinstance(actor.mu, torch.nn.Sequential):
            for layer in actor.mu:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.zeros_(layer.weight)
                    if layer.bias is not None:
                        torch.nn.init.zeros_(layer.bias)
    return model


class CustomWandbCallback(BaseCallback):
    """Custom callback for wandb logging and evaluation."""
    def __init__(self, log_freq=1000, use_wandb=True, name=None, logging_env=None, 
                 eval_interval=1000, eval_episodes=5, verbose=0, max_steps=300):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.name = name
        self.logging_env = logging_env
        self.eval_episodes = eval_episodes
        self.eval_interval = eval_interval
        self.success_rate = 0
        self.success_count = 0
        self.max_steps = max_steps
        self.timesteps = 0

    def _on_step(self):
        # Track episodes and successes only when episodes actually complete
        for info in self.locals['infos']:
            if 'episode' in info:
                # Episode actually completed
                episode_length = info['episode']['l']
                episode_reward = info['episode']['r']
                self.episode_lengths.append(episode_length)
                self.success_count += 1
                
                # Check for success flag in info
                success_flag = False
                if 'success' in info:
                    success_flag = bool(info['success'])
                    if success_flag:
                        self.success_rate += 1
                elif 'episode_stats' in info and 'success' in info['episode_stats']:
                    success_flag = bool(info['episode_stats']['success'])
                    if success_flag:
                        self.success_rate += 1
                
                # Debug print: episode ended
                print(f"[EPISODE END] Step {self.timesteps}, Length: {episode_length}, "
                      f"Reward: {episode_reward:.2f}, Success: {success_flag}")
        
        rew = self.locals['rewards'] + np.ones_like(self.locals['rewards'])
        self.episode_rewards.append(np.mean(rew))
        
        self.timesteps += self.locals.get('n_envs', 1)
        
        if self.n_calls % self.log_freq == 0:
            if len(self.episode_rewards) > 0:
                ep_len_mean = np.mean(self.episode_lengths) if len(self.episode_lengths) > 0 else 0.0
                ep_rew_mean = np.mean(self.episode_rewards)
                success_rate = self.success_rate / max(self.success_count, 1)
                
                if self.use_wandb:
                    wandb.log({
                        "train/ep_len_mean": ep_len_mean,
                        "train/success_rate": success_rate,
                        "train/ep_rew_mean": ep_rew_mean,
                        "train/timesteps": self.num_timesteps,
                        "train/ent_coef": self.locals['self'].logger.name_to_value.get('train/ent_coef', 0),
                        "train/actor_loss": self.locals['self'].logger.name_to_value.get('train/actor_loss', 0),
                        "train/critic_loss": self.locals['self'].logger.name_to_value.get('train/critic_loss', 0),
                        "train/ent_coef_loss": self.locals['self'].logger.name_to_value.get('train/ent_coef_loss', 0),
                    }, step=self.timesteps)
                print(f"Step {self.timesteps}: "
                      f"Mean reward: {ep_rew_mean:.2f}, "
                      f"Mean length: {ep_len_mean:.1f}, "
                      f"Success rate: {success_rate:.2%}")
                self.episode_rewards = []
                self.episode_lengths = []
                self.success_rate = 0
                self.success_count = 0

        if self.timesteps % self.eval_interval == 0:
            self.evaluate(self.locals['self'], deterministic=False)
        return True

    def evaluate(self, agent, deterministic=False):
        """Evaluate agent on logging environment."""
        if self.eval_episodes > 0 and self.logging_env is not None:
            with torch.no_grad():
                success = []
                for i in range(self.eval_episodes):
                    obs = self.logging_env.reset()
                    success_i = np.zeros(obs.shape[0] if len(obs.shape) > 1 else 1)

                    for t in range(self.max_steps):
                        action, _ = agent.predict(obs, deterministic=deterministic)
                        next_obs, reward, done, info = self.logging_env.step(action)
                        obs = next_obs
                        # Check for success
                        for k in range(len(success_i)):
                            if isinstance(info, list) and k < len(info):
                                if 'success' in info[k]:
                                    success_i[k] = max(success_i[k], int(info[k]['success']))
                            elif isinstance(info, dict) and k == 0:
                                if 'success' in info:
                                    success_i[0] = max(success_i[0], int(info['success']))
                        if all(done):
                            break
                    success.extend(success_i if isinstance(success_i, np.ndarray) else [success_i])
                success_rate = np.mean(success)
                if self.use_wandb:
                    if deterministic:
                        wandb.log({
                            "eval/success_rate_deterministic": success_rate
                        }, step=self.timesteps)
                    else:
                        wandb.log({
                            "eval/success_rate": success_rate
                        }, step=self.timesteps)
                print(f"\n[EVAL] Step {self.timesteps}: Success rate: {success_rate:.2%}\n")


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Residual RL training on Octo for SimplerEnv")
    
    # Environment arguments
    parser.add_argument("--task", type=str, default="widowx_put_eggplant_in_basket",
                       choices=simpler_env.ENVIRONMENTS,
                       help="Task name")
    parser.add_argument("--max_steps", type=int, default=300, help="Maximum steps per episode")
    
    # Octo arguments
    parser.add_argument("--octo_model_type", type=str, default="octo-small",
                       choices=["octo-small", "octo-base"],
                       help="Octo model type")
    parser.add_argument("--residual_scale", type=float, default=0.1,
                       help="Scale factor for residual actions")
    parser.add_argument("--action_horizon", type=int, default=1,
                       help="Action horizon for residual policy")
    
    # Training arguments
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    parser.add_argument("--tau", type=float, default=0.005, help="Target update rate")
    parser.add_argument("--train_freq", type=int, default=2, help="Update frequency")
    parser.add_argument("--ep_train_freq", action="store_true", help="Train frequency in episodes")
    parser.add_argument("--utd", type=int, default=20, help="Gradient steps per update")
    parser.add_argument("--discount", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--ent_coef", type=float, default=-1, help="Entropy coefficient (-1 for auto)")
    parser.add_argument("--target_ent", type=float, default=0, help="Target entropy (-1 for auto)")
    parser.add_argument("--activation", type=str, default='tanh', choices=['tanh', 'relu', 'silu'],
                       help="Activation function")
    parser.add_argument("--use_layer_norm", type=int, default=1, help="Number of layer norm modules")
    parser.add_argument("--net_arch", type=int, nargs='+', default=[1024, 1024, 1024],
                       help="Network architecture")
    parser.add_argument("--n_critics", type=int, default=2, help="Number of critic networks")
    parser.add_argument("--standard_gauss_init", action="store_true",
                       help="Standard gaussian initialization")
    parser.add_argument("--offline_mix_ratio", type=float, default=-1,
                       help="Offline data mix ratio")
    
    # Rollout collection arguments
    parser.add_argument("--init_rollouts", type=int, default=20,
                       help="Initial rollouts for replay buffer")
    
    # Training control
    parser.add_argument("--total_timesteps", type=int, default=1000000,
                       help="Total training timesteps")
    
    # Logging arguments
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--name", type=str, default="", help="Experiment name")
    parser.add_argument("--wandb_project", type=str, default="simpler_env_residual",
                       help="Wandb project name")
    parser.add_argument("--eval_interval", type=int, default=1000,
                       help="Evaluation interval in timesteps")
    parser.add_argument("--eval_episodes", type=int, default=5,
                       help="Number of episodes for evaluation")
    
    args = parser.parse_args()
    
    # Set num_env to 1
    args.num_env = 1
    
    # Initialize wandb
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.init(
            project=args.wandb_project,
            name=args.name if args.name else args.task,
            monitor_gym=True,
            save_code=True,
            config=vars(args),
        )
    
    # Create environment
    def make_env():
        env = simpler_env.make(args.task)
        wrapper = SimplerEnvGymWrapper(env, max_steps=args.max_steps, image_size=256)
        return wrapper
    
    # Create vectorized environment
    if args.num_env > 1:
        env = make_vec_env(make_env, n_envs=args.num_env, vec_env_cls=SubprocVecEnv)
    else:
        env = DummyVecEnv([make_env])
    
    # Wrap with residual Octo wrapper
    env = ResidualOctoEnvWrapper(
        env,
        num_env=args.num_env,
        octo_model_type=args.octo_model_type,
        residual_scale=args.residual_scale,
        action_horizon=args.action_horizon,
    )
    
    print(f"Environment created: {args.task}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create new model
    if args.activation == 'tanh':
        activation_fn = torch.nn.Tanh
    elif args.activation == 'relu':
        activation_fn = torch.nn.ReLU
    elif args.activation == 'silu':
        activation_fn = torch.nn.SiLU
    
    post_linear_modules = None
    if args.use_layer_norm > 0:
        post_linear_modules = [torch.nn.LayerNorm for _ in range(args.use_layer_norm)]
    
    policy_kwargs = dict(
        net_arch=dict(pi=args.net_arch, qf=args.net_arch),
        activation_fn=activation_fn,
        log_std_init=-4.0,
        post_linear_modules=post_linear_modules,
        n_critics=args.n_critics,
        standard_gauss_init=args.standard_gauss_init,
    )
    replay_buffer_kwargs = dict(
        offline_mix_ratio=args.offline_mix_ratio,
    )
    
    if args.ep_train_freq:
        train_freq = (args.train_freq, "episode")
    else:
        train_freq = args.train_freq
    
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        buffer_size=4000000,
        learning_starts=1,
        batch_size=args.batch_size,
        tau=args.tau,
        gamma=args.discount,
        train_freq=train_freq,
        gradient_steps=args.utd,
        action_noise=None,
        optimize_memory_usage=False,
        ent_coef="auto" if args.ent_coef == -1 else args.ent_coef,
        target_update_interval=1,
        target_entropy="auto" if args.target_ent == -1 else args.target_ent,
        use_sde=False,
        sde_sample_freq=-1,
        tensorboard_log=f"./logs/sac_simpler_env/",
        verbose=1,
        policy_kwargs=policy_kwargs,
        replay_buffer_kwargs=replay_buffer_kwargs,
        device=device,
    )
    
    # Initialize residual weights to zero
    model = init_zero_residual_weights(model)
    
    # Create eval environment
    eval_env = DummyVecEnv([make_env])
    eval_env = ResidualOctoEnvWrapper(
        eval_env,
        num_env=1,
        octo_model_type=args.octo_model_type,
        residual_scale=args.residual_scale,
        action_horizon=args.action_horizon,
    )
    
    # Create callback
    logging_callback = CustomWandbCallback(
        log_freq=args.max_steps,
        use_wandb=args.use_wandb,
        name=args.name if args.name else None,
        logging_env=eval_env,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
    )
    
    # Initial evaluation
    # logging_callback.evaluate(model)
    
    # Collect initial rollouts
    print("\n" + "="*50)
    print("Collecting initial rollouts with zero residual (Octo only)")
    print("="*50)
    rollout_success_rate, success_transitions, failed_transitions = collect_rollouts(
        model=None,
        env=env,
        num_rollouts=args.init_rollouts,
        max_steps=args.max_steps,
        log_data=True
    )
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.log({'eval/rollout_success_rate': rollout_success_rate})
    
    # Training loop
    print("\n" + "="*50)
    print("Starting training")
    print("="*50)
    model.learn(
        total_timesteps=args.total_timesteps,
        callback=logging_callback,
        reset_num_timesteps=True
    )
    
    # Final evaluation
    print("\n" + "="*50)
    print("Final evaluation")
    print("="*50)
    final_success_rate, _, _ = collect_rollouts(
        model=model,
        env=eval_env,
        num_rollouts=args.eval_episodes * 2,
        max_steps=args.max_steps,
        log_data=False
    )
    print(f"Final success rate: {final_success_rate:.2%}")
    
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.log({"eval/final_success_rate": final_success_rate})
        wandb.finish()
    
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

