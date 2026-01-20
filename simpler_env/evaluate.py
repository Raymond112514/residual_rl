import os
os.environ["DISPLAY"] = ""
import argparse
import numpy as np
import torch
import imageio
import sys

sys.path.insert(0, "/home/raymond112514/SimplerEnv/stable_baselines3")
sys.path.insert(0, "/home/raymond112514/SimplerEnv")

import simpler_env
from simpler_env.wrappers.residual_octo_wrapper_cnn import SimplerEnvGymWrapper, ResidualOctoEnvWrapper

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, NatureCNN
from gymnasium import spaces
import torch.nn as nn
import torch as th
import wandb

def print_green(text):
    print(f"\033[92m{text}\033[0m")

def collect_rollouts(model, env, num_rollouts, max_steps, log_data=False):
    success = []
    success_transitions = []
    failed_transitions = []
    for i in range(num_rollouts):
        print(f"Collecting rollout {i+1}/{num_rollouts}")
        obs = env.reset()
        trajectory = [[] for _ in range(env.num_envs)]
        reward_total = None
        is_success = np.zeros(env.num_envs, dtype=bool)
        for step in range(max_steps):
            # Collect rollout from base policy, no residual actions 
            next_obs, reward, done, info, action_residual_out = env.step_rand(model=None)
            if model is not None:
                action_residual_out = model.policy.scale_action(action_residual_out)
            if log_data and model is not None:
                model.replay_buffer.add(
                    obs=obs,
                    next_obs=next_obs,
                    action=action_residual_out,
                    reward=reward,
                    done=done,
                    infos=info,
                )
            for k in range(env.num_envs):
                if not is_success[k]:
                    obs_k = obs[k] if len(obs.shape) > 1 else obs
                    next_obs_k = next_obs[k] if len(next_obs.shape) > 1 else next_obs
                    
                    transition = dict(
                        obs=obs_k,
                        action=action_residual_out[k] if len(action_residual_out.shape) > 1 else action_residual_out,
                        reward=reward[k] if isinstance(reward, np.ndarray) else reward,
                        next_obs=next_obs_k,
                        done=done[k] if isinstance(done, np.ndarray) else done
                    )
                    trajectory[k].append(transition)
            
            success_flags = np.array([bool(info[k]['success']) for k in range(env.num_envs)])
            is_success = is_success | success_flags
            obs = next_obs
            if reward_total is None:
                reward_total = reward.copy() if isinstance(reward, np.ndarray) else np.array([reward])
            else:
                reward_total += reward
            if all(is_success):
                break
        final_success_flags = is_success.copy()
        print(f"Final success flags: {final_success_flags}")
        success_flags = final_success_flags
        for k in range(env.num_envs):
            if success_flags[k] if isinstance(success_flags, np.ndarray) else success_flags:
                success_transitions.extend(trajectory[k])
            else:
                failed_transitions.extend(trajectory[k])
        success_rate = np.mean(success_flags) if isinstance(success_flags, np.ndarray) else float(success_flags)
        success.append(success_rate)
    if log_data and model is not None:
        model.replay_buffer.final_offline_step()
    overall_success_rate = np.mean(success)
    print(f"\nOverall success rate: {overall_success_rate:.2%} ({np.sum(success)}/{len(success)} successful)")
    return overall_success_rate, success_transitions, failed_transitions

def init_zero_residual_weights(model):
    actor = model.policy.actor
    if hasattr(actor, 'mu'):
        if isinstance(actor.mu, torch.nn.Sequential):
            for layer in actor.mu:
                if isinstance(layer, torch.nn.Linear):
                    torch.nn.init.zeros_(layer.weight)
                    if layer.bias is not None:
                        torch.nn.init.zeros_(layer.bias)
        elif isinstance(actor.mu, torch.nn.Linear):
            torch.nn.init.zeros_(actor.mu.weight)
            if actor.mu.bias is not None:
                torch.nn.init.zeros_(actor.mu.bias)
        elif isinstance(actor.mu, torch.nn.ModuleList):
            for module in actor.mu:
                if isinstance(module, torch.nn.Linear):
                    torch.nn.init.zeros_(module.weight)
                    if module.bias is not None:
                        torch.nn.init.zeros_(module.bias)
                elif isinstance(module, torch.nn.Sequential):
                    for layer in module:
                        if isinstance(layer, torch.nn.Linear):
                            torch.nn.init.zeros_(layer.weight)
                            if layer.bias is not None:
                                torch.nn.init.zeros_(layer.bias)
    return model

class CustomWandbCallback(BaseCallback):
    def __init__(self, log_freq=1000, use_wandb=True, name=None, logging_env=None, eval_interval=1000, eval_episodes=5, verbose=0, max_steps=90):
        super().__init__(verbose)
        self.log_freq = log_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.use_wandb = use_wandb
        self.name = name
        self.logging_env = logging_env
        self.eval_episodes = eval_episodes
        self.eval_interval = eval_interval
        self.success_rate = 0
        self.success_count = 0
        self.max_steps = max_steps
        self.timesteps = 0
        self.num_envs = 1

    def _on_step(self):
        dones = self.locals.get('dones', [])
        for i, info in enumerate(self.locals['infos']):
            episode_ended = False
            episode_length = None
            if 'episode' in info:
                episode_length = info['episode']['l']
                episode_reward = info['episode']['r']
                episode_ended = True
            elif (i < len(dones) and dones[i]) or info.get('TimeLimit.truncated', False):
                episode_length = info.get('elapsed_steps', None)
                if episode_length is not None:
                    episode_ended = True
            if episode_ended and episode_length is not None:
                self.episode_lengths.append(episode_length)
                self.success_count += 1
                success_flag = bool(info['success'])
                if success_flag:
                    self.success_rate += 1
                print(f"[EPISODE END] Step {self.timesteps}, Length: {episode_length}, Success: {success_flag}")
        rew = self.locals['rewards'] + np.ones_like(self.locals['rewards'])
        self.episode_rewards.append(np.mean(rew))
        self.timesteps += self.locals.get('n_envs', 1)
        if self.n_calls % self.log_freq == 0:
            if len(self.episode_rewards) > 0:
                iep_len_mean = np.mean(self.episode_lengths) if len(self.episode_lengths) > 0 else None
                ep_rew_mean = np.mean(self.episode_rewards)
                success_rate = self.success_rate / max(self.success_count, 1)
                if self.use_wandb:
                    log_dict = {
                        "train/success_rate": success_rate,
                        "train/ep_rew_mean": ep_rew_mean,
                        "train/timesteps": self.num_timesteps,
                        "train/ent_coef": self.locals['self'].logger.name_to_value.get('train/ent_coef', 0),
                        "train/actor_loss": self.locals['self'].logger.name_to_value.get('train/actor_loss', 0),
                        "train/critic_loss": self.locals['self'].logger.name_to_value.get('train/critic_loss', 0),
                        "train/ent_coef_loss": self.locals['self'].logger.name_to_value.get('train/ent_coef_loss', 0),
                    }
                    if iep_len_mean is not None:
                        log_dict["train/ep_len_mean"] = iep_len_mean
                    wandb.log(log_dict, step=self.timesteps)
                ep_len_str = f"{iep_len_mean:.1f}" if iep_len_mean is not None else "N/A"
                print(f"Step {self.timesteps}: "
                      f"Mean reward: {ep_rew_mean:.2f}, "
                      f"Mean length: {ep_len_str}, "
                      f"Success rate: {success_rate:.2%}")
                self.episode_rewards = []
                self.episode_lengths = []
                self.success_rate = 0
                self.success_count = 0
        if self.timesteps % self.eval_interval == 0:
            self.evaluate(self.locals['self'], deterministic=False)
        return True

    def evaluate(self, agent, deterministic=False):
        if self.eval_episodes > 0 and self.logging_env is not None:
            with torch.no_grad():
                success = []
                trajectory_images = []
                for i in range(self.eval_episodes):
                    print(f"Evaluating episode {i+1}/{self.eval_episodes}")
                    obs = self.logging_env.reset()
                    success_i = np.zeros(self.num_envs)
                    initial_images = self.logging_env.get_current_images()
                    trajectory_images.append(initial_images[0].copy())

                    for t in range(self.max_steps):
                        action, _ = agent.predict(obs, deterministic=deterministic)
                        next_obs, reward, done, info = self.logging_env.step(action)
                        current_images = self.logging_env.get_current_images()
                        trajectory_images.append(current_images[0].copy())
                        obs = next_obs
                        for k in range(len(success_i)):
                            success_i[k] = max(success_i[k], int(info[k]['success']))
                        if all(done):
                            break
                    success.extend(success_i if isinstance(success_i, np.ndarray) else [success_i])
                
                if len(trajectory_images) > 0:
                    pass
                    # try:
                    #     os.makedirs("media", exist_ok=True)
                    #     gif_path = os.path.join("media", f"{self.timesteps}.gif")
                    #     imageio.mimsave(gif_path, trajectory_images, fps=10)
                    #     print(f"\n[EVAL] Saved trajectory GIF to {gif_path} ({len(trajectory_images)} frames)")
                    # except Exception as e:
                    #     print(f"\n[EVAL] Warning: Failed to save GIF: {e}")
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
    # Base arguments
    parser = argparse.ArgumentParser(description="Residual RL training on Octo for SimplerEnv with reward shaping")
    parser.add_argument("--task", type=str, default="widowx_put_eggplant_in_basket",
                       choices=simpler_env.ENVIRONMENTS,
                       help="Task name")
    parser.add_argument("--max_steps", type=int, default=120, help="Maximum steps per episode")
    parser.add_argument("--octo_model_type", type=str, default="octo-small",
                       choices=["octo-small", "octo-base"],
                       help="Octo model type")
    parser.add_argument("--residual_scale", type=float, default=0.001,
                       help="Scale factor for residual actions")
    parser.add_argument("--action_horizon", type=int, default=1,
                       help="Action horizon for residual policy")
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
    parser.add_argument("--cnn_output_dim", type=int, default=256,
                       help="CNN feature extractor output dimension")
    parser.add_argument("--no_normalize_images", action="store_true",
                       help="Disable image normalization (default: normalize images by dividing by 255)")
    
    # Rollout collection arguments
    parser.add_argument("--init_rollouts", type=int, default=20,
                       help="Initial rollouts for replay buffer")
    parser.add_argument("--total_timesteps", type=int, default=1000000,
                       help="Total training timesteps")
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb for logging")
    parser.add_argument("--name", type=str, default="", help="Experiment name")
    parser.add_argument("--wandb_project", type=str, default="simpler_env_residual",
                       help="Wandb project name")
    parser.add_argument("--eval_interval", type=int, default=1000,
                       help="Evaluation interval in timesteps")
    parser.add_argument("--eval_episodes", type=int, default=20,
                       help="Number of episodes for evaluation")
    args = parser.parse_args()
    
    args.num_env = 1
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.name if args.name else args.task + "_cnn",
            monitor_gym=True,
            save_code=True,
            config=vars(args),
        )
        
    env = simpler_env.make(args.task)
    
    def make_env():
        env = simpler_env.make(args.task)
        env = SimplerEnvGymWrapper(env, max_steps=args.max_steps)
        return env
    
    env = DummyVecEnv([make_env])
    env = ResidualOctoEnvWrapper(
        env,
        num_env=args.num_env,
        octo_model_type=args.octo_model_type,
        residual_scale=args.residual_scale,
    )
    
    print(f"Environment created: {args.task}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    images = []
    for i in range(20):
        obs = env.reset()
        is_success = np.zeros(args.num_env, dtype=bool)
        zero_actions = np.zeros((args.num_env, env.action_space.shape[0]))
        for step in range(args.max_steps):
            obs, reward, done, info = env.step(zero_actions)
            is_success = is_success | (reward == 0)
            images.append(obs[0].copy())
        print(f"Episode {i+1}: Success: {is_success}")
    
    imageio.mimsave("images.mp4", images, fps=20)
    
    env.close()


if __name__ == "__main__":
    main()

