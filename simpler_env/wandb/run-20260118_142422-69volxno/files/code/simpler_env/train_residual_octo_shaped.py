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
from simpler_env.wrappers.residual_octo_wrapper import SimplerEnvGymWrapper, ResidualOctoEnvWrapper
from simpler_env.classifier import Classifier, LabelBuffer

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
import wandb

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
            # Sample residual actions
            if model is not None:
                residual_actions, _ = model.predict(obs, deterministic=False)
            else:
                residual_actions = np.zeros((env.num_envs, env.action_space.shape[0]))
            next_obs, reward, done, info = env.step_rand(residual_actions)
            if log_data and model is not None:
                model.replay_buffer.add(
                    obs=obs,
                    next_obs=next_obs,
                    action=residual_actions,
                    reward=reward,
                    done=done,
                    infos=info,
                )
            for k in range(env.num_envs):
                if not is_success[k]:
                    transition = dict(
                        obs=obs[k] if len(obs.shape) > 1 else obs,
                        action=residual_actions[k] if len(residual_actions.shape) > 1 else residual_actions,
                        reward=reward[k] if isinstance(reward, np.ndarray) else reward,
                        next_obs=next_obs[k] if len(next_obs.shape) > 1 else next_obs,
                        done=done[k] if isinstance(done, np.ndarray) else done
                    )
                    trajectory[k].append(transition)
            is_success = is_success | (reward == 0)
            obs = next_obs
            if reward_total is None:
                reward_total = reward.copy()
            else:
                reward_total += reward
            if all(is_success):
                break
        for k in range(env.num_envs):
            if is_success[k]:
                success_transitions.extend(trajectory[k])
            else:
                failed_transitions.extend(trajectory[k])
        print(f"Rollout {i+1} success rate: {is_success}")
        success.append(np.mean(is_success))
    if log_data and model is not None:
        model.replay_buffer.final_offline_step()
    success_rate = np.mean(success)
    print(f"Rollout success rate: {success_rate:.2%}")
    return success_rate, success_transitions, failed_transitions

def init_zero_residual_weights(model):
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

    def _on_step(self):
        dones = self.locals.get('dones', [])
        for i, info in enumerate(self.locals['infos']):
            episode_ended = False
            episode_length = None
            if 'episode' in info:
                episode_length = info['episode']['l']
                episode_reward = info['episode']['r']
                episode_ended = True
            elif dones[i] or info.get('TimeLimit.truncated', False):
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
        rew = self.locals['rewards']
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
                        'train/classifier_loss': self.locals['self'].logger.name_to_value.get('train/classifier_loss', 0),
                        "train/min_shaped_rewards": self.locals['self'].logger.name_to_value.get('train/min_shaped_rewards', 0),
                        "train/max_shaped_rewards": self.locals['self'].logger.name_to_value.get('train/max_shaped_rewards', 0),
                        "train/mean_shaped_rewards": self.locals['self'].logger.name_to_value.get('train/mean_shaped_rewards', 0),
                    }
                    if iep_len_mean is not None:
                        log_dict["train/ep_len_mean"] = iep_len_mean
                    if 'train/classifier_loss' in self.locals['self'].logger.name_to_value:
                        log_dict["train/classifier_loss"] = self.locals['self'].logger.name_to_value['train/classifier_loss']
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
                for i in range(self.eval_episodes):
                    print(f"Evaluating episode {i+1}/{self.eval_episodes}")
                    obs = self.logging_env.reset()
                    success_i = np.zeros(obs.shape[0] if len(obs.shape) > 1 else 1)

                    for t in range(self.max_steps):
                        action, _ = agent.predict(obs, deterministic=deterministic)
                        next_obs, reward, done, info = self.logging_env.step(action)
                        obs = next_obs
                        for k in range(len(success_i)):
                            success_i[k] = max(success_i[k], int(info[k]['success']))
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
    # Base arguments
    parser = argparse.ArgumentParser(description="Residual RL training on Octo for SimplerEnv with reward shaping")
    parser.add_argument("--task", type=str, default="widowx_put_eggplant_in_basket",
                       choices=simpler_env.ENVIRONMENTS,
                       help="Task name")
    parser.add_argument("--max_steps", type=int, default=120, help="Maximum steps per episode")
    parser.add_argument("--octo_model_type", type=str, default="octo-small",
                       choices=["octo-small", "octo-base"],
                       help="Octo model type")
    parser.add_argument("--residual_scale", type=float, default=0.01,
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
    parser.add_argument("--use_classifier", action="store_true",
                       help="Use classifier for reward shaping")
    parser.add_argument("--classifier_weight", type=float, default=0.1,
                       help="Weight for classifier reward")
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
            name=args.name if args.name else args.task + "_shaped",
            monitor_gym=True,
            save_code=True,
            config=vars(args),
        )
    
    def make_env():
        env = simpler_env.make(args.task)
        wrapper = SimplerEnvGymWrapper(env)
        return wrapper
    
    env = DummyVecEnv([make_env])
    env = ResidualOctoEnvWrapper(
        env,
        num_env=1,
        octo_model_type=args.octo_model_type,
        residual_scale=args.residual_scale,
    )
    
    print(f"Environment created: {args.task}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    classifier = None
    label_buffer = None
    if args.use_classifier:
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0] * args.action_horizon
        classifier = Classifier(
            obs_dim=obs_dim,
            action_dim=action_dim,
        ).to(device)
        label_buffer = LabelBuffer(
            obs_dim=obs_dim,
            act_dim=action_dim,
            max_size=1000000
        )
        print(f"Initialized classifier: obs_dim={obs_dim}, action_dim={action_dim}")
    
    # Use tanh activation function and layer normalization
    activation_fn = torch.nn.Tanh
    post_linear_modules = [torch.nn.LayerNorm for _ in range(args.use_layer_norm)]
    policy_kwargs = dict(
        net_arch=dict(pi=args.net_arch, qf=args.net_arch),
        activation_fn=activation_fn,
        log_std_init=-4.0,
        post_linear_modules=post_linear_modules,
        n_critics=args.n_critics,
        standard_gauss_init=args.standard_gauss_init,
    )
    if args.ep_train_freq:
        train_freq = (args.train_freq, "episode")
    else:
        train_freq = args.train_freq
    
    # Set classifier parameters if using classifier
    if args.use_classifier and classifier is not None and label_buffer is not None:
        print("Using classifier for reward shaping")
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
            device=device,
            classifier=classifier,
            label_buffer=label_buffer,
            reward_type="classifier",
            scale=args.classifier_weight,
            update_classifier=True,
        )
    else:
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
        model=model,
        env=env,
        num_rollouts=args.init_rollouts,
        max_steps=args.max_steps,
        log_data=True
    )
    
    # Populate label buffer and train classifier on initial rollouts
    if args.use_classifier and classifier is not None and label_buffer is not None:
        print("\n" + "="*50)
        print("Populating label buffer and training classifier on initial rollouts")
        print("="*50)
        
        # Add successful transitions to label buffer
        for data in success_transitions:
            obs = data['obs']
            action = data['action']
            action = action.reshape(-1)
            label_buffer.add(obs, action, 1)
        
        # Add failed transitions to label buffer
        for data in failed_transitions:
            obs = data['obs']
            action = data['action']
            action = action.reshape(-1)
            label_buffer.add(obs, action, 0)
        
        print(f"Label buffer size: {len(label_buffer)} (success: {len(success_transitions)}, failed: {len(failed_transitions)})")
        
        # Train classifier
        if len(label_buffer) > 0:
            print("Training classifier...")
            for step in range(10):
                obs, action, label = label_buffer.sample(10)
                
                obs = torch.from_numpy(obs).to(device).float()
                action = torch.from_numpy(action).to(device).float()
                label = torch.from_numpy(label).to(device).float()
                loss = classifier.update(obs, action, label)
                print(f"Classifier step {step}: loss = {loss:.4f}")
            print("Classifier training complete")
    
    if args.use_wandb:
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

    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

