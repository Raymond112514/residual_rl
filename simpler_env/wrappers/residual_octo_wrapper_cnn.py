"""
Residual RL wrapper for Octo policy on SimplerEnv - CNN version.
This version returns only images as observations (no ResNet features, no Octo actions).
"""

import os
import sys
import numpy as np
import torch
import gymnasium
from gymnasium import spaces

sys.path.append("/home/raymond112514/DSRL")
sys.path.append("/home/raymond112514/DSRL/stable_baselines3")
from stable_baselines3.common.vec_env import VecEnvWrapper

import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.policies.octo.octo_model import OctoInference
import cv2

def print_green(text):
    print(f"\033[92m{text}\033[0m")
    
def print_yellow(text):
    print(f"\033[93m{text}\033[0m")

class SimplerEnvGymWrapper(gymnasium.Env):
    def __init__(self, env, max_steps=300):
        super(SimplerEnvGymWrapper, self).__init__()
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space['image']['3rd_view_camera']['rgb']
        self.max_steps = max_steps
        self.instruction = env.get_language_instruction()
        
    def reset(self, seed=None):
        obs, reset_info = self.env.reset()
        self.instruction = self.env.get_language_instruction()
        image = get_image_from_maniskill2_obs_dict(self.env, obs)
        return image, reset_info
    
    def step(self, action):
        obs, reward, success, truncated, info = self.env.step(action)
        image = get_image_from_maniskill2_obs_dict(self.env, obs)
        return image, reward, success, truncated, info
    
    def render(self):
        return
    
    def close(self):
        return

class ResidualOctoEnvWrapper(VecEnvWrapper):
    def __init__(
        self,
        env,
        num_env=1,
        octo_model_type="octo-small",
        octo_policy_setup='widowx_bridge', # or google_robot
        residual_scale=0.1,
        device='cuda' if torch.cuda.is_available() else 'cpu',
    ):
        super().__init__(env)
        self.num_env = num_env
        self.residual_scale = residual_scale
        self.device = device
        self.octo_policy_setup = octo_policy_setup
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.octo_models = []
        for i in range(num_env):
            model = OctoInference(
                model_type=octo_model_type,
                policy_setup=octo_policy_setup,
                init_rng=i, 
            )
            self.octo_models.append(model)
        self.obs = None
        self.instruction = self.venv.envs[0].env.get_language_instruction()
        print(f"Loaded {num_env} Octo model(s): {octo_model_type} with policy setup: {octo_policy_setup}")
        print(f"Language instruction: {self.instruction}")
        
    def reset(self):
        obs = self.venv.reset()
        self.obs = obs
        return obs
    
    def step_async(self, actions):
        octo_actions = []
        for i in range(self.num_env):
            raw_action, action = self.octo_models[i].step(self.obs[i], self.instruction)
            octo_actions.append(np.concatenate([
                action["world_vector"],
                action["rot_axangle"],
                action["gripper"]
            ]))
        octo_actions = np.array(octo_actions)
        actions = octo_actions + self.residual_scale * actions
        self.venv.step_async(actions)
    
    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.obs = obs
        rewards -= 1
        return obs, rewards, dones, infos
    
    def step_rand(self, actions):
        octo_actions = []
        for i in range(self.num_env):
            raw_action, action = self.octo_models[i].step(self.obs[i], self.instruction)
            octo_actions.append(np.concatenate([
                action["world_vector"],
                action["rot_axangle"],
                action["gripper"]
            ]))
        octo_actions = np.array(octo_actions)
        actions = octo_actions + self.residual_scale * actions
        self.venv.step_async(actions)
        obs, rewards, dones, infos = self.venv.step_wait()
        return obs, rewards, dones, infos