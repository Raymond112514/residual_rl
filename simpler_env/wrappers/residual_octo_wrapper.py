import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import gymnasium
from gymnasium import spaces

sys.path.insert(0, "/home/raymond112514/SimplerEnv/stable_baselines3")
sys.path.insert(0, "/home/raymond112514/SimplerEnv")
from stable_baselines3.common.vec_env import VecEnvWrapper

import simpler_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.policies.octo.octo_model import OctoInference

def print_green(text):
    print(f"\033[92m{text}\033[0m")
    
def print_yellow(text):
    print(f"\033[93m{text}\033[0m")

class ResNetFeatureExtractor(nn.Module):
    def __init__(self,  device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        self.device = device
        resnet = models.resnet18(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_extractor.eval()
        self.to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        # ResNet18 feature dimension (512)
        self.output_dim = 512
    
    def forward(self, images):
        if len(images.shape) == 3:
            images = images.unsqueeze(0)
        batch_size = images.shape[0]
        images_tensor = torch.from_numpy(images).float()
        images_tensor = images_tensor.permute(0, 3, 1, 2) / 255.0
        images_tensor = images_tensor.to(self.device)
        images_tensor = (images_tensor - self.mean) / self.std
        with torch.no_grad():
            features = self.feature_extractor(images_tensor)
            features = features.view(batch_size, -1)  
        features_np = features.cpu().numpy()
        return features_np

class SimplerEnvGymWrapper(gymnasium.Env):
    def __init__(self, env):
        super(SimplerEnvGymWrapper, self).__init__()
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space['image']['3rd_view_camera']['rgb']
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
        self.octo_actions = None
        self.instruction = self.venv.envs[0].env.get_language_instruction()
        self.feature_extractor = ResNetFeatureExtractor(device=self.device)

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.feature_extractor.output_dim + 7,),
            dtype=np.float32
        )
        
        print(f"Loaded {num_env} Octo model(s): {octo_model_type} with policy setup: {octo_policy_setup}")
        print(f"Language instruction: {self.instruction}")
        
    def reset(self):
        obs = self.venv.reset()
        self.obs = obs
        octo_actions = []
        for i in range(self.num_env):
            raw_action, action = self.octo_models[i].step(obs[i], self.instruction)
            octo_actions.append(np.concatenate([
                action["world_vector"],
                action["rot_axangle"],
                action["gripper"]
            ]))
        self.octo_actions = np.array(octo_actions)
        features = self.feature_extractor(obs)
        observation = np.concatenate([features, self.octo_actions], axis=-1)
        return observation
    
    def step_async(self, actions):
        actions = self.octo_actions + self.residual_scale * actions
        self.venv.step_async(actions)
    
    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.obs = obs
        rewards -= 1
        octo_actions = []
        for i in range(self.num_env):
            raw_action, action = self.octo_models[i].step(obs[i], self.instruction)
            octo_actions.append(np.concatenate([
                action["world_vector"],
                action["rot_axangle"],
                action["gripper"]
            ]))
        self.octo_actions = np.array(octo_actions)
        features = self.feature_extractor(obs)
        observation = np.concatenate([features, self.octo_actions], axis=-1)
        
        for i in range(self.num_env):
            if dones[i] and "terminal_observation" in infos[i]:
                terminal_obs_raw = infos[i]["terminal_observation"]
                terminal_obs_batched = terminal_obs_raw[np.newaxis, ...] if len(terminal_obs_raw.shape) == 3 else terminal_obs_raw
                raw_action, action = self.octo_models[i].step(terminal_obs_raw, self.instruction)
                terminal_octo_action = np.concatenate([
                    action["world_vector"],
                    action["rot_axangle"],
                    action["gripper"]
                ])
                terminal_features = self.feature_extractor(terminal_obs_batched)
                terminal_observation = np.concatenate([terminal_features[0], terminal_octo_action], axis=-1)
                infos[i]["terminal_observation"] = terminal_observation
        
        return observation, rewards, dones, infos
    
    def step_rand(self, actions):
        actions = self.octo_actions + self.residual_scale * actions
        self.venv.step_async(actions)
        obs, rewards, dones, infos = self.venv.step_wait()
        self.obs = obs
        rewards -= 1
        octo_actions = []
        for i in range(self.num_env):
            raw_action, action = self.octo_models[i].step(obs[i], self.instruction)
            octo_actions.append(np.concatenate([
                action["world_vector"],
                action["rot_axangle"],
                action["gripper"]
            ]))
        self.octo_actions = np.array(octo_actions)
        features = self.feature_extractor(obs)
        observation = np.concatenate([features, self.octo_actions], axis=-1)
        
        # Process terminal observations to match observation space
        for i in range(self.num_env):
            if dones[i] and "terminal_observation" in infos[i]:
                terminal_obs_raw = infos[i]["terminal_observation"]
                terminal_obs_batched = terminal_obs_raw[np.newaxis, ...] if len(terminal_obs_raw.shape) == 3 else terminal_obs_raw
                raw_action, action = self.octo_models[i].step(terminal_obs_raw, self.instruction)
                terminal_octo_action = np.concatenate([
                    action["world_vector"],
                    action["rot_axangle"],
                    action["gripper"]
                ])
                terminal_features = self.feature_extractor(terminal_obs_batched)
                terminal_observation = np.concatenate([terminal_features[0], terminal_octo_action], axis=-1)
                infos[i]["terminal_observation"] = terminal_observation
        
        return observation, rewards, dones, infos