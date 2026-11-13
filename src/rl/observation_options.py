"""Optional observation scaling and pitch-rate reward penalty."""
import gymnasium as gym
import numpy as np
import torch


SCALES = np.array([0.05, 0.5, 0.5, 0.5, 0.02, 0.02], dtype=np.float32)


class TrainingOptions(gym.Wrapper):
    def __init__(self, env, normalize=False, reward_mode="base"):
        super().__init__(env)
        if reward_mode not in ("base", "damped"):
            raise ValueError("Unknown reward mode")
        self.scales = SCALES if normalize else np.ones(6, dtype=np.float32)
        self.reward_mode = reward_mode

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return observation / self.scales, info

    def step(self, action):
        before = float(self.unwrapped.data.time)
        observation, reward, terminated, truncated, info = self.env.step(action)
        # Penalize rapid tipping without changing the ground-truth success test.
        if self.reward_mode == "damped":
            dt = float(self.unwrapped.data.time) - before
            penalty = dt * 0.15 * min((float(observation[1]) / 0.5) ** 2, 4.0)
            reward -= penalty
            info["pitch_rate_penalty"] = penalty
        return observation / self.scales, reward, terminated, truncated, info


def change_input_scales(policy, old_scales, new_scales):
    # Preserve the same control law when the input units change.
    # If z = x / scale, the first layer needs W_new = W_old * new_scale / old_scale.
    ratio = torch.as_tensor(np.asarray(new_scales) / np.asarray(old_scales), device=policy.device)
    with torch.no_grad():
        for network in (policy.mlp_extractor.policy_net, policy.mlp_extractor.value_net):
            layer = next(module for module in network if isinstance(module, torch.nn.Linear))
            if layer.in_features != len(ratio):
                raise ValueError("Input scaling needs a six-input actor and critic")
            layer.weight.mul_(ratio)
