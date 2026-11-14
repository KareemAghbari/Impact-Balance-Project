"""Gradually apply the resting constraint after initial balance learning."""
from functools import partial

import torch
from stable_baselines3.common.callbacks import BaseCallback
from rl.policy import EquilibriumPolicy


def rest_fraction(step, total):
    return max(0.0, min(1.0, (step / total - 0.4) / 0.2))


def curriculum_lr(progress_remaining, start=0.0003, end=0.000001):
    fraction = rest_fraction((1 - progress_remaining) * 100, 100)
    return start * (end / start) ** fraction


class CurriculumPolicy(EquilibriumPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("rest_strength", torch.tensor(0.0))

    def _get_action_dist_from_latent(self, latent_pi):
        mean = self.action_net(latent_pi)
        zero = torch.zeros((1, *self.observation_space.shape), device=latent_pi.device)
        features = self.extract_features(zero, self.pi_features_extractor)
        resting_mean = self.action_net(self.mlp_extractor.forward_actor(features))
        return self.action_dist.proba_distribution(mean - self.rest_strength * resting_mean, self.log_std)


class BalanceCurriculum(BaseCallback):
    def __init__(self, total_steps, start_lr):
        super().__init__()
        self.total_steps, self.start_lr = total_steps, start_lr

    def _on_training_start(self):
        self.model.lr_schedule = partial(curriculum_lr, start=self.start_lr, end=0.000001)

    def _on_rollout_start(self):
        # Change the constraint between rollouts, not during a PPO update.
        strength = rest_fraction(self.model.num_timesteps, self.total_steps)
        self.model.policy.rest_strength.fill_(strength)
        self.logger.record("curriculum/rest_strength", strength)

    def _on_step(self):
        return True
