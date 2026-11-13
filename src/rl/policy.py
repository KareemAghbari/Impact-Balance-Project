"""PPO policy with zero mean torque at the known stationary balance state."""
import torch
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy


class EquilibriumPolicy(ActorCriticPolicy):
    def _get_action_dist_from_latent(self, latent_pi):
        if not isinstance(self.action_dist, DiagGaussianDistribution):
            raise TypeError("EquilibriumPolicy needs the standard Gaussian action distribution")
        mean_action = self.action_net(latent_pi)

        # Zero observations mean balanced, with no rotation or translation.
        resting_observation = torch.zeros((1, *self.observation_space.shape), device=latent_pi.device)
        features = self.extract_features(resting_observation, self.pi_features_extractor)
        resting_latent = self.mlp_extractor.forward_actor(features)
        resting_action = self.action_net(resting_latent)

        # Remove the resting offset. PPO still learns all corrective feedback.
        return self.action_dist.proba_distribution(mean_action - resting_action, self.log_std)
