import gymnasium as gym
import numpy as np


class RobustBalanceEnv(gym.ObservationWrapper):
    def __init__(self, env, pitch_sd_deg=0.0, rate_sd_deg_s=0.0, rate_alpha=1.0):
        super().__init__(env)
        self.noise_scale = np.deg2rad([pitch_sd_deg, rate_sd_deg_s])
        self.rate_alpha = rate_alpha

    def reset(self, *, seed=None, options=None):
        if seed is not None or not hasattr(self, "noise_rng"):
            self.noise_rng = np.random.default_rng(seed)
        self.filtered_rate = 0.0
        return super().reset(seed=seed, options=options)

    def observation(self, observation):
        measured = observation.copy()
        measured[:2] += self.noise_rng.normal(0.0, self.noise_scale)
        self.filtered_rate += self.rate_alpha * (float(measured[1]) - self.filtered_rate)
        measured[1] = self.filtered_rate
        return measured
