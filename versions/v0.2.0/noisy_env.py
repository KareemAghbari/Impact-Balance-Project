import gymnasium as gym
import numpy as np


class RobustBalanceEnv(gym.ObservationWrapper):

    def __init__(self, env, pitch_sd_deg = 0.0, rate_sd_deg_s=0.0):
        super().__init__(env) #Connects wrapper to existing balanc env
        self.noise_scale = np.deg2rad([pitch_sd_deg, rate_sd_deg_s]) #Stores how much the two readings should typically vary.Covnerts deg to rad.


    def reset(self, *, seed =None, options = None):

        #If we reset with a new seed it generates a fresh noise, if not, it gives the same sequence of sensor errors each time
        if seed is not None or  not hasattr(self, "noise_rng"): 
            self.noise_rng = np.random.default_rng(seed) #This gives the wrapper its own random number generator for sensor noise
        return super().reset(seed=seed, options=options)


    def observation(self, observation):
        measured = observation.copy() #Gives a copy of observations to change
        measured[:2] += self.noise_rng.normal(0.0, self.noise_scale) #Adds noise to the pitch and roll observations
        return measured