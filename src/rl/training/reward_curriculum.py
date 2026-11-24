# Learn balance with a broad motion reward, then tighten the stationary task.
import csv
import math
from functools import partial

import gymnasium as gym
import torch
from stable_baselines3.common.callbacks import BaseCallback
from environments.balance_env import read_observation
from rl.curriculum import rest_fraction


def phase(step,total):
    return max(0.0,min(1.0,(step/total-0.6)/0.2))


def noise_at(progress,start,end):
    progress=max(0.0,min(1.0,progress))
    middle=max(end,start*0.4)
    if progress<=0.6:
        return start*(middle/start)**(progress/0.6)
    return middle*(end/middle)**min(1.0,(progress-0.6)/0.3)


def learning_rate_at(remaining,start,noise_start,noise_end):
    progress=1-remaining
    noise_rate=max(1e-6,start*noise_at(progress,noise_start,noise_end)/noise_start)
    settling_rate=start*(1e-6/start)**phase(progress,1)
    return min(noise_rate,settling_rate)


class RewardCurriculum(gym.Wrapper):
    def __init__(self,env):
        super().__init__(env)
        self.strength=0.0

    def set_reward_strength(self,strength):
        self.strength=float(strength)

    def step(self,action):
        before=float(self.unwrapped.data.time)
        observation,tight,terminated,truncated,info=self.env.step(action)
        raw=read_observation(self.unwrapped.data)
        angle=float(raw[0])/math.radians(5)
        wheels=.25*(float(raw[2])**2+float(raw[3])**2)/2
        speed=.5*((float(raw[4])/.05)**2+(float(raw[5])/.05)**2)
        # Broad motion scales let the wheels move while balance is learned.
        loose=(float(self.unwrapped.data.time)-before)*math.exp(-(angle**2+wheels+speed))
        loose-=1.0 if terminated else 0.0
        reward=(1-self.strength)*loose+self.strength*tight
        # Keep the pitch-rate penalty active throughout the curriculum.
        pitch_rate_penalty = info.get("pitch_rate_penalty", 0.0)
        reward -= (1 - self.strength) * pitch_rate_penalty
        info["reward_curriculum_strength"]=self.strength
        return observation,reward,terminated,truncated,info


def learned_phase_lr(remaining,start):
    return start*(1e-6/start)**rest_fraction(1-remaining,1)


class RewardCurriculumSchedule(BaseCallback):
    def __init__(self,path,total_steps,start_lr,noise_start,noise_end,learn_early=False):
        super().__init__()
        self.path,self.total,self.start_lr=path,total_steps,start_lr
        self.noise_start,self.noise_end=noise_start,noise_end
        self.learn_early=learn_early
        self.decay_start_std=None

    def _on_training_start(self):
        if self.learn_early:
            self.model.policy.log_std.requires_grad_(True)
            self.model.lr_schedule=partial(learned_phase_lr,start=self.start_lr)
            return
        self.model.policy.log_std.requires_grad_(False)
        self.model.lr_schedule=partial(learning_rate_at,start=self.start_lr,
                                      noise_start=self.noise_start,noise_end=self.noise_end)

    def _on_rollout_start(self):
        step=self.model.num_timesteps
        strength=rest_fraction(step,self.total) if self.learn_early else phase(step,self.total)
        learned_phase=self.learn_early and step/self.total<0.4
        if learned_phase:
            std=float(self.model.policy.log_std.exp().detach().cpu().mean())
        elif self.learn_early:
            if self.decay_start_std is None:
                self.decay_start_std=float(self.model.policy.log_std.exp().detach().cpu().mean())
                self.model.policy.log_std.requires_grad_(False)
                self.model.target_kl=0.02
            fraction=min(1.0,(step/self.total-0.4)/0.4)
            std=self.decay_start_std*(self.noise_end/self.decay_start_std)**fraction
        else:
            std=noise_at(step/self.total,self.noise_start,self.noise_end)
        self.training_env.env_method("set_reward_strength",strength)
        self.model.policy.rest_strength.fill_(strength)
        if not learned_phase:
            with torch.no_grad():
                self.model.policy.log_std.fill_(math.log(std))
        self.logger.record("curriculum/rest_strength",strength)
        self.logger.record("curriculum/reward_strength",strength)
        row=dict(training_steps=step,action_std=std,torque_std_nm=.2*std,
                 reward_strength=strength,rest_strength=strength,noise_learned=learned_phase,decay_start_std=self.decay_start_std)
        new=not self.path.exists()
        with self.path.open("a",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)

    def _on_step(self):
        return True
