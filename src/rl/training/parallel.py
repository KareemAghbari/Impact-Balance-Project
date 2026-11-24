# Build independent simulation workers for one shared PPO policy.
from functools import partial

import torch
import gymnasium as gym
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rl.env import BalanceEnv
from rl.observation_options import TrainingOptions
from rl.training.progress import EPISODE_METRICS
from rl.training.reward_curriculum import RewardCurriculum


class TrainingState(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.episode = 0
        self.last_state = None

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.episode += 1
        return result

    def step(self, action):
        result = self.env.step(action)
        self.last_state = self.capture(result[2] or result[3], result[4])
        return result

    def capture(self, done=False, info=None):
        data = self.unwrapped.data
        return dict(qpos=data.qpos.copy(), qvel=data.qvel.copy(),
                    ctrl=data.ctrl.copy(), time=float(data.time),
                    episode=self.episode, done=bool(done),
                    hold=float(self.unwrapped.hold),
                    success=bool((info or {}).get('is_success', False)))

    def viewer_state(self):
        return self.last_state if self.last_state is not None else self.capture()


def make_worker(run_dir, index, n_envs, frame_skip, episode_seconds,
                normalize, reward_mode, reward_warmup, render_training):
    torch.set_num_threads(1)
    task = TrainingOptions(
        BalanceEnv(frame_skip=frame_skip, episode_seconds=episode_seconds),
        normalize=normalize, reward_mode=reward_mode,
    )
    if reward_warmup:
        task = RewardCurriculum(task)
    if render_training:
        task = TrainingState(task)
    # Each worker writes to a separate file.
    filename = 'episodes' if n_envs == 1 else f'episodes-{index}'
    return Monitor(task, filename=str(run_dir / filename),
                   info_keywords=EPISODE_METRICS)


def make_training_env(run_dir, n_envs=1, frame_skip=2, episode_seconds=20.0,
                      normalize=False, reward_mode='base', reward_warmup=False,
                      render_training=False):
    if n_envs < 1:
        raise ValueError('Use at least one environment')
    workers = [partial(make_worker, run_dir, index, n_envs, frame_skip,
                       episode_seconds, normalize, reward_mode, reward_warmup, render_training)
               for index in range(n_envs)]
    if n_envs == 1:
        return DummyVecEnv(workers)
    # Spawn separate processes so simulation can use multiple CPU cores.
    return SubprocVecEnv(workers, start_method='spawn')
