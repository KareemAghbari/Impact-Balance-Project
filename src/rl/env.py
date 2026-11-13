import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import math

import gymnasium as gym
import mujoco
import numpy as np

from environments.balance_env import apply_torque, balance_pitch, model, read_observation #Import actions and balance pitch from balance_env.py to use in the BalanceEnv class.


from rl.reward import standing_reward


class BalanceEnv(gym.Env):

    metadata = {"render_modes": []}

    def __init__(self, frame_skip=5, episode_seconds=20.0):
        super().__init__()

        #This makes sure that you can only have positive integers for the number of physics steps per policy decision and that the episode duration is a positive finite number.
        if not isinstance(frame_skip, int) or frame_skip < 1:
            raise ValueError("frame_skip must be a positive integer")
        if not math.isfinite(episode_seconds) or episode_seconds <= 0:
            raise ValueError("episode_seconds must be positive and finite")

        # The physics model is shared read-only; each environment owns its state.
        self.model = model
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip #Number of steps per action
        self.control_dt = float(self.model.opt.timestep) * frame_skip
        self.max_steps = math.ceil(episode_seconds / self.control_dt)

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -np.inf, np.inf, shape=(6,), dtype=np.float32
        )
        self.fall_pair = {
            self.model.geom("floor").id,
            self.model.geom("chassis_box").id,
        }
        self.elapsed_steps = 0
        self.needs_reset = True

    def reset(self, *, seed=None, options=None):
        # Gymnasium owns the reproducible random-number sequence.
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        offset = self.np_random.uniform(-math.radians(3), math.radians(3))
        start_pitch = balance_pitch + offset
        half_angle = start_pitch / 2
        self.data.joint("chassis_base").qpos[3:7] = [
            math.cos(half_angle), 0.0, math.sin(half_angle), 0.0
        ]
        mujoco.mj_forward(self.model, self.data)
        self.elapsed_steps = 0
        self.needs_reset = False
        return read_observation(self.data), self._info(0.0, False)

    def step(self, action):
        if self.needs_reset:
            raise RuntimeError("Call reset() before stepping a new episode")
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (1,) or not np.isfinite(action).all():
            raise ValueError("Action must contain one finite number")

        torque = float(np.clip(action[0], -1.0, 1.0)) * 0.20
        terminated = False
        start_time = float(self.data.time)

        # Detect a fall at every physics step, including between policy decisions.
        for _ in range(self.frame_skip):
            observation = apply_torque(self.data, torque)
            self._after_physics_step(observation)
            terminated = any(
                {contact.geom1, contact.geom2} == self.fall_pair
                for contact in self.data.contact
            )
            if terminated:
                break

        self.elapsed_steps += 1
        truncated = self.elapsed_steps >= self.max_steps
        self.needs_reset = bool(terminated or truncated)

        # This initial reward teaches angle correction AND slowing down.
        reward, reward_terms = standing_reward(
            observation, float(self.data.time) - start_time, terminated
        )
        info = self._info(torque, terminated)
        info["reward_terms"] = reward_terms
        return observation, reward, bool(terminated), bool(truncated), info

    def _after_physics_step(self, observation):
        pass

    def _info(self, torque, fell):
        return {
            "sim_time": float(self.data.time),
            "torque_nm": torque,
            "chassis_contact": bool(fell),
            "reward_ready": True,
        }


if __name__ == "__main__":
    from stable_baselines3.common.env_checker import check_env

    env = BalanceEnv()
    check_env(env)
    observation, info = env.reset(seed=1)
    observation, reward, terminated, truncated, info = env.step(
        np.array([0.05], dtype=np.float32)
    )
    print("Gymnasium interface check passed.")
    print("Observation:", observation)
    print("Step info:", info)
    print("Step reward:", reward)
    print("Initial stationary-balance reward; weights still need evaluation.")
    env.close()
