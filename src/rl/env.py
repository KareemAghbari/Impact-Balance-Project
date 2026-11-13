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
        self._clear_metrics()

    def reset(self, *, seed=None, options=None):
        # Gymnasium owns the reproducible random-number sequence.
        super().reset(seed=seed)
        self._clear_metrics()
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

    def _clear_metrics(self):
        self.hold = 0.0
        self.longest_hold = 0.0
        self.peak_pitch_error = 0.0
        self.pitch_squared_seconds = 0.0
        self.speed_seconds = 0.0
        self.wheel_speed_seconds = 0.0
        self.limit_seconds = 0.0

    def _after_physics_step(self, observation):
        # Measure clean simulator state every 2 ms, not just when PPO acts.
        dt = float(self.model.opt.timestep)
        pitch_error = float(observation[0])
        speed = float(np.linalg.norm(observation[4:6]))
        self.peak_pitch_error = max(self.peak_pitch_error, abs(pitch_error))
        self.pitch_squared_seconds += pitch_error ** 2 * dt
        self.speed_seconds += speed * dt
        self.wheel_speed_seconds += float(np.mean(np.abs(observation[2:4]))) * dt
        if abs(float(self.data.actuator("wheel_motor").ctrl[0])) >= 0.20 - 1e-7:
            self.limit_seconds += dt

        floor = self.model.geom("floor").id
        contacts = [{c.geom1, c.geom2} for c in self.data.contact]
        grounded = all(
            {floor, self.model.geom(name).id} in contacts
            for name in ("wheel_geom", "second_wheel_geom")
        )
        # Full tilt prevents a sideways-leaning robot from passing on pitch alone.
        up = self.data.body("chassis_box").xmat.reshape(3, 3)[:, 2]
        target_up = np.array([math.sin(balance_pitch), 0, math.cos(balance_pitch)])
        tilt = math.acos(float(np.clip(up @ target_up, -1, 1)))
        quiet = (
            grounded and self.fall_pair not in contacts
            and tilt <= math.radians(1)
            and np.max(np.abs(observation[2:4])) < 0.05
            and speed < 0.005
        )
        self.hold = self.hold + dt if quiet else 0.0
        self.longest_hold = max(self.longest_hold, self.hold)

    def _info(self, torque, fell):
        duration = float(self.data.time)
        # Reset info is reported at t=0, before any measurements have accumulated.
        denominator = duration if duration > 0 else 1.0
        return {
            "sim_time": float(self.data.time),
            "torque_nm": torque,
            "chassis_contact": bool(fell),
            "reward_ready": True,
            "longest_hold_s": self.longest_hold,
            "is_success": self.longest_hold >= 10.0 - 1e-9 and not fell,
            "peak_pitch_error_deg": math.degrees(self.peak_pitch_error),
            "rms_pitch_error_deg": math.degrees(math.sqrt(self.pitch_squared_seconds / denominator)),
            "mean_chassis_speed_m_s": self.speed_seconds / denominator,
            "mean_wheel_speed_rad_s": self.wheel_speed_seconds / denominator,
            "torque_limit_fraction": self.limit_seconds / denominator,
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
