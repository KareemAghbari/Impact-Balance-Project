import sys
import unittest
from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env as gym_check
from stable_baselines3.common.env_checker import check_env as sb3_check

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from environments.gym_balance_env import BalanceEnv


class GymInterfaceTest(unittest.TestCase):
    def test_both_interface_checkers(self):
        env = BalanceEnv()
        gym_check(env, skip_render_check=True)
        sb3_check(env)
        env.close()

    def test_reset_and_episode_state_are_independent(self):
        first = BalanceEnv()
        second = BalanceEnv()
        original, _ = first.reset(seed=1)
        repeated, _ = first.reset(seed=1)
        np.testing.assert_array_equal(original, repeated)
        second.reset(seed=2)
        first.step(np.array([0.05], dtype=np.float32))
        self.assertEqual(second.data.time, 0.0)

    def test_control_interval_and_time_limit(self):
        env = BalanceEnv(episode_seconds=0.02)
        env.reset(seed=1)
        action = np.array([0.05], dtype=np.float32)
        observation, reward, terminated, truncated, info = env.step(action)
        self.assertTrue(env.observation_space.contains(observation))
        self.assertAlmostEqual(info["sim_time"], 0.01)
        self.assertAlmostEqual(info["torque_nm"], 0.01)
        self.assertGreater(reward, 0.0)
        self.assertLessEqual(reward, env.control_dt)
        self.assertTrue(info["reward_ready"])
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        _, _, _, truncated, _ = env.step(action)
        self.assertTrue(truncated)
        with self.assertRaises(RuntimeError):
            env.step(action)

    def test_ground_contact_terminates(self):
        env = BalanceEnv()
        env.reset(seed=1)
        # Put the chassis through the floor to exercise contact detection.
        env.data.joint("chassis_base").qpos[2] = -0.08
        _, _, terminated, _, info = env.step(np.array([0.0], dtype=np.float32))
        self.assertTrue(terminated)
        self.assertTrue(info["chassis_contact"])


if __name__ == "__main__":
    unittest.main()
