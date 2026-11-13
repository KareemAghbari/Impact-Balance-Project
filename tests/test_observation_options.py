import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl.env import BalanceEnv
from rl.policy import EquilibriumPolicy
from rl.observation_options import TrainingOptions, SCALES, change_input_scales


class ObservationOptionsTest(unittest.TestCase):
    def test_scaling_preserves_physics_and_raw_success_metrics(self):
        raw = BalanceEnv()
        scaled = TrainingOptions(BalanceEnv(), normalize=True)
        first, _ = raw.reset(seed=1)
        second, _ = scaled.reset(seed=1)
        np.testing.assert_allclose(second, first / SCALES)
        for _ in range(5):
            a, r1, _, _, info1 = raw.step(np.array([0.001], dtype=np.float32))
            b, r2, _, _, info2 = scaled.step(np.array([0.001], dtype=np.float32))
            np.testing.assert_allclose(b, a / SCALES)
            self.assertEqual(r1, r2)
            self.assertEqual(info1["longest_hold_s"], info2["longest_hold_s"])
        check_env(scaled)
        raw.close()
        scaled.close()

    def test_parameter_conversion_preserves_actor_and_critic(self):
        env = BalanceEnv()
        model = PPO(EquilibriumPolicy, env, seed=1, n_steps=8, batch_size=8)
        samples = np.random.default_rng(1).normal(0, 0.02, (10, 6)).astype(np.float32)
        actions, _ = model.predict(samples, deterministic=True)
        with torch.no_grad():
            values = model.policy.predict_values(torch.as_tensor(samples)).numpy()
        change_input_scales(model.policy, np.ones(6), SCALES)
        converted_actions, _ = model.predict(samples / SCALES, deterministic=True)
        with torch.no_grad():
            converted_values = model.policy.predict_values(torch.as_tensor(samples / SCALES)).numpy()
        np.testing.assert_allclose(converted_actions, actions, atol=1e-7)
        np.testing.assert_allclose(converted_values, values, atol=1e-6)
        env.close()

    def test_damping_changes_reward_but_not_success_or_state(self):
        base = TrainingOptions(BalanceEnv())
        damped = TrainingOptions(BalanceEnv(), reward_mode="damped")
        base.reset(seed=1)
        damped.reset(seed=1)
        action = np.array([0.05], dtype=np.float32)
        a, r1, t1, x1, info1 = base.step(action)
        b, r2, t2, x2, info2 = damped.step(action)
        np.testing.assert_array_equal(a, b)
        self.assertLess(r2, r1)
        self.assertEqual((t1, x1, info1["is_success"]), (t2, x2, info2["is_success"]))
        base.close()
        damped.close()


if __name__ == "__main__":
    unittest.main()
