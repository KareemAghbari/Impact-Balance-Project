import sys
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl.env import BalanceEnv
from rl.observation_options import TrainingOptions, SCALES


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
