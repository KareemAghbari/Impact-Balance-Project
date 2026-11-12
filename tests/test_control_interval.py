import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from environments.balance_env import apply_action, apply_torque, model, reset_robot


class ControlIntervalTest(unittest.TestCase):
    def test_normalized_action_matches_five_physics_steps(self):
        for action, torque in ((0.05, 0.01), (2.0, 0.20), (-2.0, -0.20)):
            with self.subTest(action=action):
                actual, _ = reset_robot(seed=1)
                expected, _ = reset_robot(seed=1)
                observation = apply_action(actual, action)
                for _ in range(5):
                    apply_torque(expected, torque)

                self.assertAlmostEqual(actual.time, 5 * model.opt.timestep)
                self.assertAlmostEqual(actual.actuator("wheel_motor").ctrl[0], torque)
                self.assertAlmostEqual(actual.actuator("second_wheel_motor").ctrl[0], torque)
                np.testing.assert_allclose(actual.qpos, expected.qpos)
                np.testing.assert_allclose(actual.qvel, expected.qvel)
                self.assertEqual(observation.shape, (6,))


if __name__ == "__main__":
    unittest.main()
