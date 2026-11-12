import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from environments.balance_env import apply_torque, model, reset_robot


class TorqueStepTest(unittest.TestCase):
    def test_single_step_and_torque_limits(self):
        for request, expected in ((0.01, 0.01), (1.0, 0.20), (-1.0, -0.20)):
            with self.subTest(request=request):
                data, _ = reset_robot(seed=1)
                observation = apply_torque(data, request)
                self.assertAlmostEqual(data.time, model.opt.timestep)
                self.assertAlmostEqual(data.actuator("wheel_motor").ctrl[0], expected)
                self.assertAlmostEqual(data.actuator("second_wheel_motor").ctrl[0], expected)
                self.assertTrue(np.isfinite(observation).all())
                self.assertGreater(np.linalg.norm(data.qvel), 0.0)


if __name__ == "__main__":
    unittest.main()
