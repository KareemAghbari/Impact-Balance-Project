import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from environments.balance_env import balance_pitch, reset_robot


class ResetTest(unittest.TestCase):
    def test_reset_is_reproducible_and_independent(self):
        first, first_pitch = reset_robot(seed=1)
        first.qvel[:] = 5.0
        second, second_pitch = reset_robot(seed=1)
        _, different_pitch = reset_robot(seed=2)

        self.assertEqual(first_pitch, second_pitch)
        self.assertNotEqual(first_pitch, different_pitch)
        self.assertEqual(second.time, 0.0)
        np.testing.assert_array_equal(second.qvel, 0.0)
        self.assertLessEqual(abs(second_pitch - balance_pitch), np.deg2rad(3))


if __name__ == "__main__":
    unittest.main()
