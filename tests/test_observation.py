import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from environments.balance_env import balance_pitch, read_observation, reset_robot


class ObservationTest(unittest.TestCase):
    def test_reset_observation_matches_known_state(self):
        data, pitch = reset_robot(seed=1)
        observation = read_observation(data)
        self.assertEqual(observation.shape, (6,))
        self.assertEqual(observation.dtype, np.float32)
        self.assertAlmostEqual(float(observation[0]), pitch - balance_pitch, places=7)
        np.testing.assert_array_equal(observation[1:], 0.0)


if __name__ == "__main__":
    unittest.main()
