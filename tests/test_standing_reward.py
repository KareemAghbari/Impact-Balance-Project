"""Compare reward preferences without training or running a robot rollout."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl.reward import standing_reward


class StandingRewardTest(unittest.TestCase):
    def test_stationary_beats_rolling_and_tilted(self):
        stationary, _ = standing_reward([0, 0, 0, 0, 0, 0], 0.01)
        for observation in (
            [0, 0, 1, 1, 0, 0],          # Wheels spinning even without translation.
            [0, 0, 0, 0, 0.05, 0],      # Chassis translating even with stopped wheels.
            [0, 0, 0, 0, 0, 0.05],      # Sideways motion also counts.
            [math.radians(5), 0, 0, 0, 0, 0],
        ):
            reward, _ = standing_reward(observation, 0.01)
            self.assertLess(reward, stationary)
        self.assertAlmostEqual(stationary, 0.01)

    def test_trial_one_residual_rolling_is_not_near_maximum_reward(self):
        _, terms = standing_reward([0, 0, -0.18, -0.18, 0.0058, 0], 0.004)
        self.assertLess(terms["standing_score"], 0.7)

    def test_balance_reward_remains_available_during_fast_correction(self):
        _, upright = standing_reward([0, 0, 10, 10, 1, 0], 0.004)
        _, leaning = standing_reward([math.radians(10), 0, 10, 10, 1, 0], 0.004)
        self.assertAlmostEqual(upright["standing_score"], 0.4)
        self.assertGreater(upright["standing_score"], leaning["standing_score"])

    def test_direction_symmetry_duration_and_fall(self):
        state = [0.02, 0, 1, -2, 0.02, -0.01]
        reward, _ = standing_reward(state, 0.01)
        reverse, _ = standing_reward([-v for v in state], 0.01)
        shorter, _ = standing_reward(state, 0.002)
        fallen, _ = standing_reward(state, 0.002, fell=True)
        self.assertAlmostEqual(reverse, reward)
        self.assertAlmostEqual(shorter, reward / 5)
        self.assertAlmostEqual(fallen, shorter - 1)


if __name__ == "__main__":
    examples = {
        "Balanced and stationary": [0, 0, 0, 0, 0, 0],
        "Balanced but rolling": [0, 0, 1, 1, 0.05, 0],
        "5-degree error, stopped": [math.radians(5), 0, 0, 0, 0, 0],
    }
    for label, observation in examples.items():
        reward, terms = standing_reward(observation, 0.01)
        print(f"{label:28} | score {terms['standing_score']:.3f} | reward {reward:.6f}", flush=True)
    unittest.main()
