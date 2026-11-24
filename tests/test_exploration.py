import csv
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl.env import BalanceEnv
from rl.training.exploration import ScheduledExploration, PeriodicEvaluation, scheduled_std


class ExplorationTest(unittest.TestCase):
    def test_noise_decreases_to_positive_floor(self):
        values = [scheduled_std(step, 100, .01, .0005) for step in range(101)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))
        self.assertAlmostEqual(values[0], .01)
        self.assertAlmostEqual(values[80], .0005)
        self.assertAlmostEqual(values[-1], .0005)
        for start, end in ((0, 0), (.001, .01), (math.inf, .001)):
            with self.assertRaises(ValueError):
                scheduled_std(0, 100, start, end)

    def test_noise_is_fixed_within_each_rollout_and_evaluations_save(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            env = BalanceEnv(frame_skip=1, episode_seconds=.008)
            model = PPO("MlpPolicy", env, seed=1, n_steps=8, batch_size=8, n_epochs=1)
            initial = model.policy.action_net.weight.detach().clone()
            noise = ScheduledExploration(path / "noise.csv", 16, .01, .0005)
            evaluation = PeriodicEvaluation(BalanceEnv(frame_skip=1, episode_seconds=.008), path, every=8, episodes=2)
            model.learn(total_timesteps=16, callback=[noise, evaluation])
            with (path / "noise.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["training_steps"]) for r in rows], [0, 8])
            self.assertFalse(model.policy.log_std.requires_grad)
            self.assertAlmostEqual(float(model.policy.log_std.exp().item()), scheduled_std(8, 16, .01, .0005), places=7)
            self.assertFalse(np.array_equal(initial.numpy(), model.policy.action_net.weight.detach().numpy()))
            self.assertTrue((path / "best_model.zip").exists())
            self.assertTrue((path / "periodic_evaluation.csv").exists())
            env.close()


if __name__ == "__main__":
    unittest.main()
