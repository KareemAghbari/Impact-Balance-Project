import csv
import sys
import tempfile
import unittest
from pathlib import Path

from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl.env import BalanceEnv
from rl.training.exploration import PeriodicEvaluation


class ExplorationTest(unittest.TestCase):
    def test_checkpoints_and_metrics_are_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            env = BalanceEnv(frame_skip=1, episode_seconds=.008)
            model = PPO("MlpPolicy", env, seed=1, n_steps=8, batch_size=8, n_epochs=1)
            evaluation = PeriodicEvaluation(BalanceEnv(frame_skip=1, episode_seconds=.008), path, every=8, episodes=2)
            model.learn(total_timesteps=16, callback=evaluation)
            with (path / "periodic_evaluation.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["training_steps"]) for row in rows], [8, 16])
            self.assertTrue((path / "best_model.zip").exists())
            env.close()


if __name__ == "__main__":
    unittest.main()
