import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rl.curriculum import CurriculumPolicy
from rl.env import BalanceEnv
from rl.training.exploration import PeriodicEvaluation
from rl.training.parallel import make_training_env
from rl.training.progress import TrainingProgress
from rl.training.reward_curriculum import RewardCurriculumSchedule


class ParallelTest(unittest.TestCase):
    def test_single_worker_preserves_seeded_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            env = make_training_env(Path(folder))
            direct = BalanceEnv(frame_skip=2)
            try:
                env.seed(33)
                actual = env.reset()
                expected, _ = direct.reset(seed=33)
                np.testing.assert_array_equal(actual[0], expected)
            finally:
                env.close()
                direct.close()

    def test_spawned_workers_share_updates_and_keep_separate_state(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            env = make_training_env(root, n_envs=4, episode_seconds=.008,
                                    reward_warmup=True, render_training=True)
            evaluation = BalanceEnv(frame_skip=2, episode_seconds=.008)
            try:
                env.seed(33)
                first = env.reset()
                self.assertEqual(first.shape, (4, 6))
                self.assertEqual(len(set(first[:, 0].tolist())), 4)
                env.seed(33)
                np.testing.assert_array_equal(first, env.reset())
                agent = PPO(CurriculumPolicy, env, n_steps=16, batch_size=64,
                            n_epochs=1, seed=33, verbose=0)
                callbacks = [
                    RewardCurriculumSchedule(root / 'exploration.csv', 192,
                                             .0003, .05, .0005),
                    TrainingProgress(root / 'live.csv'),
                    PeriodicEvaluation(evaluation, root, every=64, episodes=2),
                ]
                with contextlib.redirect_stdout(io.StringIO()):
                    agent.learn(total_timesteps=192, callback=callbacks)
                self.assertEqual(agent.num_timesteps, 192)
                states = env.env_method('viewer_state')
                self.assertEqual(len(states), 4)
                self.assertTrue(all(s['episode'] > 1 for s in states))
                strengths = env.get_attr('strength')
                self.assertTrue(all(abs(v - 1/3) < 1e-6 for v in strengths))
                with (root / 'periodic_evaluation.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([int(r['training_steps']) for r in rows],
                                 [64, 128, 192])
                with (root / 'live.csv').open() as stream:
                    self.assertGreater(len(list(csv.DictReader(stream))), 0)
                for index in range(4):
                    self.assertTrue((root / f'episodes-{index}.monitor.csv').exists())
                agent.save(root / 'model')
                loaded = PPO.load(root / 'model', device='cpu')
                observation, _ = evaluation.reset(seed=1000)
                a, _ = agent.predict(observation, deterministic=True)
                b, _ = loaded.predict(observation, deterministic=True)
                np.testing.assert_array_equal(a, b)
            finally:
                env.close()
                evaluation.close()


if __name__ == '__main__':
    unittest.main()
