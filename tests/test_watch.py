import sys
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from rl.env import BalanceEnv
from rl.training.parallel import TrainingState


class WatchTest(unittest.TestCase):
    def test_streaming_does_not_change_dynamics_or_reward(self):
        plain = BalanceEnv(frame_skip=2, episode_seconds=.008)
        wrapped = TrainingState(BalanceEnv(frame_skip=2, episode_seconds=.008))
        try:
            a, _ = plain.reset(seed=33)
            b, _ = wrapped.reset(seed=33)
            np.testing.assert_array_equal(a, b)
            for _ in range(2):
                action = np.array([.05], dtype=np.float32)
                a, ra, ta, xa, ia = plain.step(action)
                b, rb, tb, xb, ib = wrapped.step(action)
                np.testing.assert_array_equal(a, b)
                self.assertEqual((ra, ta, xa), (rb, tb, xb))
                self.assertEqual(ia, ib)
            state = wrapped.viewer_state()
            self.assertTrue(state['done'])
            self.assertEqual(state['episode'], 1)
            state['qpos'][0] += 10
            self.assertNotEqual(state['qpos'][0], wrapped.unwrapped.data.qpos[0])
        finally:
            plain.close()
            wrapped.close()

    def test_terminal_frame_survives_worker_auto_reset(self):
        env = DummyVecEnv([lambda: TrainingState(BalanceEnv(frame_skip=2, episode_seconds=.004))])
        try:
            env.seed(33)
            env.reset()
            env.step(np.zeros((1, 1), dtype=np.float32))
            state = env.env_method('viewer_state')[0]
            self.assertTrue(state['done'])
            self.assertEqual(state['episode'], 1)
            self.assertAlmostEqual(state['time'], .004)
            self.assertAlmostEqual(env.get_attr('data')[0].time, 0)
            env.step(np.zeros((1, 1), dtype=np.float32))
            self.assertEqual(env.env_method('viewer_state')[0]['episode'], 2)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
