import contextlib
import csv
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl.env import BalanceEnv
from rl.training.progress import EPISODE_METRICS, TrainingProgress
from environments.balance_env import balance_pitch


class TrainingProgressTest(unittest.TestCase):
    def test_window_uses_only_last_completed_episodes_and_writes_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "live.csv"
            callback = TrainingProgress(path, window=2)
            with contextlib.redirect_stdout(io.StringIO()):
                for reward in (1, 3, 7):
                    episode = dict.fromkeys(EPISODE_METRICS, 0.0)
                    episode.update(r=reward, sim_time=2, chassis_contact=True)
                    callback.locals = {"infos": [{"episode": episode}]}
                    callback.num_timesteps += 10
                    self.assertTrue(callback._on_step())
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(r["mean_reward"]) for r in rows], [1, 2, 5])
            self.assertEqual([int(r["window_episodes"]) for r in rows], [1, 2, 2])
            self.assertEqual(len(rows), 3)
            self.assertEqual(float(rows[-1]["fall_rate"]), 1)

    def test_hold_requires_ground_contact_resets_on_motion_and_fall_cannot_pass(self):
        env = BalanceEnv()
        env.reset(seed=1)
        env._after_physics_step(np.zeros(6))
        self.assertEqual(env.longest_hold, 0)  # Initial wheels are airborne.

        # Give the measurement code a known stationary, grounded state.
        c, s = math.cos(balance_pitch), math.sin(balance_pitch)
        contacts = [SimpleNamespace(geom1=env.model.geom("floor").id,
                                   geom2=env.model.geom(name).id)
                    for name in ("wheel_geom", "second_wheel_geom")]
        env.data = SimpleNamespace(
            contact=contacts, time=10.0,
            body=lambda name: SimpleNamespace(xmat=np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])),
            actuator=lambda name: SimpleNamespace(ctrl=[0.0]),
        )
        for _ in range(5000):
            env._after_physics_step(np.zeros(6))
        self.assertTrue(env._info(0, False)["is_success"])
        self.assertFalse(env._info(0, True)["is_success"])
        moving = np.zeros(6)
        moving[2] = 0.1
        env._after_physics_step(moving)
        self.assertEqual(env.hold, 0)
        self.assertGreaterEqual(env.longest_hold, 10 - 1e-9)
        env._clear_metrics()
        self.assertEqual(env.longest_hold, 0)


if __name__ == "__main__":
    unittest.main()
