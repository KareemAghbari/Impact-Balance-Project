import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rl.env import BalanceEnv
from rl.policy import EquilibriumPolicy


class EquilibriumPolicyTest(unittest.TestCase):
    def test_linear_actor_can_learn_from_random_weights(self):
        env = BalanceEnv()
        agent = PPO(EquilibriumPolicy, env, seed=11, n_steps=8, batch_size=8, n_epochs=1,
                    policy_kwargs=dict(net_arch=dict(pi=[], vf=[64, 64])))
        initial = agent.policy.action_net.weight.detach().clone()
        agent.learn(total_timesteps=16)
        self.assertEqual(agent.policy.action_net.weight.numel(), 6)
        self.assertFalse(np.array_equal(initial.numpy(), agent.policy.action_net.weight.detach().numpy()))
        np.testing.assert_allclose(agent.predict(np.zeros(6, dtype=np.float32), deterministic=True)[0], 0, atol=1e-9)
        env.close()

    def test_resting_mean_is_zero_and_survives_model_reload(self):
        env = BalanceEnv()
        agent = PPO(EquilibriumPolicy, env, seed=1, n_steps=8, batch_size=8)
        resting = np.zeros(6, dtype=np.float32)
        disturbed = resting.copy()
        disturbed[0] = 0.05
        np.testing.assert_allclose(agent.predict(resting, deterministic=True)[0], 0, atol=1e-9)
        action, _ = agent.predict(disturbed, deterministic=True)
        self.assertGreater(abs(float(action[0])), 1e-8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy"
            agent.save(path)
            loaded = PPO.load(path, env=env)
            np.testing.assert_allclose(loaded.predict(resting, deterministic=True)[0], 0, atol=1e-9)
            np.testing.assert_allclose(loaded.predict(disturbed, deterministic=True)[0], action)
        env.close()


if __name__ == "__main__":
    unittest.main()
