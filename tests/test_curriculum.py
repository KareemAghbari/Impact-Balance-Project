import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from rl.env import BalanceEnv
from rl.stability import noise_aware_lr
from rl.curriculum import CurriculumPolicy, rest_fraction, curriculum_lr


class CurriculumTest(unittest.TestCase):
    def test_noise_aware_learning_rate_is_positive_and_decreases(self):
        rates=[noise_aware_lr(1-step/100,.0003,.05,.0005,True) for step in range(101)]
        self.assertTrue(all(a>=b-1e-12 for a,b in zip(rates,rates[1:])))
        self.assertAlmostEqual(rates[0],.0003)
        self.assertAlmostEqual(rates[-1],.000001)
        self.assertLess(rates[20],.0001)

    def test_schedule_endpoints(self):
        self.assertEqual(rest_fraction(0,100),0)
        self.assertEqual(rest_fraction(40,100),0)
        self.assertAlmostEqual(rest_fraction(50,100),.5)
        self.assertAlmostEqual(rest_fraction(60,100),1)
        self.assertAlmostEqual(curriculum_lr(1),.0003)
        self.assertAlmostEqual(curriculum_lr(0),.000001)

    def test_constraint_strength_survives_save_and_reload(self):
        env=BalanceEnv()
        agent=PPO(CurriculumPolicy,env,seed=1,n_steps=8,batch_size=8)
        # Give the randomly initialized actor a known resting offset for this check.
        agent.policy.action_net.bias.data.fill_(.1)
        zero=np.zeros(6,dtype=np.float32)
        agent.policy.rest_strength.fill_(0)
        a=agent.predict(zero,deterministic=True)[0]
        agent.policy.rest_strength.fill_(.5)
        b=agent.predict(zero,deterministic=True)[0]
        np.testing.assert_allclose(b,a/2,atol=1e-7)
        agent.policy.rest_strength.fill_(1)
        np.testing.assert_allclose(agent.predict(zero,deterministic=True)[0],0,atol=1e-7)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"model"
            agent.save(path)
            loaded=PPO.load(path,env=env)
            self.assertEqual(float(loaded.policy.rest_strength),1)
            np.testing.assert_allclose(loaded.predict(zero,deterministic=True)[0],0,atol=1e-7)
        env.close()


if __name__=="__main__":
    unittest.main()
