import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from rl.env import BalanceEnv
from rl.reward_curriculum import RewardCurriculum,phase,noise_at,learning_rate_at


class RewardCurriculumTest(unittest.TestCase):
    def test_noise_and_phase_endpoints(self):
        self.assertEqual(phase(50,100),0)
        self.assertAlmostEqual(phase(70,100),.5)
        self.assertAlmostEqual(phase(80,100),1)
        self.assertAlmostEqual(noise_at(0,.05,.0005),.05)
        self.assertAlmostEqual(noise_at(.6,.05,.0005),.02)
        self.assertAlmostEqual(noise_at(.9,.05,.0005),.0005)
        self.assertAlmostEqual(learning_rate_at(0,.0003,.05,.0005),1e-6)

    def test_final_reward_matches_base_without_changing_state(self):
        base=BalanceEnv()
        wrapped=RewardCurriculum(BalanceEnv())
        base.reset(seed=1);wrapped.reset(seed=1)
        wrapped.set_reward_strength(1)
        action=np.array([.05],dtype=np.float32)
        a,r1,t1,x1,i1=base.step(action)
        b,r2,t2,x2,i2=wrapped.step(action)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(r1,r2)
        self.assertEqual(i1["is_success"],i2["is_success"])
        base.close();wrapped.close()


if __name__=="__main__":
    unittest.main()
