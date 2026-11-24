import sys
import unittest
import tempfile
import csv
from stable_baselines3 import PPO
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from rl.env import BalanceEnv
from rl.training.reward_curriculum import RewardCurriculum,RewardCurriculumSchedule,phase,noise_at,learning_rate_at
from rl.curriculum import CurriculumPolicy


class RewardCurriculumTest(unittest.TestCase):
    def test_variance_is_learned_first_then_frozen_for_decay(self):
        with tempfile.TemporaryDirectory() as directory:
            env=RewardCurriculum(BalanceEnv(frame_skip=1,episode_seconds=.008))
            agent=PPO(CurriculumPolicy,env,seed=1,n_steps=8,batch_size=8,n_epochs=1)
            path=Path(directory)/"noise.csv"
            callback=RewardCurriculumSchedule(path,24,.0003,.05,.0005,learn_early=True)
            agent.learn(total_timesteps=24,callback=callback)
            with path.open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual([r["noise_learned"] for r in rows],["True","True","False"])
            self.assertFalse(agent.policy.log_std.requires_grad)
            self.assertEqual(agent.target_kl,.02)
            self.assertIsNotNone(callback.decay_start_std)
            env.close()

    def test_damping_applies_once_at_each_curriculum_stage(self):
        from rl.observation_options import TrainingOptions
        for strength in (0.0, 0.5, 1.0):
            rewards = []
            for mode in ("base", "damped"):
                env = RewardCurriculum(TrainingOptions(BalanceEnv(), reward_mode=mode))
                env.reset(seed=1)
                env.set_reward_strength(strength)
                _, reward, _, _, info = env.step(np.array([0.2], dtype=np.float32))
                rewards.append(reward)
                env.close()
            penalty = info["pitch_rate_penalty"]
            self.assertGreater(penalty, 0)
            self.assertAlmostEqual(rewards[0] - rewards[1], penalty)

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
