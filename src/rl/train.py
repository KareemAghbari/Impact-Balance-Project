import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rl import settings as cfg
from rl.curriculum import CurriculumPolicy
from rl.env import BalanceEnv
from rl.observation_options import TrainingOptions
from rl.training.exploration import PeriodicEvaluation
from rl.training.parallel import make_training_env
from rl.training.progress import TrainingProgress
from rl.training.reward_curriculum import RewardCurriculumSchedule


def main():
    torch.set_num_threads(1)
    run = cfg.RUNS / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    snapshot = run / 'source_snapshot'
    snapshot.mkdir(parents=True)
    for source in (cfg.PROJECT / 'src').rglob('*.py'):
        shutil.copy2(source, snapshot / source.name)
    shutil.copy2(cfg.PROJECT / 'models/reference_robot.xml', snapshot)
    env = make_training_env(run, cfg.WORKERS, frame_skip=2, episode_seconds=20,
                            reward_mode=cfg.REWARD, reward_warmup=True,
                            render_training=cfg.LIVE_VIEW)
    agent = PPO(CurriculumPolicy, env, device='cpu', seed=cfg.SEED,
                n_steps=cfg.ROLLOUT_STEPS, batch_size=64, n_epochs=10,
                gamma=.998, learning_rate=.0003, target_kl=.02,
                policy_kwargs=dict(log_std_init=-2.995732273553991,
                                   net_arch=dict(pi=[64, 64], vf=[64, 64])))
    agent.set_logger(configure(str(run), ['csv']))
    settings = dict(seed=cfg.SEED, reward_mode=cfg.REWARD, n_envs=cfg.WORKERS,
                    rollout_steps_per_env=cfg.ROLLOUT_STEPS, training_options=True,
                    balance_curriculum=True, normalize_observations=False,
                    frame_skip=2, episode_seconds=20, training_mode='from_scratch',
                    curriculum_steps=cfg.CURRICULUM_STEPS, min_episodes=cfg.MIN_EPISODES,
                    late_lr_half_life_steps=cfg.LATE_LR_HALF_LIFE_STEPS)
    metadata = run / 'settings.json'
    metadata.write_text(json.dumps(settings, indent=2))
    agent.save(run / 'initial_model')
    progress = TrainingProgress(run / 'live_progress.csv')
    check = PeriodicEvaluation(TrainingOptions(BalanceEnv(frame_skip=2), reward_mode=cfg.REWARD),
                               run, every=50_000)
    callbacks = [progress, check]
    if cfg.LIVE_VIEW:
        from rl.watch import TrainingViewer
        callbacks.append(TrainingViewer())
    schedule = RewardCurriculumSchedule(run / 'exploration.csv', cfg.CURRICULUM_STEPS,
                                        .0003, .05, .0005)
    print(f'Run folder: {run}', flush=True)
    try:
        agent.learn(cfg.CURRICULUM_STEPS, callback=[schedule, *callbacks])
        while progress.episodes < cfg.MIN_EPISODES:
            # Use total decisions so starting another learning block never resets the rate.
            extra_steps = max(0, agent.num_timesteps - cfg.CURRICULUM_STEPS)
            rate = 1e-6 * 0.5 ** (extra_steps / cfg.LATE_LR_HALF_LIFE_STEPS)
            agent.lr_schedule = lambda _, rate=rate: rate
            agent.learn(cfg.WORKERS * cfg.ROLLOUT_STEPS * 8, callback=callbacks,
                        reset_num_timesteps=False)
    finally:
        agent.save(run / 'final_model')
        settings.update(actual_steps=agent.num_timesteps, completed_episodes=progress.episodes)
        metadata.write_text(json.dumps(settings, indent=2))
        env.close()
    print(f'Finished {progress.episodes} training episodes', flush=True)


if __name__ == '__main__':
    main()
