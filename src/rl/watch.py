# Watch saved policies or a selected live training worker.
import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from environments.balance_env import model, read_observation
from rl.settings import selected_run
from rl.env import BalanceEnv
from rl.observation_options import TrainingOptions


def open_viewer(data, key_callback=None):
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(model, data, key_callback=key_callback,
                                         show_left_ui=False, show_right_ui=False)
    with viewer.lock():
        viewer.cam.distance = .65
        viewer.cam.azimuth = 130
        viewer.cam.elevation = -15
    return viewer


def draw(viewer, data, title, status, hold, controls):
    raw = read_observation(data)
    with viewer.lock():
        viewer.cam.lookat[:] = data.body('chassis_box').xpos + np.array([0, 0, .05])
    text = (f'{title}\n{status}\n'
            f'Time {data.time:.2f}s | pitch error {math.degrees(raw[0]):+.2f} deg\n'
            f'Wheel speeds {raw[2]:+.3f}, {raw[3]:+.3f} rad/s\n'
            f'Chassis speed {np.linalg.norm(raw[4:6]):.4f} m/s | X {data.qpos[0]:+.3f} m\n'
            f'Current stationary hold {hold:.2f} / 10 s\n{controls}')
    viewer.set_texts((None, None, text, ''))
    viewer.sync()


def load_policy(path):
    # Playback only needs the weights. Older runs used different training schedules.
    return PPO.load(path, device='cpu', custom_objects={'lr_schedule': lambda _: 0.0})


def load_trial(run, checkpoint=None):
    settings = json.loads((run / 'settings.json').read_text(encoding='utf-8'))
    sources = {
        ROOT / 'src/rl/env.py': 'gym_balance_env.py',
        ROOT / 'src/rl/reward.py': 'standing_reward.py',
        ROOT / 'models/reference_robot.xml': 'reference_robot.xml',
        ROOT / 'src/environments/balance_env.py': 'balance_env.py',
    }
    for flag, name in [('center_policy', 'policy.py'), ('balance_curriculum', 'curriculum.py'),
                       ('training_options', 'observation_options.py')]:
        if settings.get(flag):
            sources[ROOT / 'src/rl' / name] = name
    for current, legacy_name in sources.items():
        saved = run / 'source_snapshot' / current.name
        if not saved.is_file():
            saved = saved.with_name(legacy_name)
        if not saved.is_file() or current.read_text(encoding='utf-8') != saved.read_text(encoding='utf-8'):
            raise ValueError(f'Training source differs: {current.name}')
    agent = load_policy(checkpoint or run / 'final_model.zip')
    env = TrainingOptions(
        BalanceEnv(frame_skip=settings['frame_skip'], episode_seconds=settings['episode_seconds']),
        normalize=settings.get('normalize_observations', False),
        reward_mode=settings.get('reward_mode', 'base'),
    )
    return agent, env, settings


def checkpoints(run):
    paths = [run / 'initial_model.zip']
    paths += sorted((run / 'checkpoints').glob('balance_ppo_*_steps.zip'),
                    key=lambda p: int(p.stem.split('_')[-2]))
    paths.extend([run / 'best_model.zip', run / 'final_model.zip'])
    return [p for p in paths if p.exists()]


class TrainingViewer(BaseCallback):
    def __init__(self):
        super().__init__()
        self.worker = 0
        self.viewer = None
        self.next_frame = 0.0

    def handle_key(self, key):
        if ord('1') <= key <= ord('9'):
            self.worker = min(key - ord('1'), self.training_env.num_envs - 1)

    def _on_training_start(self):
        self.data = mujoco.MjData(model)
        self.control_dt = self.training_env.get_attr('control_dt', indices=[0])[0]
        self.viewer = open_viewer(self.data, self.handle_key)
        print('Live training viewer opened. Keys 1-4 select a worker; close to continue headless.', flush=True)

    def _on_step(self):
        if not self.viewer.is_running():
            return True
        if self.n_calls % 4 and not self.locals['dones'][self.worker]:
            return True
        state = self.training_env.env_method('viewer_state', indices=[self.worker])[0]
        self.data.qpos[:] = state['qpos']
        self.data.qvel[:] = state['qvel']
        self.data.ctrl[:] = state['ctrl']
        self.data.time = state['time']
        mujoco.mj_forward(model, self.data)
        draw(self.viewer, self.data,
             f'LIVE TRAINING | worker {self.worker + 1} | episode {state["episode"]}',
             f'Exploration ON | combined training steps {self.num_timesteps:,}',
             state['hold'], 'Keys 1-4: select worker | close window: continue training headless')
        # Pace collection so the selected worker can be watched in real time.
        now = time.perf_counter()
        time.sleep(max(0, self.next_frame - now))
        self.next_frame = max(now, self.next_frame) + self.control_dt * 4
        return True

    def _on_training_end(self):
        if self.viewer is not None:
            self.viewer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, nargs='+')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--explore', action='store_true')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--episodes', type=int, default=1)
    args = parser.parse_args()
    args.run = args.run or [selected_run()]
    if not math.isfinite(args.speed) or args.speed <= 0 or args.episodes < 1:
        parser.error('Use positive speed and episode count')
    if not 0 <= args.seed <= 2**32 - args.episodes:
        parser.error('Use valid nonnegative seeds')
    if args.checkpoint and len(args.run) != 1:
        parser.error('Select a checkpoint for one run at a time')
    torch.set_num_threads(1)
    run_index, seed = 0, args.seed
    agent, env, settings = load_trial(args.run[0], args.checkpoint)
    commands = deque()
    viewer = None
    try:
        if args.headless:
            for start in range(seed, seed + args.episodes):
                obs, info = env.reset(seed=start)
                while True:
                    action, _ = agent.predict(obs, deterministic=not args.explore)
                    obs, _, ended, timeout, info = env.step(action)
                    if ended or timeout:
                        break
                print(f'Seed {start} | hold {info["longest_hold_s"]:.3f}s | '
                      f'success {info["is_success"]} | fell {ended}', flush=True)
            return
        display_data = mujoco.MjData(model)
        viewer = open_viewer(display_data, lambda key: commands.append(key))
        obs, info = env.reset(seed=seed)
        done, paused, stage_index = False, False, None
        stage_name = args.checkpoint.name if args.checkpoint else 'final_model.zip'
        next_render = 0.0
        print('MuJoCo playback opened. R replay, N next starting seed, B next run, C next checkpoint, P pause.', flush=True)
        while viewer.is_running():
            started = time.perf_counter()
            while commands:
                key = commands.popleft()
                if key == ord('P'):
                    paused = not paused
                elif key in (ord('R'), ord('N'), ord('B'), ord('C')):
                    if key == ord('N'):
                        seed += 1
                    if key in (ord('B'), ord('C')):
                        env.close()
                        if key == ord('B'):
                            run_index = (run_index + 1) % len(args.run)
                            stage_index = None
                            chosen = None
                        else:
                            stages = checkpoints(args.run[run_index])
                            stage_index = 0 if stage_index is None else (stage_index + 1) % len(stages)
                            chosen = stages[stage_index]
                        stage_name = chosen.name if chosen else 'final_model.zip'
                        agent, env, settings = load_trial(args.run[run_index], chosen)
                    obs, info = env.reset(seed=seed)
                    done = False
                    paused = False
            if not paused and not done:
                action, _ = agent.predict(obs, deterministic=not args.explore)
                obs, _, ended, timeout, info = env.step(action)
                done = ended or timeout
                if done:
                    print(f'Training seed {settings["seed"]} | start {seed} | {stage_name} | '
                          f'hold {info["longest_hold_s"]:.3f}s | success {info["is_success"]} | fell {ended}', flush=True)
            now = time.perf_counter()
            if now >= next_render:
                status = ('PASS' if info['is_success'] else 'FAIL') if done else ('PAUSED' if paused else 'RUNNING')
                source = env.unwrapped.data
                display_data.qpos[:] = source.qpos
                display_data.qvel[:] = source.qvel
                display_data.ctrl[:] = source.ctrl
                display_data.time = source.time
                mujoco.mj_forward(model, display_data)
                draw(viewer, display_data,
                     f'POLICY PLAYBACK | training seed {settings["seed"]} | start {seed}',
                     f'{stage_name} | {status} | exploration {"ON" if args.explore else "OFF"}',
                     env.unwrapped.hold,
                     'R replay | N next start | B next run | C next checkpoint | P pause')
                next_render = now + 1/60
            delay = .016 if done or paused else env.unwrapped.control_dt / args.speed
            time.sleep(max(0, delay - (time.perf_counter() - started)))
    finally:
        env.close()
        if viewer is not None:
            viewer.close()


if __name__ == '__main__':
    main()
