# Run the initial differential-drive controller with scripted steering commands.
import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch

from recovery_env import RecoveryEnv
from straight_drive import StraightDrive
from impact_policy import ImpactDrive
from rl.watch import load_policy

ASSETS = Path(__file__).resolve().parents[1] / 'checkpoints'


class SteeringEnv(RecoveryEnv):
    def __init__(self, **kwargs):
        super().__init__(torque_limit=.4, adaptive=True, drive_scale=3, **kwargs)
        self.action_space = gym.spaces.Box(-1, 1, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (11,), dtype=np.float32)

    def reset(self, **kwargs):
        observation, info = super().reset(**kwargs)
        self.launched = True  # Skip the projectile and its launch timeout.
        self.max_steps = round(27 / self.control_dt)
        self.speed_reference = 0.
        self.set_command(0., 0.)
        return self.steering_observation(observation), info

    def set_command(self, speed, yaw_rate):
        self.target_speed = speed
        self.target_yaw_rate = yaw_rate

    def should_launch(self):
        return False

    def heading_axes(self):
        rotation = self.data.xmat[self.chassis].reshape(3, 3)
        heading = rotation[:2, 0].copy()
        heading /= max(np.linalg.norm(heading), 1e-8)
        return heading, np.array([-heading[1], heading[0]])

    def stationary_target_up(self):
        target = super().stationary_target_up()
        target[:2] = target[0] * self.heading_axes()[0]
        return target

    def reading(self):
        raw = super().reading()
        rotation = self.data.xmat[self.chassis].reshape(3, 3)
        heading, sideways = self.heading_axes()
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                 self.chassis, velocity, 0)
        # Rotate the balance measurements before adding sensor noise and filtering.
        raw[0] -= (np.arcsin(np.clip(rotation[2, 0], -1., 1.))
                   + np.arctan2(rotation[0, 2], rotation[2, 2]))
        raw[1] = sideways @ velocity[:2]
        raw[4:6] = [heading @ velocity[3:5], sideways @ velocity[3:5]]
        return raw

    def steering_observation(self, observation):
        rotation = self.data.xmat[self.chassis].reshape(3, 3)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                 self.chassis, velocity, 0)
        roll = np.arctan2(rotation[2, 1], rotation[2, 2])
        roll_rate = self.heading_axes()[0] @ velocity[:2]
        return np.array([*observation, roll, roll_rate, velocity[2],
                         self.target_speed, self.target_yaw_rate], dtype=np.float32)

    def motor_torques(self, action, applied):
        shared = applied * self.drive_scale
        limit = self.torque_limit * self.drive_scale
        # Leave the pitch controller its requested torque before adding steering.
        room = max(0., limit - abs(shared))
        turn = np.clip(action[1] * limit, -room, room)
        return np.array([shared - turn, shared + turn])

    def step(self, action):
        observation, reward, fell, ended, info = super().step(action)
        return self.steering_observation(observation), reward, fell, ended, info


def steering_action(env, policy, obs):
    step = .18 * env.control_dt
    env.speed_reference += np.clip(env.target_speed - env.speed_reference, -step, step)
    balance = StraightDrive.relative(obs[:6], env.speed_reference)
    # The straight-line policy expects both wheels to represent forward motion.
    balance[2:4] = np.mean(balance[2:4])
    shared = policy.predict(balance)[0][0]
    turn = np.clip(.16 * (env.target_yaw_rate - obs[8]), -.2, .2)
    return np.array([shared, turn], dtype=np.float32)


def command_at(time, side):
    if 2 <= time < 5:
        return 0., side * .55
    if 5 <= time < 9:
        return .15, -side * .40
    if 9 <= time < 12:
        return -.12, 0.
    return 0., 0.


def run(policy, seed, output=None):
    env = SteeringEnv()
    obs, _ = env.reset(seed=seed)
    side = 1 if seed % 2 else -1
    samples = []
    stop_hold = 0.
    try:
        while True:
            now = float(env.data.time)
            speed, yaw = command_at(now, side)
            env.set_command(speed, yaw)
            obs, _, fell, ended, _ = env.step(steering_action(env, policy, obs))
            now = float(env.data.time)
            position = env.data.xpos[env.chassis]
            rotation = env.data.xmat[env.chassis].reshape(3, 3)
            heading = np.arctan2(rotation[1, 0], rotation[0, 0])
            if now >= 12:
                stop_hold = max(stop_hold, min(env.hold, now - 12))
            samples.append((now, *position[:2], heading, obs[4], obs[8], speed, yaw,
                            *env.data.ctrl, obs[0], obs[6]))
            if fell or ended:
                break
    finally:
        env.close()
    data = np.array(samples)
    if output is not None:
        np.savetxt(output, data, delimiter=",", comments="",
                   header="time,x,y,heading,forward,yaw,target_speed,target_yaw,motor_1,motor_2,pitch_error,roll")
    def mean_error(start, end, column, target):
        window = data[(data[:, 0] >= start) & (data[:, 0] < end)]
        return float(np.mean(abs(window[:, column]-window[:, target]))) if len(window) else float("inf")
    turn_error = mean_error(3, 5, 5, 7)
    arc_error = mean_error(7, 9, 5, 7)
    forward_error = mean_error(7, 9, 4, 6)
    reverse_error = mean_error(11, 12, 4, 6)
    passed = (not fell and stop_hold >= 10 and max(turn_error, arc_error) < .2
              and max(forward_error, reverse_error) < .05)
    return dict(seed=seed, fell=fell, stop_hold_s=stop_hold, turn_error=turn_error,
                arc_error=arc_error, forward_error=forward_error,
                reverse_error=reverse_error, passed=passed)


def load_steering_policy():
    torch.set_num_threads(1)
    return ImpactDrive(load_policy(ASSETS / "straight.zip"),
                       json.loads((ASSETS / "drive_catch.json").read_text()))


def main():
    parser = argparse.ArgumentParser(description='Run the initial differential-drive controller with scripted steering commands.')
    parser.add_argument("output", type=Path)
    parser.add_argument("--first", type=int, default=33000)
    parser.add_argument("--trials", type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    policy = load_steering_policy()
    with (args.output / "summary.csv").open("x", newline="") as stream:
        for index in range(args.trials):
            trace = args.output / "steering_trace.csv" if index == 0 else None
            row = run(policy, args.first + index, trace)
            if index == 0:
                writer = csv.DictWriter(stream, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)


if __name__ == "__main__":
    main()
