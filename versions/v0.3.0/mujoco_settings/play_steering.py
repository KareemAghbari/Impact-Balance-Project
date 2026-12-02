# Drive the 3D robot and launch oblique front or rear strikes.
import argparse
from collections import deque
import ctypes
import math
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

from pid_drive import FAST_MOVING_GAINS, PIDDrive
from steering_drive import SteeringEnv, load_steering_policy, steering_action


class Playground(SteeringEnv):
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.max_steps = math.inf
        self.shot_side = None
        self.shot_status = "Ready"
        self.wheels = {self.model.geom(name).id for name in ("wheel_geom", "second_wheel_geom")}
        return obs, info

    def throw(self, side, speed, *, angle_deg=None, height_m=None):
        d = self.data
        rotation = d.geom_xmat[self.box].reshape(3, 3)
        size = self.model.geom_size[self.box]
        angle = self.np_random.choice([-1, 1]) * self.np_random.uniform(8, 30)
        if angle_deg is not None:
            angle = angle_deg
        height = self.np_random.uniform(-.65, .65) * size[2] if height_m is None else height_m - self.model.geom_pos[self.box, 2]
        if abs(height) >= size[2] - .001:
            raise ValueError('Target height must be inside the chassis face.')
        offset = self.np_random.uniform(-.65, .65) * size[1] if height_m is None else 0.
        angle_rad = math.radians(angle)
        approach = rotation @ [side * math.cos(angle_rad), math.sin(angle_rad), 0.]
        target = d.geom_xpos[self.box] + rotation @ [
            side * size[0], offset, height,
        ]
        flight = .10 / speed
        radius = self.model.geom_size[self.ball, 0]
        # Lead the moving chassis over the short flight and compensate for gravity.
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_GEOM, self.box, velocity, 0)
        center_at_contact = target + rotation[:, 0] * side * radius + velocity[3:] * flight
        launch = center_at_contact + approach * speed * flight
        launch[2] += 4.905 * flight**2
        ball = d.joint("ball_free")
        ball.qpos[:] = [*launch, 1, 0, 0, 0]
        ball.qvel[:] = [*(-approach * speed), 0, 0, 0]
        self.shot_side = side
        self.shot_status = f"{'Front' if side > 0 else 'Rear'} throw {angle:+.0f} deg"
        self.hit = False
        self.impulse = 0.
        self.shot_time = d.time
        mujoco.mj_forward(self.model, d)
        self.before_contact_checks()

    def before_contact_checks(self):
        if self.shot_side is None:
            return
        d = self.data
        others = {
            c.geom2 if c.geom1 == self.ball else c.geom1
            for c in d.contact if self.ball in (c.geom1, c.geom2)
        }
        # A sphere centered beyond X but inside Y and Z can only meet this face.
        if self.box in others:
            local = d.geom_xmat[self.box].reshape(3, 3).T @ (
                d.geom_xpos[self.ball] - d.geom_xpos[self.box]
            )
            size = self.model.geom_size[self.box]
            face_hit = self.shot_side * local[0] >= size[0] and np.all(
                np.abs(local[1:]) < size[1:] - .001
            )
            if face_hit and not others.intersection(self.wheels):
                if not self.hit:
                    self.shot_status += " | Face hit"
                return
        elif not others.intersection(self.wheels):
            if not self.hit and d.time - self.shot_time > .65:
                self.shot_status += " | Miss"
                self.shot_side = None
                self.park_ball()
            return
        # Remove invalid contacts before the next step can apply an impulse.
        self.shot_status += " | Blocked side, edge or wheel contact"
        self.shot_side = None
        self.park_ball()

    def park_ball(self):
        ball = self.data.joint("ball_free")
        ball.qpos[:] = [20, 20, .05, 1, 0, 0, 0]
        ball.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)


def keyboard_command(drive_speed):
    windows = ctypes.windll.user32
    pid = ctypes.c_ulong()
    windows.GetWindowThreadProcessId(windows.GetForegroundWindow(), ctypes.byref(pid))
    if pid.value != os.getpid():
        return 0., 0.

    def pressed(key):
        return int(bool(windows.GetAsyncKeyState(ord(key)) & 0x8000))

    return drive_speed * (pressed("W") - pressed("S")), .55 * (pressed("A") - pressed("D"))


def main():
    parser = argparse.ArgumentParser(description='Drive the 3D robot and launch oblique front or rear strikes.')
    parser.add_argument("--seed", type=int, default=34100)
    parser.add_argument("--speed", type=float, default=1.8)
    parser.add_argument("--controller", choices=("ppo", "pid"), default="ppo")
    parser.add_argument("--drive-speed", type=float, choices=(.15, .25), default=.15)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 1.2 <= args.speed <= 4:
        parser.error("Choose a launch speed from 1.2 to 4 m/s.")
    if args.smoke:
        smoke_test(args.seed)
        return
    env = Playground(mass=.06, lab=True)
    policy = load_steering_policy() if args.controller == "ppo" else None
    moving_gains = FAST_MOVING_GAINS if args.drive_speed == .25 else None
    pid_controller = PIDDrive(moving_gains=moving_gains)
    obs, _ = env.reset(seed=args.seed)
    env.park_ball()
    keys = deque()
    speed = args.speed
    seed = args.seed
    frame = 0
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=keys.append) as viewer:
        print(f"3D playground open | seed {seed}", flush=True)
        viewer.cam.distance = .75
        viewer.cam.azimuth = 135
        viewer.cam.elevation = -28
        while viewer.is_running():
            start = time.perf_counter()
            while keys:
                key = keys.popleft()
                if key in (ord("R"), ord("N")):
                    seed += int(key == ord("N"))
                    obs, _ = env.reset(seed=seed)
                    env.park_ball()
                    pid_controller = PIDDrive(moving_gains=moving_gains)
                elif key in (ord("F"), ord("B")) and not env.done:
                    env.throw(1 if key == ord("F") else -1, speed)
                elif key in (ord("["), ord("]")):
                    speed = float(np.clip(speed + (.25 if key == ord("]") else -.25), 1.2, 4))
            if not env.done:
                env.set_command(*keyboard_command(args.drive_speed))
                action = pid_controller.action(env, obs) if policy is None else steering_action(env, policy, obs)
                obs, _, _, _, _ = env.step(action)
            if frame % 4 == 0:
                with viewer.lock():
                    viewer.cam.lookat[:] = env.data.xpos[env.chassis] + [0, 0, .06]
                status = "Fell | R to reset" if env.done else f"Stationary hold {env.hold:.1f} / 10 s"
                viewer.set_texts((None, None,
                    "W/S drive | A/D steer | F/B front/rear throw | [/] speed | R reset | N new seed\n"
                    f"{status} | {env.shot_status}\n"
                    f"{args.controller.upper()} | Seed {seed} | Ball 60 g at {speed:.2f} m/s | "
                    f"Forward {obs[4]:+.2f} m/s | Turn {obs[8]:+.2f} rad/s", ""))
                viewer.sync()
            frame += 1
            time.sleep(max(0., env.control_dt - (time.perf_counter() - start)))
    env.close()


def smoke_test(seed):
    policy = load_steering_policy()
    for side in (1, -1):
        env = Playground(mass=.06, lab=True)
        obs, _ = env.reset(seed=seed)
        env.park_ball()
        for _ in range(500):
            obs, _, fell, _, _ = env.step(steering_action(env, policy, obs))
            assert not fell
        env.throw(side, 1.8)
        for _ in range(160):
            obs, _, fell, _, _ = env.step(steering_action(env, policy, obs))
            if env.hit or fell:
                break
        assert env.hit, env.shot_status
        print(env.shot_status, flush=True)
        # Place the ball against the chassis flank and check that it is removed.
        d = env.data
        radius = env.model.geom_size[env.ball, 0]
        local_center = [0., env.model.geom_size[env.box, 1] + radius - .002, 0.]
        position = d.geom_xpos[env.box] + d.geom_xmat[env.box].reshape(3, 3) @ local_center
        d.joint("ball_free").qpos[:] = [*position, 1, 0, 0, 0]
        mujoco.mj_forward(env.model, d)
        assert any({c.geom1, c.geom2} == {env.box, env.ball} for c in d.contact)
        env.before_contact_checks()
        assert env.shot_side is None and "Blocked" in env.shot_status
        assert all(env.ball not in (c.geom1, c.geom2) for c in d.contact)
        print("Verified flank contact blocked", flush=True)
        env.close()


if __name__ == "__main__":
    main()
