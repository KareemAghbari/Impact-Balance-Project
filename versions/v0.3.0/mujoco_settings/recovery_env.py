from pathlib import Path
import math
import sys
import xml.etree.ElementTree as ET
from lab_scene import dress_lab

import gymnasium as gym
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(ROOT / "src"), str(ROOT / "versions/v0.2.0")]
from balance_observer import BalanceObserver
from environments.balance_env import balance_pitch
from rl.env import BalanceEnv

MASS = 0.015
HEIGHT = 0.085


class RecoveryEnv(BalanceEnv):
    def __init__(self, speeds=(0.5, 1.1), mass=MASS, torque_limit=.2, adaptive=False, heights=(.03,.15), lab=False, drive_scale=1.):
        super().__init__(frame_skip=2, episode_seconds=22)
        scene = ET.parse(ROOT / "models/reference_robot.xml")
        if lab:
            dress_lab(scene)
        self.drive_scale = drive_scale
        if drive_scale != 1.:

            for inertial in scene.findall(".//inertial"):
                inertial.set("mass", str(float(inertial.get("mass")) * drive_scale))
                for key in ("diaginertia","fullinertia"):
                    if key in inertial.attrib:
                        inertia = np.fromstring(inertial.get(key),sep=" ") * drive_scale
                        inertial.set(key, " ".join(map(str,inertia)))
        ball = ET.SubElement(scene.find("worldbody"), "body", name="ball", pos="3 0 .025")
        ET.SubElement(ball, "freejoint", name="ball_free")
        ET.SubElement(ball, "geom", name="ball_geom", type="sphere", size=".025",
                      mass=str(mass), rgba="1 .45 .05 1")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(scene.getroot(), encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.ball = self.model.geom("ball_geom").id
        self.box = self.model.geom("chassis_box").id
        self.fall_pair = {self.model.geom("floor").id, self.box}
        self.chassis = self.model.body("chassis_box").id
        self.observer = BalanceObserver(.004, .1, 1.5, .001)
        self.speeds = speeds
        self.heights = heights
        self.mass = mass
        self.adaptive = adaptive
        self.torque_limit = torque_limit
        self.model.actuator_ctrlrange[:] = np.array([-torque_limit, torque_limit])*drive_scale

    def reading(self):
        d = self.data
        up = d.xmat[self.chassis].reshape(3,3)[:,2]
        v = np.zeros(6)
        mujoco.mj_objectVelocity(self.model,d,mujoco.mjtObj.mjOBJ_BODY,self.chassis,v,0)
        return np.array([math.atan2(up[0],up[2])-balance_pitch,v[1],d.joint("axle").qvel[0],
                         d.joint("second_axle").qvel[0],v[3],v[4]],dtype=np.float32)

    def measured(self, raw, command):
        obs = raw.copy()
        obs[:4] += self.sensor_rng.normal(0,[math.radians(.1),math.radians(1.5),.001,.001])
        estimate = self.observer.measure(obs, command)
        if self.adaptive and abs(obs[1]-estimate[1]) > .18:

            self.observer.state[:2] = obs[:2]
            estimate[:2] = obs[:2]
        self.latest = estimate
        return estimate

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self,seed=seed)
        mujoco.mj_resetData(self.model,self.data)
        self.sensor_rng = np.random.default_rng(self.np_random.integers(2**32))
        self._clear_metrics()
        self.observer.reset()
        self.steps = 0
        self.hit = self.launched = self.done = False
        self.impulse = 0.
        self.side = int(self.np_random.choice([-1,1]))
        self.speed = self.np_random.uniform(*self.speeds)
        friction = self.np_random.uniform(.6,1.)
        for n in ("floor","wheel_geom","second_wheel_geom"):
            self.model.geom(n).friction[0] = friction
        self.contact_height = None
        a = (balance_pitch + math.radians(self.np_random.uniform(-3,3)))/2
        self.data.joint("chassis_base").qpos[3:7] = [math.cos(a),0,math.sin(a),0]
        self.target_height = self.np_random.uniform(*self.heights)
        mujoco.mj_forward(self.model,self.data)
        return self.measured(self.reading(),0), {}

    def should_launch(self):
        return not self.launched and self.hold >= .25 and self.data.time >= 2

    def before_contact_checks(self):
        pass

    def motor_torques(self, action, applied):
        return applied * self.drive_scale

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset before the next episode")
        d = self.data
        if self.should_launch():
            face = np.array([self.side*.020, 0., self.target_height])
            x,y,z = d.xpos[self.chassis] + d.xmat[self.chassis].reshape(3,3) @ face
            gap = .04
            ball = d.joint("ball_free")
            ball.qpos[:] = [x+self.side*(gap+.025),y,z+4.905*(gap/self.speed)**2,1,0,0,0]
            ball.qvel[:] = [-self.side*self.speed,0,0,0,0,0]
            mujoco.mj_forward(self.model,d)
            self.launched = True
        command = float(np.clip(action[0],-1,1))
        gain = 1.0 + (self.torque_limit/.2 - 1.0)*min(abs(self.latest[1])/1.0, 1.0)
        applied = np.clip(.2*command*gain, -self.torque_limit, self.torque_limit)
        d.ctrl[:] = self.motor_torques(action, applied)
        reward = 0.
        dt = self.model.opt.timestep
        for _ in range(2):
            mujoco.mj_step(self.model,d)
            mujoco.mj_forward(self.model,d)
            self.before_contact_checks()
            fell = False
            for i,c in enumerate(d.contact):
                pair = {c.geom1,c.geom2}
                if pair == {self.box,self.ball}:
                    if not self.hit:
                        self.hit = True
                        local = d.xmat[self.chassis].reshape(3,3).T @ (c.pos-d.xpos[self.chassis])
                        self.contact_height = float(local[2])
                        # Start a new hold at first contact so standing before the hit earns no recovery time.
                        self.hold = self.longest_hold = 0.
                    force = np.zeros(6)
                    mujoco.mj_contactForce(self.model,d,i,force)
                    self.impulse += abs((c.frame.reshape(3,3).T @ force[:3])[0])*dt
                fell |= pair == self.fall_pair
            raw = self.reading()
            prev = self.longest_hold
            self._after_physics_step(raw)

            upright = math.exp(-(raw[0]/.10)**2)
            calm = math.exp(-(raw[1]/1.0)**2)
            reward += dt * upright * (.6+.4*calm)
            if self.hit:
                reward += min(self.longest_hold,10)-min(prev,10)
            if fell:
                reward -= 3
                break
        self.steps += 1
        timeout = self.steps >= self.max_steps or (not self.launched and d.time >= 8)
        self.done = fell or timeout
        success = self.hit and self.longest_hold >= 10-1e-9 and not fell
        info = dict(target_height_m=self.target_height, contact_height_m=self.contact_height, mass_kg=self.mass, torque_limit=self.torque_limit*self.drive_scale, drive_scale=self.drive_scale, hit=self.hit, is_success=success, speed=self.speed, side=self.side,
                    impulse_ns=self.impulse, hold_s=self.longest_hold if self.hit else 0.)
        return self.measured(raw,applied/.2), reward, bool(fell), bool(timeout), info
