import sys
import time


import glfw
import mujoco
import numpy as np
from play_steering import Playground
from steering_drive import load_steering_policy, steering_action
from pid_drive import PIDDrive, FAST_MOVING_GAINS


def enlarge_lab(scene):
    from lab_scene import dress_lab
    dress_lab(scene)
    world = scene.find("worldbody")
    world.find("geom[@name='floor']").set("size", "16 12 .1")
    for geom in world.findall("geom"):
        if "pos" not in geom.attrib or geom.get("name") == "floor":
            continue
        x, y, z = map(float, geom.get("pos").split())
        if z > .02:
            geom.set("pos", f"{x * 5} {y * 5} {z}")
            if abs(y) >= 1.18:
                size = geom.get("size").split()
                size[0] = str(float(size[0]) * 5)
                geom.set("size", " ".join(size))
        else:
            geom.set("pos", f"{x * 5} {y * 4} {z}")
            size = geom.get("size").split()
            size[0] = str(float(size[0]) * 5)
            geom.set("size", " ".join(size))

    import xml.etree.ElementTree as ET

    def prop(kind, size, color, **attrs):
        ET.SubElement(world, "geom", type=kind, size=size, rgba=color,
                      contype="0", conaffinity="0", **attrs)

    graphite = ".07 .10 .14 1"
    steel = ".35 .44 .52 1"
    cyan = ".08 .85 .96 1"
    amber = "1 .43 .10 1"
    for side in (-1, 1):
        for bay, x in enumerate((-5.2, -2.6, 0., 2.6, 5.2)):
            y = side * 3.15
            accent = cyan if (bay + (side > 0)) % 2 else amber
            prop("box", ".78 .62 .09", graphite, pos=f"{x} {y} .09")
            prop("box", ".73 .025 .035", accent, pos=f"{x} {y-side*.60} .15")
            prop("cylinder", ".33 .12", steel, pos=f"{x} {y} .29")
            joints = [(x,y,.45), (x-.20,y,.85), (x+.14,y,1.75),
                      (x+.70,y-side*.36,1.60), (x+.84,y-side*.58,1.30)]
            for a, b in zip(joints, joints[1:]):
                points = " ".join(str(v) for v in (*a,*b))
                prop("capsule", ".13", steel, fromto=points)
                stripe = " ".join(str(v) for v in
                    (a[0],a[1]-side*.12,a[2],b[0],b[1]-side*.12,b[2]))
                prop("capsule", ".026", accent, fromto=stripe)
            for jx,jy,jz in joints[1:]:
                prop("sphere", ".17", graphite, pos=f"{jx} {jy} {jz}")
                prop("sphere", ".075", accent, pos=f"{jx} {jy-side*.14} {jz}")
            for finger in (-1,1):
                prop("box", ".045 .05 .15", steel,
                     pos=f"{x+.84+finger*.09} {y-side*.58} 1.14")
            prop("box", ".65 .055 .39", graphite, pos=f"{x} {side*4.55} 1.20")
            prop("box", ".59 .007 .33", ".035 .14 .22 1",
                 pos=f"{x} {side*4.49} 1.20")
            for line in range(6):
                prop("box", f"{.24+line%3*.08} .009 .012", accent,
                     pos=f"{x-.08} {side*4.48} {.99+line*.08}")
        prop("box", "7.3 .015 .004", cyan, pos=f"0 {side*2.2} .004")
        prop("box", "7.3 .032 .023", cyan, pos=f"0 {side*4.70} 2.35")
        for x in (-7., 7.):
            prop("box", ".09 .11 1.23", graphite, pos=f"{x} {side*4.7} 1.23")
            prop("box", ".03 .025 .95", amber, pos=f"{x} {side*4.58} 1.23")


def aim_shot(env, offset, incoming, speed):
    d = env.data
    box = d.geom_xmat[env.box].reshape(3, 3)
    target = d.xpos[env.chassis] + offset
    flight = .45 / speed
    launch = target - .45 * incoming
    launch[2] += 4.905 * flight**2
    ball = d.joint("ball_free")
    ball.qpos[:] = [*launch, 1, 0, 0, 0]
    ball.qvel[:] = [*(incoming * speed), 0., 0., 0.]
    env.shot_side = 1 if box[:, 0] @ -incoming >= 0 else -1
    env.shot_status = "Mouse shot"
    env.hit = False
    env.impulse = 0.
    env.shot_time = d.time
    mujoco.mj_forward(env.model, d)
    env.before_contact_checks()


def main():
    if not glfw.init():
        raise RuntimeError("GLFW could not start")
    window = glfw.create_window(1400, 760, "Impact-Balance | PID and PPO robotics labs", None, None)
    if window is None:
        glfw.terminate()
        raise RuntimeError("Could not create comparison window")
    glfw.make_context_current(window)
    glfw.swap_interval(0)
    import recovery_env
    recovery_env.dress_lab = enlarge_lab
    envs = [Playground(mass=.2, lab=True), Playground(mass=.2, lab=True)]
    for i in np.flatnonzero(envs[1].model.geom_bodyid):
        color = envs[1].model.geom_rgba[i]
        if i != envs[1].ball and color[0] > .8 and color[1] < .4:
            color[:3] = [.2, .76, .86]
    # Each pane owns its own physics state and camera. Keyboard commands are shared.
    scenes = [mujoco.MjvScene(e.model, maxgeom=1000) for e in envs]
    contexts = [mujoco.MjrContext(e.model, mujoco.mjtFontScale.mjFONTSCALE_150) for e in envs]
    cameras = [mujoco.MjvCamera(), mujoco.MjvCamera()]
    option = mujoco.MjvOption()
    for camera in cameras:
        camera.distance = 5.4
        camera.azimuth = 125
        camera.elevation = -24
    policy = load_steering_policy()
    seed, speed = 39100, 4.
    scripted = launched = False
    keys = []
    clicks = []
    pan = np.zeros(3)
    last_cursor = glfw.get_cursor_pos(window)

    def drag(window, x, y):
        nonlocal last_cursor
        dx, dy = x - last_cursor[0], y - last_cursor[1]
        last_cursor = x, y
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            for camera in cameras:
                camera.azimuth -= .35 * dx
                camera.elevation = float(np.clip(camera.elevation + .35 * dy, -89, 89))
        if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS:
            heading = np.deg2rad(cameras[0].azimuth)
            right = np.array([-np.sin(heading), np.cos(heading), 0.])
            forward = np.array([np.cos(heading), np.sin(heading), 0.])
            pan[:] += (dy * forward - dx * right) * cameras[0].distance / 550

    glfw.set_cursor_pos_callback(window, drag)
    def mouse(window, button, action, mods):
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            clicks.append(glfw.get_cursor_pos(window))
    def zoom(window, dx, dy):
        for camera in cameras:
            camera.distance = float(np.clip(camera.distance * .85**dy, .6, 18.))
    glfw.set_mouse_button_callback(window, mouse)
    glfw.set_scroll_callback(window, zoom)
    glfw.set_key_callback(window, lambda _window, key, scan, action, mods:
                          keys.append(key) if action == glfw.PRESS else None)

    def reset():
        observations = []
        for env in envs:
            observations.append(env.reset(seed=seed)[0])
            env.park_ball()
        return observations, PIDDrive(moving_gains=FAST_MOVING_GAINS)

    observations, pid = reset()
    print("Split-screen labs open", flush=True)
    next_tick = time.perf_counter()
    next_render = next_tick
    try:
        while not glfw.window_should_close(window):
            glfw.poll_events()
            for key in keys:
                if key == glfw.KEY_ESCAPE:
                    glfw.set_window_should_close(window, True)
                elif key == glfw.KEY_C:
                    pan[:] = 0
                    for camera in cameras:
                        camera.azimuth, camera.elevation, camera.distance = 125, -24, 5.4
                elif key in (glfw.KEY_R, glfw.KEY_N, glfw.KEY_T):
                    seed += int(key == glfw.KEY_N)
                    scripted = key == glfw.KEY_T
                    launched = False
                    observations, pid = reset()
                elif key in (glfw.KEY_F, glfw.KEY_B):
                    for env in envs:
                        if not env.done:
                            env.throw(1 if key == glfw.KEY_F else -1, speed)
                elif key in (glfw.KEY_LEFT_BRACKET, glfw.KEY_RIGHT_BRACKET):
                    speed = float(np.clip(speed + (.25 if key == glfw.KEY_RIGHT_BRACKET else -.25), 1.2, 4))
            keys.clear()
            for x, y in clicks:
                width, height = glfw.get_window_size(window)
                if min(width, height) <= 0:
                    continue
                pane = int(x >= width / 2)
                env = envs[pane]
                hit = np.zeros(3)
                ids = [np.empty(1, dtype=np.int32) for _ in range(3)]
                selected = mujoco.mjv_select(env.model, env.data, option, width / (2 * height),
                    x / (width / 2) - pane, 1 - y / height, scenes[pane], hit, *ids)
                if selected < 0:
                    continue
                camera_pos = np.mean([camera.pos for camera in scenes[pane].camera], axis=0)
                incoming = hit - camera_pos
                incoming /= max(np.linalg.norm(incoming), 1e-8)
                offset = hit - env.data.xpos[env.chassis]
                for target_env in envs:
                    if not target_env.done:
                        aim_shot(target_env, offset, incoming, speed)
            clicks.clear()

            now = time.perf_counter()
            if now >= next_tick:
                t = max(env.data.time for env in envs)
                def pressed(key):
                    return int(glfw.get_key(window, key) == glfw.PRESS) if glfw.get_window_attrib(window, glfw.FOCUSED) else 0
                command = (.25*(pressed(glfw.KEY_UP)-pressed(glfw.KEY_DOWN)),
                           .55*(pressed(glfw.KEY_LEFT)-pressed(glfw.KEY_RIGHT)))
                if scripted:
                    command = (.25, .4) if 2 <= t < 10 else (0., 0.)
                    if not launched and t >= 5:
                        for env in envs:
                            if not env.done:
                                env.throw(1, speed, angle_deg=25., height_m=.085)
                        launched = True
                for index, env in enumerate(envs):
                    if not env.done:
                        env.set_command(*command)
                        obs = observations[index]
                        action = pid.action(env, obs) if index == 0 else steering_action(env, policy, obs)
                        observations[index] = env.step(action)[0]
                next_tick = max(next_tick + .004, now - .012)

            if now >= next_render:
                width, height = glfw.get_framebuffer_size(window)
                half = width // 2
                for i, env in enumerate(envs):
                    if half < 8 or height < 8:
                        break
                    rect = mujoco.MjrRect(i*half, 0, half-2, height)
                    cameras[i].lookat[:] = env.data.xpos[env.chassis] + [0, 0, .12] + pan
                    mujoco.mjv_updateScene(env.model, env.data, option, None, cameras[i],
                                           mujoco.mjtCatBit.mjCAT_ALL, scenes[i])
                    mujoco.mjr_render(rect, scenes[i], contexts[i])
                    label = "PID | orange" if i == 0 else "PPO + feedback | cyan"
                    status = "Fell" if env.done else f"Stationary hold {env.hold:.2f} s"
                    mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        rect, f"{label}\n{status}\n{env.shot_status}", "", contexts[i])
                    mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                        rect, f"Seed {seed} | 200 g at {speed:.2f} m/s\nArrows drive | Left click shoot | Scroll zoom\nRight drag orbit | Middle drag pan | C reset camera | F/B throw | T demo\nR reset | N next seed | [ / ] speed", "", contexts[i])
                glfw.swap_buffers(window)
                next_render = now + 1/35
            time.sleep(.001)
    finally:
        for context in contexts:
            context.free()
        for env in envs:
            env.close()
        glfw.destroy_window(window)
        glfw.terminate()


if __name__ == "__main__":
    main()
