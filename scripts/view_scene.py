import sys
import time

import mujoco
import mujoco.viewer
from threading import Event

model = mujoco.MjModel.from_xml_path(sys.argv[1])
data = mujoco.MjData(model)

ball_vx = model.joint("ball_free").dofadr[0]
replay = Event()


def handle_key(keycode):
    if keycode == ord("T"):
        replay.set()


replay.set()  # Queue the first throw when the viewer opens.

with mujoco.viewer.launch_passive(model, data, key_callback=handle_key) as viewer:
    while viewer.is_running():
        if replay.is_set():
            replay.clear()
            with viewer.lock():
                mujoco.mj_resetData(model, data)
                data.qvel[ball_vx] = 5.0
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1.0)  # Show the starting pose before the throw.

        if data.time < 2.0:
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(10 * model.opt.timestep)
        else:
            time.sleep(0.05)