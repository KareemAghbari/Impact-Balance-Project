import math
from pathlib import Path

import mujoco
import numpy as np


scene = Path(__file__).resolve().parents[2] / "models" / "reference_robot.xml" #Create
model = mujoco.MjModel.from_xml_path(str(scene))

# The calculated stationary balance pose, in radians.
balance_pitch = -math.atan2(0.00155, 0.031)


def reset_robot(seed=None):
    rng = np.random.default_rng(seed) #Choose a random seed for reproducibility.
    data = mujoco.MjData(model) #Create a new simulation data object.

    # Choose a starting lean within ±3° of the balance pose.
    offset = rng.uniform(-math.radians(3), math.radians(3))
    start_pitch = balance_pitch + offset

    # Rotate the chassis around Y using a quaternion.
    half_angle = start_pitch / 2
    data.joint("chassis_base").qpos[3:7] = [
        math.cos(half_angle), 0.0, math.sin(half_angle), 0.0
    ]
    mujoco.mj_forward(model, data) #Refreshes the simulation state after modifying the joint position.

    return data, start_pitch

def read_observation(data): #This function reads tehe robots current state and returns an observation vector containing the pitch error, lateral velocity, wheel velocities, and linear velocities in the X and Y directions.
    # Read the chassis's current pitch from its up direction.
    orientation = data.body("chassis_box").xmat.reshape(3, 3)
    up_x, _, up_z = orientation[:, 2]
    pitch = math.atan2(up_x, up_z) #This is to calculate the pitch angle of the robot based on its orientation matrix.

    # MuJoCo returns [angular X, Y, Z, linear X, Y, Z].
    # The final 0 requests velocities expressed in world coordinates.
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(
        model, #Use robots physical desciption
        data, #Inspect current simulation state data
        mujoco.mjtObj.mjOBJ_BODY, #Specify the type of object we want to measure velocity for (a body)
        model.body("chassis_box").id, #Specifies which "body" we want to measure
        velocity,
        0,
    )

    # Return all 6 observations as one vector
    return np.array(
        [
            pitch - balance_pitch, # Pitch error
            velocity[1], # Angular velocity around Y
            data.joint("axle").qvel[0], # Rotational velocity of the first axle
            data.joint("second_axle").qvel[0], # Rotational velocity of the second axle
            velocity[3], # Linear X velocity
            velocity[4], # Linear Y velocity
        ],
        dtype=np.float32,
    )

def apply_torque(data, torque):
    # Keep the requested torque within both motor limits.
    torque = float(np.clip(torque, -0.20, 0.20))
    data.actuator("wheel_motor").ctrl[0] = torque
    data.actuator("second_wheel_motor").ctrl[0] = torque

    # Advance one physics step and refresh the resulting observations.
    mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    return read_observation(data)


def apply_action(data, action):
    # Convert PPO's normalized action into a bounded motor torque.
    action = float(np.clip(action, -1.0, 1.0))
    torque = action * 0.20

    # Hold the same torque for five 2 ms physics steps.
    for _ in range(5):
        observation = apply_torque(data, torque)

    return observation


if __name__ == "__main__":
    data, _ = reset_robot(seed=1)

    print("Before:", read_observation(data))

    observation = apply_action(data, action=0.05)

    print("After: ", observation)
    print(f"Applied torque: {data.actuator('wheel_motor').ctrl[0]:.3f} N·m")
    print(f"Simulated time: {data.time:.3f} s")