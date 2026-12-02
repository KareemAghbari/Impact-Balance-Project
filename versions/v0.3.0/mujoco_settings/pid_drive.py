# Pitch and speed feedback with bounded integral action.
import numpy as np


FAST_MOVING_GAINS = (4.5, .22, 4.8, .6)


class PIDDrive:
    def __init__(self, gains=(4.5, .22, 1.2, .05), moving_gains=None):
        self.gains = gains
        self.moving_gains = moving_gains
        self.integral = 0.

    def action(self, env, obs):
        pitch, rate = obs[:2]
        dt = env.control_dt
        # Ramp the speed target so a key press does not ask for instant acceleration.
        speed_step = .18 * dt
        env.speed_reference += np.clip(env.target_speed - env.speed_reference,
                                       -speed_step, speed_step)
        speed_error = obs[4] - env.speed_reference
        # Integrate speed error only while the torque command has room to respond.
        candidate = np.clip(self.integral + speed_error * dt, -.15, .15)
        # Keep the tested standing gains when the drive command returns to zero.
        kp, kd, kv, ki = (self.moving_gains if self.moving_gains is not None
                          and env.target_speed else self.gains)
        shared = kp * pitch + kd * rate + kv * speed_error + ki * candidate
        if abs(shared) < 1:
            self.integral = candidate
        # Send yaw correction to the differential wheel torque.
        yaw_error = env.target_yaw_rate - obs[8]
        return np.array([np.clip(shared, -1, 1), np.clip(.16 * yaw_error, -.2, .2)])
