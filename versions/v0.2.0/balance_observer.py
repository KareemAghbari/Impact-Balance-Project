"""Estimate pitch and pitch rate for the v0.1.0 PPO policy."""
import numpy as np


# One 4 ms step near the balance pose, fitted from pitch, rate, mean wheel
# speed and motor command over 1,900 grounded transitions of the reference robot.
TRANSITION = np.array([
    [1.001229, 0.00400579, 0.000000242],
    [0.409596, 1.001992, 0.00007611],
    [-0.658215, 0.0407359, 1.002622],
])
COMMAND_RESPONSE = np.array([-0.0111314, -3.71142, 11.08995])


class BalanceObserver:
    def __init__(self, dt, pitch_sd_deg, rate_sd_deg_s, encoder_sd):
        if not np.isclose(dt, 0.004):
            raise ValueError("This motion model uses a 4 ms control interval.")
        if min(pitch_sd_deg, rate_sd_deg_s, encoder_sd) < 0:
            raise ValueError("Sensor standard deviations must be nonnegative.")

        # The last term includes uncertainty in the wheel contact model.
        sensor_sd = np.maximum(
            [np.deg2rad(pitch_sd_deg), np.deg2rad(rate_sd_deg_s), max(0.001, encoder_sd)],
            1e-7,
        )
        measurement_cov = np.diag(sensor_sd**2)
        model_cov = np.diag(np.square([1e-8, 1e-6, 0.00002]))
        cov = measurement_cov.copy()
        for _ in range(3000):
            predicted = TRANSITION @ cov @ TRANSITION.T + model_cov
            gain = np.linalg.solve(predicted + measurement_cov, predicted.T).T
            updated = (np.eye(3) - gain) @ predicted
            if np.max(np.abs(updated - cov)) < 1e-15:
                break
            cov = updated
        self.gain = gain
        self.reset()

    def reset(self):
        self.state = None
        self.samples = 0

    def measure(self, reading, previous_command):
        measured = np.array([reading[0], reading[1], (reading[2] + reading[3]) * 0.5])
        if self.samples < 22:
            # The robot starts in midair. Wait through touchdown before predicting.
            self.state = measured
        else:
            predicted = TRANSITION @ self.state + COMMAND_RESPONSE * previous_command
            self.state = predicted + self.gain @ (measured - predicted)
        self.samples += 1
        observation = reading.copy()
        observation[:2] = self.state[:2]
        return observation
