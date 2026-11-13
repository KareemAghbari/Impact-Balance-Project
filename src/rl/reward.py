import math


def standing_reward(observation, elapsed_seconds, fell=False):
    # Observations: angle error (rad), pitch rate, two wheel speeds (rad/s), vx, vy (m/s).
    pitch_error, _, left_speed, right_speed, vx, vy = map(float, observation)

    # These are smooth reward scales, NOT the stricter pass/fail thresholds.
    angle_cost = (pitch_error / math.radians(5.0)) ** 2
    # Trial 1 stayed upright but rolled at about 0.18 rad/s. Make that costly.
    # These scales remain twice the strict success limits to allow correction.
    wheel_cost = 0.25 * ((left_speed / 0.10) ** 2 + (right_speed / 0.10) ** 2) / 2
    chassis_cost = 0.5 * ((vx / 0.010) ** 2 + (vy / 0.010) ** 2)

    # Keep some balance reward during corrective motion; stopping earns the rest.
    angle_score = math.exp(-angle_cost)
    motion_score = math.exp(-(wheel_cost + chassis_cost))
    score = angle_score * (0.4 + 0.6 * motion_score)
    # Scale by actual simulated duration; a fall may interrupt an action early.
    reward = elapsed_seconds * score - (1.0 if fell else 0.0)
    return reward, {
        "angle_cost": angle_cost,
        "wheel_cost": wheel_cost,
        "chassis_cost": chassis_cost,
        "standing_score": score,
        "angle_score": angle_score,
        "motion_score": motion_score,
    }
