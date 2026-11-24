# Print and save rolling training measurements from completed episodes.
import csv
from collections import deque

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


# Monitor copies these measurements from the environment when an episode ends.
EPISODE_METRICS = (
    "sim_time", "chassis_contact", "longest_hold_s", "is_success",
    "peak_pitch_error_deg", "rms_pitch_error_deg", "mean_chassis_speed_m_s",
    "mean_wheel_speed_rad_s", "torque_limit_fraction",
)


class TrainingProgress(BaseCallback):
    def __init__(self, csv_path, window=20):
        super().__init__()
        self.csv_path = csv_path
        self.recent = deque(maxlen=window)
        self.episodes = 0

    def _on_step(self):
        # Read the completed-episode summary from Monitor.
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is None:
                continue
            self.episodes += 1
            self.recent.append(episode)
            average = lambda key: float(np.mean([row[key] for row in self.recent]))
            model = getattr(self, "model", None)
            std = float(model.policy.log_std.exp().detach().cpu().mean()) if model is not None else float("nan")
            row = {
                "episode": self.episodes,
                "action_std": std,
                "torque_std_nm": 0.2 * std,
                "training_steps": self.num_timesteps,
                "window_episodes": len(self.recent),
                "episode_reward": episode["r"],
                "mean_reward": average("r"),
                "mean_duration_s": average("sim_time"),
                "fall_rate": average("chassis_contact"),
                "success_rate": average("is_success"),
                "mean_longest_hold_s": average("longest_hold_s"),
                "best_hold_s": max(e["longest_hold_s"] for e in self.recent),
                "mean_rms_pitch_error_deg": average("rms_pitch_error_deg"),
                "mean_chassis_speed_m_s": average("mean_chassis_speed_m_s"),
                "mean_wheel_speed_rad_s": average("mean_wheel_speed_rad_s"),
                "torque_limit_fraction": average("torque_limit_fraction"),
            }
            print(
                f"Episode {self.episodes} | steps {self.num_timesteps:,} | "
                f"reward {episode['r']:+.3f} | last {len(self.recent)} episodes: "
                f"avg reward {row['mean_reward']:+.3f} | "
                f"duration {row['mean_duration_s']:.2f}s | "
                f"falls {row['fall_rate']:.0%} | success {row['success_rate']:.0%}\n"
                f"  hold avg/best {row['mean_longest_hold_s']:.2f}/{row['best_hold_s']:.2f}s | "
                f"RMS angle {row['mean_rms_pitch_error_deg']:.2f}deg | "
                f"speed {row['mean_chassis_speed_m_s']:.4f}m/s | "
                f"wheels {row['mean_wheel_speed_rad_s']:.2f}rad/s | "
                f"torque at limit {row['torque_limit_fraction']:.0%} | action std {std:.6f}",
                flush=True,
            )
            # Open and close on each episode so the CSV stays readable during training.
            new_file = not self.csv_path.exists()
            with self.csv_path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
        return True
