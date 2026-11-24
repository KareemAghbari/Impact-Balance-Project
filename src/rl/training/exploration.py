import csv
import json

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class PeriodicEvaluation(BaseCallback):
    def __init__(self, env, run_dir, every=50000, episodes=10):
        super().__init__()
        self.env, self.run_dir, self.every, self.episodes = env, run_dir, every, episodes
        self.next_step = every
        self.best = None

    def _on_step(self):
        if self.num_timesteps < self.next_step:
            return True
        self.next_step += self.every
        results = []
        for seed in range(1000, 1000 + self.episodes):
            observation, _ = self.env.reset(seed=seed)
            total_reward = 0.0
            while True:
                action, _ = self.model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = self.env.step(action)
                total_reward += reward
                if terminated or truncated:
                    break
            results.append((bool(info["is_success"]), bool(terminated),
                            float(info["longest_hold_s"]), total_reward))
        values = np.asarray(results, dtype=float).mean(axis=0)
        row = dict(training_steps=self.num_timesteps, success_rate=values[0],
                   fall_rate=values[1], mean_hold_s=values[2], mean_reward=values[3])
        path = self.run_dir / "periodic_evaluation.csv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
        print(f"EVAL {self.num_timesteps:,} steps | success {values[0]:.0%} | "
              f"falls {values[1]:.0%} | mean hold {values[2]:.3f}s | reward {values[3]:.3f}", flush=True)
        # Favor stationary success, then survival and longer holds, before reward.
        score = (values[0], -values[1], values[2], values[3])
        if self.best is None or score > self.best:
            self.best = score
            self.model.save(self.run_dir / "best_model")
            (self.run_dir / "best_evaluation.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        return True

    def _on_training_end(self):
        self.env.close()
