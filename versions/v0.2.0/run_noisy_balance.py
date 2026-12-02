# Run the saved balance policy with noisy sensors and variable floor friction.
import argparse
import csv
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import torch

from balance_observer import BalanceObserver
from noisy_env import RobustBalanceEnv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rl.settings import RUNS
from rl.watch import draw, load_trial, open_viewer


def episode(policy, env, observer, seed, args, viewer):
    # Independent streams keep the starting lean, floor and encoder errors separate.
    floor_rng, encoder_rng = (np.random.default_rng(s)
                              for s in np.random.SeedSequence([seed, 71]).spawn(2))
    friction = floor_rng.uniform(*args.friction)
    robot = env.unwrapped
    geom_ids = [robot.model.geom(n).id for n in ("floor", "wheel_geom", "second_wheel_geom")]
    robot.model.geom_friction[geom_ids, 0] = friction

    reading, _ = env.reset(seed=seed)
    observer.reset()
    command = 0.0
    total = 0.0
    next_frame = 0.0
    start = time.perf_counter()
    while True:
        reading[2:4] += encoder_rng.normal(0, args.encoder_sd, size=2)
        obs = reading if args.raw else observer.measure(reading, command)
        action, _ = policy.predict(obs, deterministic=True)
        command = float(np.clip(action[0], -1, 1))
        reading, reward, fell, ended, info = env.step(action)
        total += reward
        if viewer is not None:
            if not viewer.is_running():
                return None
            if info["sim_time"] >= next_frame or fell or ended:
                draw(viewer, robot.data, f"Noisy balance | seed {seed}",
                     f"Friction {friction:.2f} | gyro SD {args.rate_sd:g} deg/s",
                     robot.hold, "Close window to stop playback")
                next_frame += 1 / 60
                time.sleep(max(0, start + info["sim_time"] - time.perf_counter()))
        if fell or ended:
            return dict(seed=seed, friction=friction, pitch_sd_deg=args.pitch_sd,
                        rate_sd_deg_s=args.rate_sd, encoder_sd_rad_s=args.encoder_sd,
                        controller="raw" if args.raw else "observer", passed=int(info["is_success"]),
                        fell=int(fell), longest_hold_s=info["longest_hold_s"],
                        final_hold_s=robot.hold, duration_s=info["sim_time"], reward=total)


def plot_trials(rows, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([str(r["seed"]) for r in rows], [r["longest_hold_s"] for r in rows])
    ax.axhline(10, color="darkred", linestyle="--", label="10 s pass threshold")
    ax.set(xlabel="Episode seed", ylabel="Longest continuous hold (s)", ylim=(0, 20.5))
    ax.tick_params(axis="x", rotation=65)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "holds.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Run the saved balance policy with noisy sensors and variable floor friction.')
    parser.add_argument("--seed", type=int, default=6100)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--pitch-sd", type=float, default=0.1)
    parser.add_argument("--rate-sd", type=float, default=1.5)
    parser.add_argument("--encoder-sd", type=float, default=0.001)
    parser.add_argument("--friction", type=float, nargs=2, default=(0.6, 1.0),
                        metavar=("LOW", "HIGH"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--raw", action="store_true", help="Run the same readings without the observer")
    args = parser.parse_args()
    values = [args.pitch_sd, args.rate_sd, args.encoder_sd, *args.friction]
    if (not np.isfinite(values).all() or min(values) < 0 or args.seed < 0
            or args.episodes < 1 or args.friction[0] > args.friction[1]):
        parser.error("Check sensor levels, friction bounds, seed and episode count.")

    torch.set_num_threads(1)
    baseline = ROOT / "versions/v0.1.0"
    policy, base_env, _ = load_trial(baseline, baseline / "best_model.zip")
    env = RobustBalanceEnv(base_env, pitch_sd_deg=args.pitch_sd,
                           rate_sd_deg_s=args.rate_sd, rate_alpha=1.0)
    robot = env.unwrapped
    observer = BalanceObserver(robot.control_dt, args.pitch_sd, args.rate_sd, args.encoder_sd)
    original_friction = robot.model.geom_friction.copy()
    folder = RUNS / ("observer-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    folder.mkdir(parents=True)
    rows = []
    viewer = None
    try:
        if args.watch:
            viewer = open_viewer(robot.data)
        with (folder / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
            for seed in range(args.seed, args.seed + args.episodes):
                row = episode(policy, env, observer, seed, args, viewer)
                if row is None:
                    break
                if not rows:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(f"Seed {seed} | friction {row['friction']:.3f} | "
                      f"hold {row['longest_hold_s']:.2f} s | pass {row['passed']}", flush=True)
    finally:
        robot.model.geom_friction[:] = original_friction
        env.close()
        if viewer is not None:
            viewer.close()
    if rows:
        plot_trials(rows, folder)
        print(f"{sum(r['passed'] for r in rows)}/{len(rows)} passed | {folder}", flush=True)


if __name__ == "__main__":
    main()
