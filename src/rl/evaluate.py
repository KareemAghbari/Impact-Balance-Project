import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rl.watch import load_policy
from rl.settings import selected_run
from rl.env import BalanceEnv
from rl.observation_options import TrainingOptions
from environments.balance_env import read_observation


# Use the same hold measurements as training.
EvaluationEnv = BalanceEnv


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Folder printed by train.py")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--model", choices=("final", "best"), default="final")
    parser.add_argument("--summary-only", action="store_true", help="Save metrics without full traces or per-trial plots")
    args = parser.parse_args()
    args.run = args.run or selected_run()
    if args.episodes < 1 or not 0 <= args.seed <= 2**32 - args.episodes:
        parser.error("Use positive episodes and valid nonnegative 32-bit seeds")
    settings = json.loads((args.run / "settings.json").read_text(encoding="utf-8"))

    # Check that model and environment sources match.
    snapshot = args.run / "source_snapshot"
    for current, old_name in (
        (ROOT / "src/rl/env.py", "gym_balance_env.py"),
        (ROOT / "src/rl/reward.py", "standing_reward.py"),
        (ROOT / "src/environments/balance_env.py", "balance_env.py"),
        (ROOT / "models/reference_robot.xml", "reference_robot.xml"),
    ):
        saved = snapshot / current.name
        if not saved.exists():
            saved = snapshot / old_name
        if not saved.exists() or saved.read_bytes() != current.read_bytes():
            parser.error(f"Environment snapshot differs: {current.name}. Use matching training code.")

    if settings.get("center_policy"):
        policy_source = ROOT / "src/rl/policy.py"
        if (snapshot / "policy.py").read_bytes() != policy_source.read_bytes():
            parser.error("Policy source differs from training snapshot")

    if settings.get("balance_curriculum") and (snapshot / "curriculum.py").read_bytes() != (ROOT / "src/rl/curriculum.py").read_bytes():
        parser.error("Curriculum policy source differs from training snapshot")

    if settings.get("training_options"):
        if (snapshot / "observation_options.py").read_bytes() != (ROOT / "src/rl/observation_options.py").read_bytes():
            parser.error("Observation/reward wrapper differs from training snapshot")

    agent = load_policy(args.run / f"{args.model}_model.zip")
    env = EvaluationEnv(frame_skip=settings["frame_skip"], episode_seconds=settings["episode_seconds"])
    if settings.get("training_options"):
        env = TrainingOptions(env, normalize=settings.get("normalize_observations", False),
                              reward_mode=settings.get("reward_mode", "base"))
    output = args.run / "evaluation" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    (output / "evaluation_settings.json").write_text(json.dumps(dict(model=args.model, seed=args.seed, episodes=args.episodes, summary_only=args.summary_only), indent=2), encoding="utf-8")
    summaries, traces = [], []
    try:
        for seed in range(args.seed, args.seed + args.episodes):
            observation, _ = env.reset(seed=seed)
            total_reward = 0.0
            settling_entry = None
            wheel_travel = 0.0
            previous_angles = env.unwrapped.data.qpos[-2:].copy()
            while True:
                # Evaluation uses the policy's chosen action without exploration noise.
                action, _ = agent.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                raw = read_observation(env.unwrapped.data)
                angles = env.unwrapped.data.qpos[-2:].copy()
                wheel_travel += 0.0325 * float(np.abs(angles - previous_angles).mean())
                previous_angles = angles
                if settling_entry is None and env.unwrapped.hold >= 10 - 1e-9:
                    settling_entry = info["sim_time"] - env.unwrapped.hold
                if not args.summary_only:
                    traces.append(dict(seed=seed, time_s=info["sim_time"],
                    pitch_error_deg=float(np.rad2deg(raw[0])),
                    angular_y_deg_s=float(np.rad2deg(raw[1])),
                    left_rad_s=float(raw[2]), right_rad_s=float(raw[3]),
                    speed_m_s=float(np.linalg.norm(raw[4:6])), torque_nm=info["torque_nm"]))
                if terminated or truncated:
                    break
            success = env.unwrapped.longest_hold >= 10 - 1e-9 and not terminated
            summaries.append(dict(seed=seed, reward=total_reward, fell=terminated,
                duration_s=info["sim_time"], longest_hold_s=env.unwrapped.longest_hold, success=success,
                settling_entry_s=settling_entry, wheel_travel_m=wheel_travel,
                peak_pitch_error_deg=info["peak_pitch_error_deg"],
                rms_pitch_error_deg=info["rms_pitch_error_deg"],
                mean_chassis_speed_m_s=info["mean_chassis_speed_m_s"]))
            print(f"Seed {seed} | hold {env.unwrapped.longest_hold:.3f} s | success {success}")
    finally:
        env.close()
    write_csv(output / "summary.csv", summaries)
    if args.summary_only:
        print(f"Success: {sum(r['success'] for r in summaries)}/{len(summaries)} | Results: {output}")
        return
    write_csv(output / "traces.csv", traces)

    # Plot the first trial. The CSV retains every trial for later comparisons.
    first = [r for r in traces if r["seed"] == args.seed]
    fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
    for axis, keys, label in zip(axes,
        [("pitch_error_deg",), ("left_rad_s", "right_rad_s"), ("speed_m_s",), ("torque_nm",), ("angular_y_deg_s",)],
        ["Pitch error (deg)", "Wheel speeds (rad/s)", "Chassis speed (m/s)", "Torque per wheel (Nm)", "Angular Y (deg/s)"]):
        for key in keys:
            axis.plot([r["time_s"] for r in first], [r[key] for r in first], label=key)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.legend()
    for axis, limits in ((axes[0], [-1, 1]), (axes[1], [-0.05, 0.05]), (axes[2], [0.005])):
        for limit in limits:
            axis.axhline(limit, color="gray", linestyle="--")
    axes[-1].set_xlabel("Simulation time (s)")
    fig.tight_layout()
    fig.savefig(output / "first_trial.png", dpi=150)
    plt.close(fig)
    print(f"Success: {sum(r['success'] for r in summaries)}/{len(summaries)} | Results: {output}")


if __name__ == "__main__":
    main()
