import argparse
import signal
import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure

# Find src from this file's location, so imports don't depend on the terminal folder.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rl.env import BalanceEnv
from rl.policy import EquilibriumPolicy
from rl.observation_options import TrainingOptions, SCALES, change_input_scales
from rl.progress import TrainingProgress
from rl.parallel import make_training_env
from rl.curriculum import CurriculumPolicy, BalanceCurriculum
from rl.stability import StableLearningRate
from rl.reward_curriculum import RewardCurriculum, RewardCurriculumSchedule
from rl.exploration import ScheduledExploration, PeriodicEvaluation, scheduled_std


def main():
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    # Read training settings from command-line options.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--render-training", action="store_true", help="Watch actual training episodes in MuJoCo")
    parser.add_argument("--n-envs", type=int, default=1, help="Simulation workers sharing one policy")
    parser.add_argument("--rollout-steps", type=int, default=2048, help="Steps collected per environment before an update")
    parser.add_argument("--log-window", type=int, default=20, help="Completed episodes in the rolling average")
    parser.add_argument("--resume-run", type=Path, help="Fine-tune an existing run into a NEW run folder")
    parser.add_argument("--learning-rate", type=float, help="Override the optimizer learning rate")
    parser.add_argument("--log-std", type=float, help="Set the initial log standard deviation of actions")
    parser.add_argument("--center-policy", action="store_true", help="Require zero mean torque at the stationary balance state")
    parser.add_argument("--normalize-observations", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--reward-mode", choices=("base", "damped"))
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--from-scratch", action="store_true", help="Reject loading any parent model")
    parser.add_argument("--noise-start", type=float)
    parser.add_argument("--noise-end", type=float)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--linear-actor", action="store_true", help="Learn a linear action mean with a nonlinear critic")
    parser.add_argument("--balance-curriculum", action="store_true", help="Learn balance before gradually enforcing zero resting torque")
    parser.add_argument("--noise-aware-lr", action="store_true")
    parser.add_argument("--target-kl", type=float)
    parser.add_argument("--reward-warmup", action="store_true", help="Start with broad motion scales before the stationary task")
    parser.add_argument("--learn-early-noise", action="store_true", help="Let PPO learn action noise during reward warmup, then decay it")
    parser.add_argument("--actor-output-gain", type=float, default=0.01, help="Scale the fresh actor output weights")
    args = parser.parse_args()
    if args.n_envs < 1 or args.rollout_steps < 1:
        parser.error("Environment count and rollout steps must be positive")
    if args.n_envs * args.rollout_steps < 64 or (args.n_envs * args.rollout_steps) % 64:
        parser.error("Combined rollout must be a positive multiple of the 64-sample minibatch")
    if args.resume_run and (args.n_envs != 1 or args.rollout_steps != 2048):
        parser.error("Parallel and rollout comparisons must start from fresh weights")
    if not 0 < args.actor_output_gain <= 0.1 or (args.resume_run and args.actor_output_gain != 0.01):
        parser.error("Actor output gain must be in (0,0.1] and is only changed for fresh models")
    if args.learn_early_noise and not args.reward_warmup:
        parser.error("--learn-early-noise requires --reward-warmup")
    if args.reward_warmup and (not args.balance_curriculum or args.noise_start is None or args.resume_run):
        parser.error("--reward-warmup needs a fresh balance curriculum with a noise schedule")
    if args.noise_aware_lr and args.noise_start is None:
        parser.error("--noise-aware-lr requires a noise schedule")
    if args.target_kl is not None and not 0 < args.target_kl <= 1:
        parser.error("--target-kl must be positive and at most 1")
    if args.balance_curriculum and (args.resume_run or args.linear_actor):
        parser.error("The balance curriculum is a fresh MLP experiment")
    if args.linear_actor and args.resume_run:
        parser.error("--linear-actor is a fresh architecture experiment; do not load a parent")
    if args.from_scratch and args.resume_run:
        parser.error("--from-scratch cannot load a parent model")
    if (args.noise_start is None) != (args.noise_end is None):
        parser.error("Set both --noise-start and --noise-end")
    if args.noise_start is not None:
        try:
            scheduled_std(0, args.steps, args.noise_start, args.noise_end)
        except ValueError as error:
            parser.error(str(error))
    if args.eval_every < 0:
        parser.error("--eval-every must be nonnegative")
    if args.learning_rate is not None and not 0 < args.learning_rate <= 1:
        parser.error("--learning-rate must be between 0 and 1")
    if args.log_std is not None and not -12 <= args.log_std <= 0:
        parser.error("--log-std must be between -12 and 0")
    if args.log_window < 1:
        parser.error("--log-window must be positive")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")

    parent_steps = 0
    if args.resume_run:
        parent = args.resume_run.resolve()
        if not (parent / "final_model.zip").is_file():
            parser.error("--resume-run must contain final_model.zip")
        parent_settings = json.loads((parent / "settings.json").read_text(encoding="utf-8"))
        parent_steps = parent_settings.get("cumulative_training_steps", parent_settings["actual_steps"])
        # Reward changes are intentional during tuning; physics and observations must match.
        for source in (ROOT / "src/rl/env.py", ROOT / "src/environments/balance_env.py",
                       ROOT / "models/reference_robot.xml"):
            saved = parent / "source_snapshot" / source.name
            if not saved.exists() or saved.read_bytes() != source.read_bytes():
                parser.error(f"Parent environment differs: {source.name}")

    # Each run gets its own folder. Earlier models and logs are kept.
    run_dir = ROOT / "runs" / "balance_ppo" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run_dir.mkdir(parents=True, exist_ok=False)

    # One action lasts two 2 ms physics steps: a 4 ms control interval (250 Hz).

    frame_skip = 2
    episode_seconds = 20.0
    torch.set_num_threads(1)  # A small network doesn't need lots of CPU threads.
    inherited = parent_settings if args.resume_run else {}
    normalize = args.normalize_observations if args.normalize_observations is not None else inherited.get("normalize_observations", False)
    reward_mode = args.reward_mode or inherited.get("reward_mode", "base")
    env = make_training_env(
        run_dir, n_envs=args.n_envs, frame_skip=frame_skip,
        episode_seconds=episode_seconds, normalize=normalize,
        reward_mode=reward_mode, reward_warmup=args.reward_warmup,
        render_training=args.render_training,
    )

    # PPO collects a batch of experience, then updates the policy from that batch.

    ppo_settings = {
        "learning_rate": 3e-4,
        "n_steps": args.rollout_steps,  # Steps per environment before each update.
        "batch_size": 64,      # Samples used in each small training batch.
        "n_epochs": 10,        # Passes through the collected experience.
        "gamma": 0.998,        # Keep future rewards relevant at a 4 ms interval.
        "gae_lambda": 0.95,
        "clip_range": 0.2,     # Limit how much PPO changes its policy at once.
        "policy_kwargs": {
            "net_arch": {"pi": [] if args.linear_actor else [64, 64], "vf": [64, 64]},
            "log_std_init": -3.0,  # Start with modest random action variation.
        },
    }

    if args.learning_rate is not None:
        ppo_settings["learning_rate"] = args.learning_rate
    if args.log_std is not None:
        ppo_settings["policy_kwargs"]["log_std_init"] = args.log_std

    if args.target_kl is not None:
        ppo_settings["target_kl"] = args.target_kl
    if args.noise_start is not None:
        ppo_settings["policy_kwargs"]["log_std_init"] = float(np.log(args.noise_start))

    # Save settings and source files with the model.

    settings = {
        "requested_steps": args.steps,
        "n_envs": args.n_envs,
        "rollout_steps_per_env": args.rollout_steps,
        "rollout_samples": args.n_envs * args.rollout_steps,
        "vector_backend": "subprocess" if args.n_envs > 1 else "dummy",
        "early_stopping": False,
        "render_training": args.render_training,
        "reward_warmup": args.reward_warmup,
        "actor_output_gain": args.actor_output_gain,
        "learn_early_noise": args.learn_early_noise,
        "reward_warmup_ramp": ([0.4,0.6] if args.learn_early_noise else [0.6,0.8]) if args.reward_warmup else None,
        "actor_architecture": "curriculum_mlp" if args.balance_curriculum else ("linear" if args.linear_actor else "mlp64x64"),
        "balance_curriculum": args.balance_curriculum,
        "rest_constraint_ramp": ([0.6, 0.8] if args.reward_warmup and not args.learn_early_noise else [0.4, 0.6]) if args.balance_curriculum else None,
        "learning_rate_floor": 0.000001 if args.balance_curriculum else None,
        "noise_aware_lr": (args.noise_aware_lr or args.reward_warmup) and not args.learn_early_noise,
        "late_target_kl": 0.02 if args.learn_early_noise else None,
        "target_kl": args.target_kl,
        "training_mode": "from_scratch" if args.resume_run is None else "fine_tuning",
        "exploration_schedule": None if args.noise_start is None else dict(start=args.noise_start, end=args.noise_end, decay_fraction=0.9 if args.reward_warmup and not args.learn_early_noise else 0.8, warmup_piecewise=args.reward_warmup, learned_until_fraction=0.4 if args.learn_early_noise else None),
        "eval_every_steps": args.eval_every,
        "log_window_episodes": args.log_window,
        "seed": args.seed,
        "training_options": True,
        "normalize_observations": normalize,
        "observation_scales": (SCALES if normalize else np.ones(6)).tolist(),
        "reward_mode": reward_mode,
        "reset_optimizer": args.reset_optimizer,
        "frame_skip": frame_skip,
        "control_dt_seconds": env.get_attr("control_dt")[0],
        "episode_seconds": episode_seconds,
        "ppo": ppo_settings,
        "parent_run": str(parent) if args.resume_run else None,
        "parent_training_steps": parent_steps,
        "learning_rate_override": args.learning_rate,
        "log_std_override": args.log_std,
        "center_policy": args.center_policy or (args.resume_run is not None and parent_settings.get("center_policy", False)),
        "parent_model_sha256": hashlib.sha256((parent / "final_model.zip").read_bytes()).hexdigest() if args.resume_run else None,
    }
    (run_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    snapshot = run_dir / "source_snapshot"
    snapshot.mkdir()
    for source in (
        Path(__file__),
        ROOT / "src/rl/env.py",
        ROOT / "src/rl/progress.py",
        ROOT / "src/rl/parallel.py",
        ROOT / "src/rl/watch.py",
        ROOT / "src/rl/exploration.py",
        ROOT / "src/rl/curriculum.py",
        ROOT / "src/rl/stability.py",
        ROOT / "src/rl/reward_curriculum.py",
        ROOT / "src/rl/policy.py",
        ROOT / "src/rl/observation_options.py",
        ROOT / "src/environments/balance_env.py",
        ROOT / "src/rl/reward.py",
        ROOT / "models/reference_robot.xml",
    ):
        shutil.copy2(source, snapshot / source.name)

    # Map six observations to one shared wheel-torque action.
    # Apply PPO torque directly to both motors.
    if args.resume_run:
        # Keep the learned policy and optimizer. Count the new decisions separately.
        overrides = {"learning_rate": args.learning_rate} if args.learning_rate is not None else {}
        if args.center_policy:
            overrides["custom_objects"] = {"policy_class": EquilibriumPolicy}
        agent = PPO.load(str(parent / "final_model.zip"), env=env, device="cpu", seed=args.seed, **overrides)
        if args.log_std is not None:
            # Smaller action noise lets us tune a balanced policy without large kicks.
            with torch.no_grad():
                agent.policy.log_std.fill_(args.log_std)
    else:
        agent = PPO(CurriculumPolicy if args.balance_curriculum else (EquilibriumPolicy if args.center_policy else "MlpPolicy"), env, seed=args.seed, device="cpu", verbose=1, **ppo_settings)
    if not args.resume_run and args.actor_output_gain != 0.01:
        with torch.no_grad():
            agent.policy.action_net.weight.mul_(args.actor_output_gain / 0.01)
    if args.resume_run:
        old_scales = np.array(inherited.get("observation_scales", np.ones(6)))
        new_scales = SCALES if normalize else np.ones(6)
        if not np.array_equal(old_scales, new_scales):
            change_input_scales(agent.policy, old_scales, new_scales)
        if args.reset_optimizer or not np.array_equal(old_scales, new_scales):
            # Old Adam moments use the old parameter units.
            agent.policy.optimizer = agent.policy.optimizer_class(
                agent.policy.parameters(), lr=float(agent.learning_rate), **agent.policy.optimizer_kwargs)
            settings["reset_optimizer"] = True

    # Record the settings actually loaded, including any inherited parent settings.
    if args.resume_run is None:
        agent.save(str(run_dir / "initial_model"))
        weights = b"".join(value.detach().cpu().numpy().tobytes() for value in agent.policy.state_dict().values())
        settings["initial_policy_weights_sha256"] = hashlib.sha256(weights).hexdigest()
    settings["effective_learning_rate"] = float(agent.learning_rate)
    settings["effective_initial_std"] = float(agent.policy.log_std.exp().detach().cpu().mean())
    settings["effective_rollout_steps"] = agent.n_steps
    settings["effective_batch_size"] = agent.batch_size
    settings["effective_n_envs"] = agent.n_envs
    settings["effective_rollout_samples"] = agent.n_steps * agent.n_envs
    (run_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    agent.set_logger(configure(str(run_dir), ["stdout", "csv"]))

    # Checkpoints keep intermediate policies. The final policy isn't always the best.
    checkpoints = CheckpointCallback(
        save_freq=max(1, (25_000 + args.n_envs - 1) // args.n_envs),
        save_path=str(run_dir / "checkpoints"),
        name_prefix="balance_ppo",
    )
    progress = TrainingProgress(run_dir / "live_progress.csv", window=args.log_window)
    callbacks = [checkpoints]
    if args.noise_start is not None and not args.reward_warmup:
        callbacks.append(ScheduledExploration(run_dir / "exploration.csv", args.steps, args.noise_start, args.noise_end))
    if args.balance_curriculum and not args.reward_warmup:
        callbacks.append(BalanceCurriculum(args.steps, float(agent.learning_rate)))
    if args.noise_aware_lr and not args.reward_warmup:
        callbacks.append(StableLearningRate(float(agent.learning_rate), args.noise_start, args.noise_end, args.balance_curriculum))
    if args.reward_warmup:
        callbacks.append(RewardCurriculumSchedule(run_dir/"exploration.csv",args.steps,float(agent.learning_rate),args.noise_start,args.noise_end,args.learn_early_noise))
    callbacks.append(progress)
    if args.render_training:
        from rl.watch import TrainingViewer
        callbacks.append(TrainingViewer())
    if args.eval_every:
        evaluation_env = TrainingOptions(BalanceEnv(frame_skip=frame_skip, episode_seconds=episode_seconds),
                                         normalize=normalize, reward_mode=reward_mode)
        callbacks.append(PeriodicEvaluation(evaluation_env, run_dir, every=args.eval_every))
    print(f"Run folder: {run_dir}", flush=True)
    print("Training mode:", settings["training_mode"], flush=True)
    print(f"Shared policy: {agent.n_envs} environments x {agent.n_steps} steps = "
          f"{agent.n_envs * agent.n_steps:,} experiences per rollout.", flush=True)
    print(f"Live averages use up to {args.log_window} completed training episodes (with exploration).", flush=True)
    print("Live viewer enabled." if args.render_training else "Training without a viewer.", flush=True)
    print("Press Ctrl+C to stop and save.", flush=True)
    try:
        # One training step is one policy decision, not one MuJoCo physics step.
        # PPO finishes whole rollouts, so the actual count can exceed --steps slightly.
        agent.learn(total_timesteps=args.steps, callback=callbacks)
    except KeyboardInterrupt:
        print("Stopped early. Saving the current policy.", flush=True)
    finally:
        agent.save(str(run_dir / "final_model"))
        settings["actual_steps"] = agent.num_timesteps
        settings["cumulative_training_steps"] = parent_steps + agent.num_timesteps
        (run_dir / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        env.close()
    print(f"Saved model: {run_dir / 'final_model.zip'}", flush=True)



if __name__ == "__main__":
    main()
