# Impact Balance

A two-wheel MuJoCo robot learns to catch a small initial lean and come to rest. PPO controls torque directly. A separate PD reference controller provides a conventional baseline. The ball-strike scene is a repeatable disturbance fixture for later recovery experiments.

## Run in VS Code

Install the packages in `requirements.txt` and select that Python interpreter. Open these files under `src/rl` and use **Run Python File**.

| File | Use |
|---|---|
| settings.py | Choose training seed, reward, episode target and saved run directory |
| train.py | Train from random weights and save the policy |
| evaluate.py | Test the selected policy and plot angle, angular speed, wheel speed, travel speed and torque |
| watch.py | Open the trained policy in MuJoCo |

Evaluation and playback use the latest finished run by default. Set `PLAYBACK_RUN` in settings to select another folder. In playback, R replays a start, N changes the start, B switches between loaded runs C cycles through saved policies (including the best checkpoint), and P pauses. Set `LIVE_VIEW = True` to watch training.

## Experiment

The robot weighs 0.302 kg and balances at about -2.862 degrees because its center of mass lies slightly ahead of the axle. Mass properties are adapted from [Balancio-Kit](https://github.com/udesa-linar/balancio-kit). Geometry, friction and torque limits are simulation assumptions.

Each action applies up to 0.20 N m to both wheels for 4 ms. On each reset the robot starts within 3 degrees of its balance angle. A pass requires a continuous 10-second grounded hold during a 20-second episode, with tilt error within 1 degree, both wheel speeds below 0.05 rad/s and chassis speed below 0.005 m/s. Chassis-floor contact ends the episode.

The current experiment uses four environments, 512 decisions per worker per rollout, and training seed 1. The reward encourages small pitch error and low wheel and chassis speeds. Damped mode also penalizes rapid tipping throughout the curriculum. Training completes the curriculum and continues with the final settings until at least 1,000 training episodes finish. Early falls count as completed episodes.

## Noise-free balance results

Open the [v0.1.0 package](versions/v0.1.0/README.md) to run the saved baseline.

Three PPO policies trained from scratch. Each saved checkpoint passed all 20 evaluation starts (2000–2019) with exploration off. A pass required 10 continuous seconds of stationary balance and survival through the 20-second trial.

| Training seed | Selected checkpoint | Passed | Falls |
|---|---:|---:|---:|
| 1 | 550,000 steps | 20/20 | 0 |
| 2 | 400,000 steps | 20/20 | 0 |
| 3 | 250,000 steps | 20/20 | 0 |

Seed 3 stopped training early, so these results compare the saved policies. In a separate three-minute trial from start 2000, seed 3 stayed upright for 180 seconds and held still for 175.99 consecutive seconds.

## Source layout

- `src/rl/env.py` and `reward.py` define the task and base scoring. `observation_options.py` applies the pitch-rate penalty.
- `src/rl/training/` handles simulation workers, curriculum schedules, evaluation callbacks and progress logging.
- Policy definitions retain their original import paths for saved-model playback.
- `models/` holds the robot and ball-strike scenes. `scripts/checks/` holds the conventional baseline and impact-repeatability checks.
- `scripts/compare_motion.py` plots saved policies on the same starting condition.
- `tests/` checks simulation, reward, training and playback behavior. Run `python -m unittest discover -s tests` from the repository root.

Run folders contain weights, settings, training measurements and evaluation traces. The default output directory is a sibling archive configured in settings.

## Noisy balance

Open the [v0.2.0 package](versions/v0.2.0/README.md) to watch the saved policy balance with noisy pitch, gyro and wheel readings under varied tire-floor friction.

## Projectile recovery and straight-line driving

Use the [v3 playground](versions/v0.3.0/README.md) for keyboard driving, recovery training and replay of saved strikes.
