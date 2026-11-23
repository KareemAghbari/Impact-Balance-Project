# Impact Balance

Impact Balance is a 3D MuJoCo project that tests how a two-wheel robot recovers from ball strikes. The experiment compares a conventional feedback controller, a balance-only reinforcement learning policy, and a policy trained with impacts.

## Run locally

Open PowerShell in the repository with Python installed.

```powershell
$impactEnv = Join-Path $env:LOCALAPPDATA 'Impact-Balance\venv'
py -m venv $impactEnv
$impactPython = Join-Path $impactEnv 'Scripts\python.exe'
& $impactPython -m pip install -r requirements.txt
```

Verify two repeatable strikes, then open the same scene in the viewer. Press **T** to replay.

```powershell
& $impactPython .\scripts\checks\check_ball_strike.py
& $impactPython .\scripts\view_scene.py .\models\ball_strike.xml
```

## Project layout

| Location | Contents |
|---|---|
| [models/](models/) | MuJoCo XML scenes |
| [src/controllers/](src/controllers/) | PD controller |
| [src/environments/](src/environments/) | Shared MuJoCo simulation helpers |
| [src/rl/](src/rl/) | Active PPO environment, reward, training, evaluation |
| [scripts/checks/](scripts/checks/) | Runnable experiments and diagnostic comparisons |
| [scripts/](scripts/) | Viewer and reference demo |
| [tests/](tests/) | Automated regression checks |
| [examples/](examples/) | Hands-on physics exercises |

## Reference robot baseline

Run the provisional small-robot PD baseline from the repository root:

```powershell
& $impactPython .\scripts\checks\check_reference_balance.py
```

The model uses 0.244 kg excluding wheels and 0.029 kg per wheel. Body center of mass is (0.00155, 0, 0.031) m relative to the axle frame. The controller therefore targets approximately -2.862° rather than vertical. Five trials at -3°, -2°, 0°, +2°, and +3° remained off the floor for 20 seconds. The printed output includes final angle error, chassis displacement, and wheel travel.

Mass properties are adapted from [Balancio-Kit v0.7](https://github.com/udesa-linar/balancio-kit/blob/main/README_EN.md). The 65 mm wheel diameter follows its older [simulation geometry](https://github.com/udesa-linar/balancio-kit/blob/main/simulation/urdf/balancio_v3.urdf). Chassis geometry, wheel spacing, friction, torque limits, and axis mapping are provisional. This is an approximate simulation reference awaiting hardware calibration.

## Environment checks

Run commands from the repository root.

```powershell
& $impactPython .\src\rl\env.py
& $impactPython .\scripts\checks\check_gym_pd.py
& $impactPython -m unittest discover -s tests
```

New robot XML belongs in models, controllers in src/controllers, and PPO task logic in src/rl. Add runnable experiments in scripts/checks and repeatable assertions in tests. Git commits and tags track versions of these files.

## PPO stationary balance

All active PPO files are together in `src/rl/`:

| File | Purpose |
|---|---|
| env.py | Gymnasium environment, observations and torque actions |
| reward.py | Initial angle and stillness reward |
| train.py | PPO training, checkpoints, settings and source snapshots |
| evaluate.py | Deterministic evaluation, CSV measurements and first-trial graphs |

With the project virtual environment active, run from the repository root:

```powershell
python .\src\rl\train.py --steps 200000 --seed 1
python .\src\rl\evaluate.py --run "runs\balance_ppo\YOUR-RUN-FOLDER" --episodes 10
```

Train first, then use the run folder printed by the trainer. Runs stay local under
`runs/balance_ppo/`. Training uses a provisional 4 ms control interval and direct
torque control. PPO finishes whole rollouts, so the step count may exceed the request.
Ctrl+C saves the current policy. Reward weights and PPO settings still need tuning.

Evaluation loads the run's settings and requires matching environment/model sources.
It writes `summary.csv`, `traces.csv`, and `first_trial.png` under the run's evaluation
folder. Evaluation seeds start at 1000 and are development seeds, not the final benchmark.
Success requires a continuous 10-second hold within 1 degree of the calibrated pose,
each wheel below 0.05 rad/s, horizontal chassis speed below 0.005 m/s, both wheels on
the floor, and no chassis-floor contact. Hold is measured at every physics step.
Returning to the starting position is not required. Training reward alone does not
prove success.

The old configurable training draft has been removed. The existing PD controller
and completed diagnostic checks remain. PID comparison and projectiles will be added
to this active pipeline in later work. Private reports remain outside Git tracking.

### Live training progress

The trainer prints a summary after each completed episode, with averages over the
last 20 completed episodes. Change the window with `--log-window 50`.
Before 20 episodes finish, the average uses only the available completed episodes.
It reports reward, simulated episode duration, falls, 10-second-hold success,
mean/best longest hold, RMS pitch error, mean chassis/wheel speed, and the fraction
of simulated time at the torque limit. Metrics also go to `live_progress.csv`;
per-episode raw measurements go to `episodes.monitor.csv`. SB3's optimizer tables
and `progress.csv` still update per rollout and use their own reward averaging.
These live measurements include exploration during training. Use evaluate.py for
separate deterministic held-out evaluation. The reward and physics are unchanged.

Fine-tuning: pass `--resume-run "runs/balance_ppo/PARENT"` to train.py. It creates a new run, retains the parent policy/optimizer, and records parent plus cumulative training steps. Reward changes are allowed, but physics and observation sources must match. This is additional training, not a budget-matched from-scratch comparison. Trial 2 motion scales are 0.10 rad/s for wheels and 0.010 m/s for chassis speed.

### Plain-environment optimization

`src/rl/policy.py` adds an optional equilibrium constraint: the actor's mean action
at zero observations is zero. It subtracts the network's resting output from its
current output. PPO still learns the feedback; there is no PD/PID controller inside.
This uses knowledge of the calibrated rest state and must be reported when comparing
architectures. Exploration can still produce nonzero actions during training.

Use `--center-policy` to select it. Fine-tuning also accepts `--learning-rate` and
`--log-std`; lower values allow smaller changes and smaller random motor kicks.
Every fine-tuning run preserves its parent and records cumulative training steps.
See `results/plain_optimization/` for the trial comparison and plots.
Regenerate them with `python .\src\rl\report.py`.

To watch the current optimization output without giving control of your screen:
`Get-Content .\runs\optimization-live.log -Wait -Tail 30`.
Ctrl+C stops the log viewer only. Training processes are separate.

Optional learning experiments: `--normalize-observations` scales the six existing
inputs with fixed physical scales; `--reward-mode damped` adds a bounded pitch-rate
penalty. Success is always measured from the raw state. Scaling a saved policy
converts its first-layer weights to preserve its initial actor/critic functions;
optimizer moments then reset. `--reset-optimizer` makes raw-input controls comparable.
`src/rl/run_study.py` reproduces the matched three-variant fine-tuning study from
the saved plain reference. It requires that local parent model. Evaluation now
also records settling entry time, wheel travel and angle/speed measurements.

Current faster-settling plain policy: see `results/current_plain_policy.json` and
`results/settling_study/20261113-160228/README.md`. It uses saved observation scaling
and the base reward; evaluate.py loads these options automatically. The earlier
reference is preserved for its slightly lower wheel travel. No extra observations
were added without evidence that the existing state was missing needed information.

## Main milestone: learning from scratch

The main PPO experiment starts with random actor and critic weights. Warm-start
studies above are development evidence and do not complete that goal.

```powershell
python .\src\rl\train.py --from-scratch --steps 500000 --seed 11 --normalize-observations --center-policy --reward-mode base --learning-rate 0.00003 --noise-start 0.01 --noise-end 0.0005 --eval-every 50000
python .\src\rl\fresh_report.py
```

No parent policy is loaded. The initial policy and weight hash are saved for audit.
The centered architecture remains an explicit zero-at-rest prior, not a pretrained
controller. Scheduled action standard deviation reaches a small positive floor at
80% of the requested budget; it changes between rollouts and stays fixed through
their PPO updates. In this mode noise is scheduled rather than learned. This is
not epsilon-greedy exploration and PPO clip_range is not an exploration parameter.

Periodic deterministic development evaluations save periodic_evaluation.csv and
best_model.zip. Best selection prioritizes stationary success and survival over
reward. Select it for final evaluation with evaluate.py --model best; final_model.zip
is also preserved. Exploration history is in exploration.csv and live episode
updates show action_std. Fresh plots stay separate from fine-tuning plots.

Seed 11 is the initial protocol test. Repeat the unchanged protocol with independent
training seeds 22 and 33 if it learns. Report failed runs too. Fresh validation starts
must be reserved until checkpoint selection; never treat evaluation-start seeds as
independent training seeds. Model and raw run artifacts remain local.

The fixed seed-11 centered MLP exploration-decay experiment did not pass stationary
acceptance within 501760 decisions. Keep failed outcomes in the comparison.
A separately labeled fresh curriculum experiment is available with:

```powershell
python .\src\rl\train.py --from-scratch --steps 500000 --seed 1 --balance-curriculum --reward-mode base --learning-rate 0.0003 --noise-start 0.05 --noise-end 0.0005 --eval-every 50000
```

It uses raw observations. The resting constraint ramps from off to full strength
between 40% and 60% of training; the learning rate decreases to 1e-6 over that
interval. This is a continuous random-weight curriculum, not a loaded parent model.
fresh_report.py plots these schedules as well as reward, exploration and success.

For a continuous from-scratch reward curriculum with standard learned early
exploration followed by late decay, use:

```powershell
python .\src\rl\train.py --from-scratch --steps 500000 --seed 1 --balance-curriculum --reward-warmup --learn-early-noise --reward-mode base --learning-rate 0.0003 --noise-start 0.049787068367863944 --noise-end 0.0005 --eval-every 50000
```

PPO learns variance during the first 40% of this run, so noise need not decrease
monotonically at the start. It then decays from the learned value to the floor by
80%. Reward and resting constraint tighten over 40%-60%, and the learning rate
falls to 1e-6. This differs from forcing decreasing noise from the first rollout.
No parent model is loaded in either case. Several early-decay protocols failed
stationary acceptance; keep these outcomes in results/from_scratch instead of
substituting the earlier successful warm-start results.

### Bounded overnight study

`src/rl/overnight.py` runs fresh PPO experiments until the configured deadline,
keeps failed trials, compares independent training seeds, and evaluates a frozen
candidate on unseen starts. It writes public technical results under
`results/overnight-2026-11-13` and a private report at
`docs/overnight-report-2026-11-14.md`. Robot physics and acceptance conditions stay
fixed. The personal `watch_runs.py` remains local and ignored.

Progress appears in `runs/optimization-live.log`. Creating the empty file
`runs/overnight-2026-11-13/STOP` stops the study and its own training workers.
The runner temporarily prevents idle sleep while active; shutdown or manual
sleep still interrupts it. Thirty automated checks passed before launch.

### Parallel collection experiment - 2026-11-22

The trainer now accepts `--n-envs` (default 1) and `--rollout-steps`
(default 2048 per environment). Multiple environments use separate CPU processes
and feed one shared policy. Each worker has its own simulation state, reset seed
and episode log. Live progress combines completed episodes across workers.

For the first four-worker development run, use training seed 33:

```powershell
python .\src\rl\train.py --from-scratch --n-envs 4 --rollout-steps 2048 --steps 491520 --seed 33 --balance-curriculum --reward-warmup --reward-mode base --learning-rate 0.0003 --noise-start 0.05 --noise-end 0.0005 --eval-every 50000 --target-kl 0.02
```

This collects 8192 experiences per rollout. The budget is combined across workers,
not per worker, and ends after 60 rollouts. A new single-environment control with
`--n-envs 1` and otherwise identical options uses the same 491520 experiences
in 240 rollouts. Historical 501760-step results provide context, not an exactly
matched control. Repeat both configurations with seeds 1, 22 and 33 before drawing
conclusions about reliability. Keep final and best development checkpoints separate;
evaluate both consistently and reserve unused starting seeds for final validation.

Reward, physics, network size, minibatch size, training epochs and update clipping
are unchanged. Early stopping is disabled for this comparison. Changing environment
count also changes rollout size and update frequency; this tests that combined setup,
not the isolated effect of multiprocessing. Keep rollout-steps at 512 with four
workers in a later experiment to isolate collection at the old 2048-sample size.

Settings record worker count, backend, samples per rollout and effective values.
Checkpoints count combined experiences; worker logs are episodes-0.monitor.csv through
episodes-3.monitor.csv. Curriculum settings are sent to every worker, while evaluation
still uses one separate environment. Thirty-two checks passed, including real Windows
worker spawning, repeatable independent resets, synchronized curriculum, combined
progress logging and policy save/load. Only short automated checks have run; the
full development experiment is to be launched by the user.

### Watching policies and training episodes

Open the successful policy and failed policies in the same MuJoCo viewer:

```powershell
python .\src\rl\watch.py --run runs\balance_ppo\20261122-132535-917523 runs\balance_ppo\20261122-221822-844198 runs\balance_ppo\20261122-131839-967057
```

Keys: R replays the current start, N selects the next start seed, B selects the
next run, C cycles from the random initial policy through saved checkpoints to
the final policy, and P pauses playback. Trials stop at completion so their result
can be inspected. The overlay shows the training seed, starting seed, checkpoint,
pitch error, wheel speeds, chassis speed, displacement and current stationary hold.
Default playback uses deterministic actions. `--explore` samples actions instead;
this produces new trials, not recordings of historical training episodes.
`--speed 0.5` plays at half speed. `--checkpoint PATH` selects a specific saved model.

To watch actual episodes during a new training run, add `--render-training` to
its training command. The viewer streams actual worker states, including action
exploration; keys 1-4 select which worker to watch. All four environments still
contribute to the shared policy. Collection is paced for viewing and is slower,
so do not use its wall-clock time for a headless speed comparison. Closing the
training viewer continues training headless. Terminal progress still summarizes
completed episodes from every worker. Optimization and periodic evaluation can
pause the visible training action while they run.

Old runs contain checkpoints and logs, not episode recordings. Replaying a
checkpoint cannot reproduce an exact historical exploratory episode. The live
viewer is read-only: mouse perturbations are not forwarded to training physics.
Training-state streaming is disabled by default. Thirty-four checks passed;
headless replay reproduced the saved seed-1000 hold of 19.188 seconds.

### Oscillation diagnosis - 2026-11-23

Compare the failed seed-1 policy with the successful seed-33 policy from the same
starting condition before changing rewards:

```powershell
python .\src\rl\diagnose.py --run runs\balance_ppo\20261122-221822-844198 runs\balance_ppo\20261122-132535-917523 --seed 1000
```

This runs deterministic trials, not training, and writes motion_comparison.png,
per-trial CSV traces and summary.json under a new runs/diagnostics folder. It plots
pitch error, observed world-Y angular velocity, torque per wheel, wheel speeds and
chassis speed. Orange dots identify local pitch reversals; red lines mark falls.
World-Y angular velocity approximates pitch rate for planar motion; it is not an
exact Euler pitch derivative for arbitrary 3D rotation. Torque is aligned to the
state at which the policy selected it, before that action advances physics.

The script checks saved training sources through the playback loader. Model hashes,
training seed, starting seed, contact time and hold are saved for traceability.
It does not change rewards, observations, trained weights or pass/fail requirements.
Growing oscillations suggest instability but do not prove which training change
will fix it. Review the traces before selecting a pitch-rate reward experiment.
