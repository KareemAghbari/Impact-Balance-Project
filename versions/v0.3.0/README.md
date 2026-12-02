# v0.3.0 | Projectile recovery pilot

Run `python versions/v0.3.0/train_recovery.py` from the project root. Each run writes four checkpoints and a paired baseline/final evaluation CSV to the private experiment archive. Training starts from the v0.1.0 PPO weights and feeds them the same observer estimates and sensor noise used by v0.2.0. Sliding friction varies between 0.6 and 1.0 per episode.

## First launch range

The training projectile weighs 15 g. At 0.5 to 1.1 m/s its horizontal incident momentum is 0.0075 to 0.0165 N s. Across an 85 mm lever arm, absorbing that momentum would impart about 0.00064 to 0.00140 N m s about the axle. For comparison, the two motors together can supply 0.40 N m, or 0.0016 N m s in one 4 ms decision at full command. The earlier 0.30 N half-sine push over 0.15 seconds delivers 0.02865 N s. An impact can have a higher peak force and can transfer more momentum through rebound. These figures set a starting range. The simulator measures contact impulse and checks actual survival. The interactive playground has a separate, heavier 150 g ball.

Before training, four starting conditions must survive a verified chassis hit at the upper speed. The trainer tries 1.1, 0.8 and 0.5 m/s in that order. During training it samples direction and speed, lets the robot stand quietly for 0.25 s after at least 2 s of simulation, and launches once. The 4 ms policy drives the wheels with the same per-wheel 0.20 N m limit.

## Reward and evaluation

Each physics step earns up to one reward unit per second for small tilt and pitch rate. Wheel motion is allowed while catching the lean. At the first chassis hit the environment clears the old hold. Extending the longest new stationary hold earns up to ten additional units per episode. A fall costs three units. A successful trial survives and completes ten consecutive seconds meeting the original tilt, wheel speed, chassis speed and contact limits after impact. This pilot compares the final checkpoint with the frozen baseline on ten identical scenarios. PID comparison, wider impact severities and independent final validation follow.


## Recovery limit sweep

Run `python versions/v0.3.0/map_limits.py` to screen mass and speed, adapt the gyro response, train at the first all-fall severity and compare on fresh strikes. Targets vary from 3 to 15 cm above the axle. trials.csv records target and actual contact heights in metres. The 0.40 N m ceiling is a simulation motor upgrade.

## Robotics lab playground

Run `python versions/v0.3.0/play_projectile.py --build drive3 --ball-grams 200 --speed 4` for the stronger simulated drivetrain. Select `--build drive3-v2` to use the original standing policy on that build, or `--build v2` for the original reference robot. Press F/B for a front/rear strike, J/L for a fingertip push and R to repeat a start. Playback uses the four saved policies in the checkpoints folder. Compare the drivetrain variants with compare_drive.py.

## Straight-line driving

Run `python versions/v0.3.0/play_projectile.py --straight --ball-grams 60 --speed 2`. Focus the viewer, hold W/S to move, release to brake, F/B to fire and R to reset. The straight-line model uses one shared motor command. Its weights are in checkpoints/straight.zip. On 20 evaluation starts it passed 20/20 with a 60 g ball at 1.5 to 2 m/s and 7/20 with a 200 g ball at 4 m/s.

### Hard-strike controller

The interactive straight-line playground loads the frozen driving policy and the feedback gains in `checkpoints/drive_catch.json`. Add `--ppo-only` to replay the original policy. Both modes share the same robot, torque limit and scoring rules.

| 200 g at 4 m/s | PPO alone | PPO with feedback |
|---|---:|---:|
| Seeds 17600 through 17619 | 9/20 | 18/20 |
| Seeds 19500 through 19519 | 9/20 | 17/20 |

Across these 40 matched hard strikes, feedback reduced falls from 19 to one. A surviving trial could still fail the speed-tracking or stationary-hold requirement. Simulation wheel speeds can exceed realistic motor speeds.

To reproduce a batch, run `python versions/v0.3.0/check_drive_catch.py versions/v0.3.0/checkpoints/drive_catch.json confirmation.csv --first 17600`. Supply a fresh output filename. Each row records the impact, fall, tracking duration, stationary hold and peak axle speed.

A third independent hard set (20800 through 20819) passed 12/20. Across all three sets the published controller passed 47/60, with five falls, seven tracking misses and one stationary-hold miss. Narrowing the speed-feedback threshold tied the released controller on both matched comparison sets. The default stays at 0.60 m/s.

### Post-impact braking

Run `python versions/v0.3.0/check_post_impact.py OUTPUT_DIRECTORY` with a new output directory. The three modes share the same seeded starts. Driving checks two continuous seconds of speed tracking. The brake modes command zero at contact and require ten stationary seconds. The v2 comparison switches standing policies after v3 has slowed the robot.

| Strike | Keep driving | Brake with v3 | Brake with v2 handoff |
|---|---:|---:|---:|
| 60 g at 1.5 to 2 m/s | 20/20 | 20/20 | 20/20 |
| 200 g at 4 m/s | 18/20 | 20/20 | 20/20 |

All five previously failed hard strikes hit about 14 to 15 cm above the axle and reached the 1.20 N m per-wheel limit within 100 ms. Immediate braking recovered one of those five starts with either stop mode. The interactive controller continues to use v3 for braking.

### Initial 3D steering

Run `python versions/v0.3.0/steering_drive.py OUTPUT_DIRECTORY --first 33200` with a new output directory. The sequence turns in place, drives an arc in the opposite turn direction, reverses and stops. Seed parity mirrors the turn directions. The runner records a summary for each seed and a telemetry trace for the first one.

The shared torque comes from the existing pitch and drive controller. Turn-rate feedback adds torque on one wheel and subtracts it on the other within the remaining actuator headroom. The shared controller gets the mean wheel speed in both wheel inputs. The full observation includes roll, roll rate, yaw rate, body-relative speeds, separate wheel speeds and the two commands.

Seeds 33200 through 33209 passed 10/10 with no falls and stationary holds of 11.12 to 11.27 seconds. The first prototype was slower in one arc direction. Averaging the wheel inputs to the shared controller brought mean arc speed error below 0.027 m/s in both directions. The initial benchmark runs with no impacts. The next impact scenario uses oblique front and rear face contacts only.

### Interactive 3D playground

On Windows, run `python versions/v0.3.0/play_steering.py`. Hold W/S to drive and A/D to turn. Release the keys to brake. F/B launches a 60 g ball at a random point on the selected face, at 8 to 30 degrees off-axis. Brackets change launch speed. R resets the seed and N advances it. The overlay shows the stationary timer and shot status. Side, edge and wheel contacts are blocked before they can apply an impulse. Run with `--smoke` to verify front and rear hits and flank rejection.

### Matched PPO and PID comparison

The playground accepts `--controller ppo` or `--controller pid`. Run `compare_steering.py OUTPUT.csv` from this directory with the project Python, or invoke the script by path from the project root. Use `--mass .2 --speed 4 --continue-arc` to test continued turning after a 200 g strike.

On 60 matched stationary and brake-at-impact trials both controllers passed 60/60. In a separate 200 g continued-turn test, PPO with feedback passed 10/10 and PID passed 2/10. All PID trials survived and held still for ten seconds. The eight misses came from the two-second post-hit tracking requirement. Both controllers use the same yaw feedback, noise, and torque allocation.

### Faster driving

Use `play_steering.py --drive-speed .25 --controller pid` for the tuned faster PID or select `--controller ppo` for the PPO hybrid. On two matched sets of continued arcs at 0.25 m/s with 200 g impacts at 4 m/s, both finished 19/20. Original PID passed 6/20. Reproduce with `compare_steering.py OUTPUT.csv --first 35800 --trials 10 --mass .2 --speed 4 --drive-speed .25 --duration 26 --moving-gains 4.5 .22 4.8 .6 --continue-arc` and repeat with seed 35900.

### Paired impact matrix

Run `python versions/v0.3.0/benchmark_impacts.py NEW_OUTPUT_DIRECTORY` from the project root. The tool screens controller settings on separate development starts, then writes paired per-trial CSVs. The main matrix covers straight and angled stationary hits and moving hits at 0.15 and 0.25 m/s. Both controllers passed 20/20 stationary trials. The PPO hybrid passed 16/16 moving mid-height trials, compared with 13/16 for PID. A separate high/low moving sweep passed 15/16 and 14/16, respectively. Each controller fell once in that sweep.
