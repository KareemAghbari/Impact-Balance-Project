# v0.2.0 | Stationary balance with sensor noise and friction

The saved v0.1.0 PPO policy and the motion observer passed all 20 fresh starts at 1.5 degrees/s gyro noise and variable friction. Each 20-second episode ended with at least 17.01 uninterrupted seconds of stationary balance.

| Condition | Seeds | Passes | Falls | Mean longest hold |
|---|---|---:|---:|---:|
| Clean, observer | 8100-8119 | 20/20 | 0 | 17.85 s |
| Gyro SD 1 degree/s, friction 0.7, observer | 7100-7119 | 20/20 | 0 | 18.25 s |
| Gyro SD 1.5 degrees/s, variable friction, raw readings | 8100-8119 | 0/20 | 0 | 0.03 s |
| Same readings and friction, observer | 8100-8119 | 20/20 | 0 | 17.77 s |

A pass requires survival and 10 continuous seconds with both wheels grounded, tilt within 1 degree of the balance pose, each wheel below 0.05 rad/s and horizontal chassis speed below 0.005 m/s. The policy, torque limits and scoring are identical across the paired comparison.

## Playback and evaluation

From the project root with the project Python environment active, open a 20-second MuJoCo episode.

```powershell
python versions/v0.2.0/run_noisy_balance.py --watch
```

The default uses the frozen v0.1.0 PPO checkpoint. Each run adds independent Gaussian measurement error to both pitch (0.1 degrees SD) and gyro rate (1.5 degrees/s SD), and to each wheel encoder (0.001 rad/s SD). The simulated horizontal chassis velocities are still available to PPO. Sliding friction on the floor and both wheels is drawn uniformly from 0.6 to 1.0 once per episode.

Every 4 ms the observer predicts pitch error, pitch rate and mean wheel speed from the last motor command. It corrects all three using the new pitch, gyro and encoder readings. PPO receives the two estimated tilt quantities and the measured wheel speeds. The first 22 readings pass through during touchdown. The original environment scores true motion at each 2 ms physics step.

For a reproducible comparison, run the same starts with and without the observer. Each invocation saves trials.csv and holds.png in a timestamped archive run.

```powershell
python versions/v0.2.0/run_noisy_balance.py --seed 8100 --episodes 20
python versions/v0.2.0/run_noisy_balance.py --seed 8100 --episodes 20 --raw
```

Use `--rate-sd 1 --friction 0.7 0.7` for a fixed friction coefficient and 1 degree/s gyro noise. The motion model in `balance_observer.py` was fitted near upright using four separate simulation starts, seeds 1 through 4. The calibration applied the baseline policy plus a small random motor command (SD 0.003 in normalized action units) and fitted one-step motion by least squares. Calibration omitted the first 25 decisions of each 500-step sequence.
