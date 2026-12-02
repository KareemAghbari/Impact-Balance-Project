# v0.2.0 · Noisy balance

**Goal.** Keep the ten-second standing hold when sensor noise and floor friction vary.

![Robot holding position with the motion observer in MuJoCo](../../media/noisy-balance.gif)

The controller reuses the frozen v0.1.0 PPO policy. A motion observer predicts pitch and pitch rate from the previous torque and corrects the estimate with sensor readings. Friction varies from **0.6 to 1.0**. Gyro noise has **1.5°/s standard deviation**, pitch noise **0.1°**, and wheel encoder noise **0.001 rad/s**.

| Matched condition | Passes | Falls | Mean longest hold |
|---|---:|---:|---:|
| Raw readings | 0/20 | 0 | 0.03 s |
| Observer | 20/20 | 0 | 17.77 s |

```powershell
python versions/v0.2.0/run_noisy_balance.py --watch
```

## What changed and why

Sensor noise changes the policy input. Friction changes how wheel torque moves the robot. The benchmark used the same standing checkpoint for both rows to isolate the effect of the observer under the same noise and friction conditions. Strong exponential smoothing was also tried. The added lag hurt response to real changes in pitch rate.

`balance_observer.py` predicts pitch, pitch rate and mean wheel speed every 4 ms, then corrects the estimate with new measurements. `noisy_env.py` provides the observation wrapper for noise experiments. `run_noisy_balance.py` loads the saved policy, applies the noise and friction settings, and runs the viewer or a headless evaluation. Scoring uses the simulator state and the same ten-second hold criteria as v0.1.0.
