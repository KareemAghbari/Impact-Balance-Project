# v0.2.0 | Sensor noise and friction

Run the first benchmark from the repository root with the project Python.

```powershell
python versions/v0.2.0/check_sensor_noise.py
```

The saved v0.1.0 policy runs on the same 20 starting leans at every noise level. The script adds independent zero-mean Gaussian noise to the pitch and Y angular velocity seen by the policy at each decision. The noise levels are test settings. MuJoCo still measures reward, falls and stationary hold from the simulated state.

The next benchmark varies tire-floor friction with clean observations.
