# v0.3.0 · Driving and impact recovery

**Goal.** Drive and steer after a front or rear hit, then brake and hold still for ten seconds.

![Final PPO hybrid drives, takes an angled hit, and brakes in MuJoCo](../../media/impact-recovery.gif)

Shared torque keeps the chassis balanced. Differential torque turns the robot. The PPO controller blends a frozen network with impact feedback. PID uses pitch PD and a speed loop with bounded integral action. Stronger speed feedback while moving improved PID from **6/20 to 19/20** on matched 0.25 m/s continued-turn trials.

## Repeated comparison

Across **1,092 matched scenarios** with a 200 g ball, the controllers faced straight and angled front/rear hits at multiple heights while stationary or driving at 0.15–0.25 m/s.

| Metric | PPO + feedback | Tuned PID |
|---|---:|---:|
| All passes | 1,029/1,092 | 963/1,092 |
| Stationary passes | 260/260 | 260/260 |
| Moving passes | 769/832 | 703/832 |
| Falls | 30 | 69 |

Moving trials required two continuous seconds of post-hit tracking before braking. High oblique hits while driving produced most falls.

## Live comparison

```powershell
python versions/v0.3.0/live_evaluation.py
```

**Arrows** drive both robots. **T** runs a matched demo. **F/B** throws from the front/rear. **Left click** aims, **right drag** orbits, and **scroll** zooms.
