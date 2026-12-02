# v0.1.0 · Noise-free balance

**Goal.** Recover from a random starting lean within ±3° and hold still for ten continuous seconds.

![Saved PPO checkpoint holding the robot upright in MuJoCo](../../media/standing.gif)

The chassis center of mass sits slightly forward of the axle. Setting the target to the calculated equilibrium of **−2.862°** reduced rolling drift. PPO then learned to command both wheels using pitch, pitch rate, wheel speeds, and chassis velocity.

| Metric | Result |
|---|---:|
| Seed-1 checkpoint at 550,000 decisions | 20/20 passes |
| Independent seed-3 long trial | 180 s upright, 175.99 s continuously still |

The 20-second test required both wheels grounded, tilt within 1°, wheel speed below 0.05 rad/s, and chassis speed below 0.005 m/s.

```powershell
python src/rl/watch.py --run versions/v0.1.0 --checkpoint versions/v0.1.0/best_model.zip --seed 2000
```

See the [training excerpt](../../media/training.gif) and [checkpoint results](results.md).

## What changed and why

The project first checked wheel direction, torque saturation and contact detection with a conventional pitch controller. That made the control sign and fall condition easy to verify. Correcting the equilibrium angle addressed the persistent rolling seen with a zero-degree target. The PPO reward then favored small tilt and low wheel and chassis speeds. The pass rule checks true motion, so a high reward cannot substitute for a ten-second hold.

One action applies the same bounded torque to both wheels for **4 ms**, across two physics steps. A fall ends the episode. Evaluation freezes the policy and turns exploration off. The long trial used a separate seed-3 training checkpoint and is reported separately from the packaged seed-1 policy.
