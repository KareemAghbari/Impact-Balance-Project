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
