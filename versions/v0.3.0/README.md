# v0.3.0 · Driving and impact recovery

**Goal.** Drive and steer after a front or rear hit, then brake and hold still for ten seconds.

![Split-screen PID and PPO recovery from three impacts in MuJoCo](../../media/impact-recovery.gif)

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

## How the comparison works

Both controllers share the robot, state observer, independent wheel torque limits, steering feedback and matched resets. Shared torque gets priority so turning cannot take away the torque requested for balance. The projectile launcher samples front or rear face targets, and a contact guard rejects side, edge and wheel hits.

The main study used **2 and 4 m/s** launch speeds, multiple impact heights and angles, and a **26-second** trial window. Settling required ten uninterrupted seconds with the wheels grounded and chassis and wheel speeds below their limits. PPO + feedback had fewer moving failures. PID tilted less on stationary strikes. The split-screen clip shows a separate three-hit demonstration with a 60 g ball, with both robots driving during each throw and holding still after braking.

## Release files

| File | Purpose |
|---|---|
| `impact_policy.py` | Blends the frozen PPO action with bounded corrective feedback when the robot is disturbed. |
| `checkpoints/straight.zip` | Saved Stable-Baselines3 PPO weights for forward and reverse driving. |
| `checkpoints/drive_catch.json` | Gains for the corrective feedback shown in the demo. |

The clip documents the complete simulation setup used for the comparison. This release focuses on the learned policy and the feedback used with it.
