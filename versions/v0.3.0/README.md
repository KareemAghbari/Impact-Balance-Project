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

## Live comparison

```powershell
python versions/v0.3.0/live_evaluation.py
```

**Arrows** drive both robots. **T** runs a matched demo. **F/B** throws from the front/rear. **Left click** aims, **right drag** orbits, and **scroll** zooms.

## How the comparison works

Both controllers share the robot, state observer, independent wheel torque limits, steering feedback and matched resets. Shared torque gets priority so turning cannot take away the torque requested for balance. The projectile launcher samples front or rear face targets, and a contact guard rejects side, edge and wheel hits.

The main study used **2 and 4 m/s** launch speeds, multiple impact heights and angles, and a **26-second** trial window. Settling required ten uninterrupted seconds with the wheels grounded and chassis and wheel speeds below their limits. PPO + feedback had fewer moving failures. PID tilted less on stationary strikes. The split-screen clip shows a separate three-hit demonstration with a 60 g ball, with both robots driving during each throw and holding still after braking.

## Files

| File | Purpose |
|---|---|
| `live_evaluation.py` | Split-screen lab, matched commands, camera and mouse aiming. |
| `play_steering.py` | Single-controller playground and face-only projectile checks. |
| `lab_scene.py` | Lab geometry and robot styling. The large comparison scene extends it. |
| `recovery_env.py` | MuJoCo task, sensor readings, contact handling, and recovery scoring. |
| `straight_drive.py` | Speed reference and tracking task used during PPO driving training. |
| `steering_drive.py` | Robot-relative state, differential torque allocation, and PPO steering commands. |
| `pid_drive.py` | Pitch feedback and a speed loop with bounded integral action and separate moving gains. |
| `impact_policy.py` | Blends the frozen PPO action with bounded corrective feedback. |
| `train_recovery.py` | Trains projectile recovery from the earlier standing checkpoint. |
| `train_straight.py` | Fine-tunes the recovery checkpoint for forward and reverse driving. |
| `checkpoints/recovery.zip` | Saved PPO recovery policy and starting point for driving training. |
| `checkpoints/straight.zip` | Saved driving PPO checkpoint used in the comparison. |
| `checkpoints/drive_catch.json` | Feedback gains used with the saved driving policy. |
