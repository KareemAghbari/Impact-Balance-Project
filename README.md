# Impact-Balance

A two-wheel MuJoCo robot that learns to balance, drives and steers, and recovers from front and rear impacts. The project compares a PPO policy with corrective feedback against a tuned PID controller.

| PPO training excerpt | Final projectile recovery |
|---|---|
| ![Early steps of a fresh PPO training run in MuJoCo](media/training.gif) | ![Final PPO hybrid turns, takes an angled hit, and brakes](media/impact-recovery.gif) |

The first clip shows actual early training steps from a fresh run. The second shows the saved final controller in a scripted demonstration.

## Milestones

| Version | Goal and main change | Measured result |
|---|---|---|
| [v0.1.0](versions/v0.1.0/) | Learn quiet standing. Correct the balance target for the chassis center of mass. | 20/20 passes for the packaged checkpoint. A separate checkpoint held for 175.99 s in a 180 s trial. |
| [v0.2.0](versions/v0.2.0/) | Preserve balance with sensor noise and variable friction. Add a motion observer. | 20/20 passes with the observer versus 0/20 on raw readings at 1.5°/s gyro noise SD. |
| [v0.3.0](versions/v0.3.0/) | Drive, steer, and recover from front or rear strikes. Compare PID with PPO + feedback. | 2,184 simulated trials. PPO + feedback passed 94.2% and PID passed 88.2%. Both passed all 260 stationary cases each. |

## Run the demo

Install the dependencies in a Python environment, then launch the live comparison from the repository root.

```powershell
python -m pip install -r requirements.txt
python versions/v0.3.0/live_evaluation.py
```

On Windows, [Live evaluation.cmd](Live%20evaluation.cmd) also launches the viewer if the project environment is installed in its original location. Use the **arrow keys** to drive both robots, **T** for the scripted demo, and **F/B** for matched front or rear throws.

## Repository layout

- `models/` contains the robot and projectile fixtures.
- `src/rl/` contains the Gymnasium task, reward, training, and playback.
- `versions/` contains milestone notes, checkpoints, and the interactive controllers.
- `tests/` contains software regression tests. Run `python -m unittest discover -s tests`.

The provisional reference model is 0.302 kg. Mass properties were adapted from [Balancio-Kit](https://github.com/udesa-linar/balancio-kit). Results apply to the simulated robot. The highest moving impacts still produced falls, and hardware torque-speed behavior remains unverified.
