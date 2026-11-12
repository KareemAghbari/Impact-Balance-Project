# Impact Balance

Impact Balance is a 3D MuJoCo project that tests how a two-wheel robot recovers from ball strikes. The experiment compares a conventional feedback controller, a balance-only reinforcement learning policy, and a policy trained with impacts.

## Run locally

Open PowerShell in the repository with Python installed.

```powershell
$impactEnv = Join-Path $env:LOCALAPPDATA 'Impact-Balance\venv'
py -m venv $impactEnv
$impactPython = Join-Path $impactEnv 'Scripts\python.exe'
& $impactPython -m pip install -r requirements.txt
```

Verify two repeatable strikes, then open the same scene in the viewer. Press **T** to replay.

```powershell
& $impactPython .\scripts\checks\check_ball_strike.py
& $impactPython .\scripts\view_scene.py .\models\ball_strike.xml
```

## Project layout

| Location | Contents |
|---|---|
| [models/](models/) | MuJoCo XML scenes |
| [src/controllers/](src/controllers/) | PD controller |
| [src/environments/](src/environments/) | Simulation helpers and Gymnasium interface |
| [scripts/checks/](scripts/checks/) | Runnable experiments and diagnostic comparisons |
| [scripts/](scripts/) | Viewer and reference demo |
| [tests/](tests/) | Automated regression checks |
| [examples/](examples/) | Hands-on physics exercises |

## Reference robot baseline

Run the provisional small-robot PD baseline from the repository root:

```powershell
& $impactPython .\scripts\checks\check_reference_balance.py
```

The model uses 0.244 kg excluding wheels and 0.029 kg per wheel. Body center of mass is (0.00155, 0, 0.031) m relative to the axle frame. The controller therefore targets approximately -2.862° rather than vertical. Five trials at -3°, -2°, 0°, +2°, and +3° remained off the floor for 20 seconds. The printed output includes final angle error, chassis displacement, and wheel travel.

Mass properties are adapted from [Balancio-Kit v0.7](https://github.com/udesa-linar/balancio-kit/blob/main/README_EN.md). The 65 mm wheel diameter follows its older [simulation geometry](https://github.com/udesa-linar/balancio-kit/blob/main/simulation/urdf/balancio_v3.urdf). Chassis geometry, wheel spacing, friction, torque limits, and axis mapping are provisional. This is an approximate simulation reference awaiting hardware calibration.

## Environment checks

Run commands from the repository root.

```powershell
& $impactPython .\src\environments\gym_balance_env.py
& $impactPython .\scripts\checks\check_gym_pd.py
& $impactPython -m unittest discover -s tests
```

New robot XML belongs in models, controllers in src/controllers, and environment logic in src/environments. Add runnable experiments in scripts/checks and repeatable assertions in tests. Git commits and tags track versions of these files.
