# Impact Balance

Impact Balance is a 3D MuJoCo project that tests how a two-wheel robot recovers from ball strikes. The experiment compares a conventional feedback controller, a balance-only reinforcement learning policy, and a policy trained with impacts.

**Status:** Guided v0.1 is complete. v0.2 is in progress. The pitch-only and PD diagnostics have run, and the 20-second balance target is pending.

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
& $impactPython .\src\check_ball_strike.py
& $impactPython .\src\view_scene.py .\src\ball_strike.xml
```

## Project layout

| Location | Contents |
|---|---|
| [src/](src/) | MuJoCo models, viewer, controllers, and diagnostic scripts |
| [examples/](examples/) | Hands-on physics exercises |
| [Version notes](docs/versions/) | Phase-specific run commands, evidence, and next steps |
| [Project report](docs/project-report.md) | Build log, test results, and design decisions |
| [Roadmap](docs/roadmap.md) | Six phases, hypothesis, and benchmark protocol |
| [Roadmap PDF](docs/Impact%20Balance%20Roadmap.pdf) | Shareable overview of the project plan |
| [Release notes](docs/release-notes.md) | Draft release summaries |

## Version status

- [v0.1 Robot and launcher](docs/versions/v0.1.md) is complete. Two 5.0 m/s launches hit at 0.094 s at the same reported position.
- [v0.2 Conventional control](docs/versions/v0.2.md) is in progress. Next, apply the maximum allowed torque from the start of the same 5° lean and compare the 0.150 s result.
- v0.3 to v1.0 cover RL balance, impact training, held-out evaluation, and the interactive demo.

## Hardware path

Before v0.3, choose a buildable hardware target, update the simulation parameters, and rerun the conventional baseline. A possible V1.x to V2 hardware extension will be scoped near the end of v1.0.
