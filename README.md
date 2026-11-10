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
& $impactPython .\src\check_ball_strike.py
& $impactPython .\src\view_scene.py .\src\ball_strike.xml
```

## Project layout

| Location | Contents |
|---|---|
| [src/](src/) | MuJoCo models, viewer, controllers, and diagnostic scripts |
| [examples/](examples/) | Hands-on physics exercises |
