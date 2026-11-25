# v0.1.0 | Noise-free balance

This milestone packages the seed-1 PPO checkpoint saved at 550,000 decisions. It is the starting policy for the next phase. The robot starts from a random lean within 3 degrees of its balance angle, using fixed friction and clean observations.

Install the dependencies from the root of the repository and run these commands from that folder with the project Python.

```powershell
python src/rl/watch.py --run versions/v0.1.0 --checkpoint versions/v0.1.0/best_model.zip --seed 2000
```

Add `--headless --episodes 20` to replay all 20 evaluation starts without a window. The snapshot files let playback verify the simulator and reward against the training run.

See [results.md](results.md) for the validation scores and the late learning-rate comparison.
