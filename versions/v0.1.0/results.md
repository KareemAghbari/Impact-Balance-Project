# Noise-free results

Evaluation used deterministic actions on starts 2000–2019. A pass required at least 10 continuous seconds of stationary balance and survival through the 20-second trial.

| Training seed | Selected checkpoint | Passes | Falls |
|---|---:|---:|---:|
| 1 | 550,000 | 20/20 | 0 |
| 2 | 400,000 | 20/20 | 0 |
| 3 | 250,000 | 20/20 | 0 |

Seed 3 was stopped early. Its saved checkpoint held still for 175.99 continuous seconds in a separate 180-second trial from start 2000.

## Late learning rate

At 1,622,016 decisions and 1,002 episodes, the original seed-1 final policy passed 1/20. With the late learning rate halved roughly every 50,000 decisions, the final policy passed 20/20 and averaged 17.94 seconds of continuous stillness and 19.34/20 reward. The two final policies used the same evaluation starts and training budget.
