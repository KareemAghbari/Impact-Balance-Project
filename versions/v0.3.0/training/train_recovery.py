from pathlib import Path as _Path
import sys as _sys

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "mujoco_settings"))

import csv
from datetime import datetime
import sys
import torch
from recovery_env import RecoveryEnv, ROOT
from rl.settings import RUNS
from rl.watch import load_policy
from stable_baselines3 import PPO


def evaluate(policy, env, seeds, output, label):
    rows = []
    for seed in seeds:
        obs,_ = env.reset(seed=seed)
        while True:
            action,_ = policy.predict(obs, deterministic=True)
            obs,_,fell,end,info = env.step(action)
            if fell or end:
                rows.append(dict(stage=label,seed=seed,fell=fell,**info))
                break
    with output.open("a",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        if f.tell()==0:
            w.writeheader()
        w.writerows(rows)
    print(label, "passes",sum(r["is_success"] for r in rows),"/",len(rows),
          "falls",sum(r["fell"] for r in rows),flush=True)
    return rows


def main():
    torch.set_num_threads(1)
    folder = RUNS / ("projectile-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    folder.mkdir(parents=True)
    print(folder,flush=True)
    checkpoint = ROOT/"versions/v0.1.0/best_model.zip"
    baseline = load_policy(checkpoint)

    cap = 1.1
    # Use the fastest pilot speed where all four starts survive a chassis hit.
    for cap in (1.1,.8,.5):
        probe = RecoveryEnv((cap,cap))
        rows = evaluate(baseline,probe,range(40,44),folder/"trials.csv",f"pilot-{cap}")
        probe.close()
        if all(r["hit"] and not r["fell"] for r in rows):
            break
    else:
        raise RuntimeError("No pilot speed passed the survival gate")
    env = RecoveryEnv((.5,cap))
    evaluation = RecoveryEnv((.5,cap))
    seeds = range(9300,9310)
    evaluate(baseline,evaluation,seeds,folder/"trials.csv","baseline")
    rate = 1e-6
    agent = PPO.load(checkpoint,env=env,device="cpu",custom_objects={
        "learning_rate":rate,"lr_schedule":lambda _:rate})
    agent.set_random_seed(7)
    for i in range(1,5):
        agent.learn(8192,reset_num_timesteps=(i==1))
        agent.save(folder/f"policy_{8192*i}")
        print("Saved",8192*i,flush=True)
    evaluate(agent,evaluation,seeds,folder/"trials.csv","trained")
    env.close()
    evaluation.close()


if __name__=="__main__":
    main()
