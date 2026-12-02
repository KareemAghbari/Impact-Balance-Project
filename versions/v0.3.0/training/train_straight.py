from pathlib import Path as _Path
import sys as _sys

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "mujoco_settings"))

from pathlib import Path
from datetime import datetime
import csv
import torch
from straight_drive import StraightDrive
from rl.settings import RUNS
from rl.watch import load_policy
from stable_baselines3 import PPO


ASSETS = Path(__file__).resolve().parents[1] / "checkpoints"


def check(agent,folder,label, mass=.06, speeds=(1.5,2.)):
    env=StraightDrive(speeds,mass,.4,True,drive_scale=3)
    for seed in range(12000,12020):
        obs,_=env.reset(seed=seed)
        forward=[];reverse=[]
        while True:
            act,_=agent.predict(obs,deterministic=True)
            obs,_,fell,end,info=env.step(act)
            t=env.data.time
            # Average speed after acceleration and again after the direction change.
            if 4<t<6:forward.append(env.reading()[4]*env.sign)
            if 14<t<16:reverse.append(env.reading()[4]*env.sign)
            if fell or end:break
        row=dict(policy=label,seed=seed,fell=fell,hit=info["hit"],passed=info["is_success"],
                 forward=sum(forward)/max(1,len(forward)),reverse=sum(reverse)/max(1,len(reverse)),
                 track=info["tracking_s"],hold=info["stop_s"])
        with (folder/"trials.csv").open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=row);
            if f.tell()==0:w.writeheader()
            w.writerow(row)
    env.close()


if __name__=="__main__":
    torch.set_num_threads(1)
    folder=RUNS/("straight-drive-"+datetime.now().strftime("%Y%m%d-%H%M%S"));folder.mkdir()
    path=ASSETS/"recovery.zip"
    env=StraightDrive((1.5,2.),.06,.4,True,drive_scale=3)
    agent=PPO.load(path,env=env,device="cpu",custom_objects={"learning_rate":1e-6,"lr_schedule":lambda _:1e-6})
    agent.set_random_seed(31)
    print(folder,flush=True)
    agent.learn(32768)
    agent.save(folder/"drive_policy")
    env.close()
    check(agent,folder,"trained")
