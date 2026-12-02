import numpy as np
from recovery_env import RecoveryEnv


class StraightDrive(RecoveryEnv):
    def should_launch(self):
        return not self.launched and self.data.time >= 6

    def reset(self, **kwargs):
        obs,info=super().reset(**kwargs)
        self.sign=int(self.np_random.choice([-1,1]))
        self.reference=0.
        self.track=self.best_track=0.
        self.stop_hold=0.
        self.max_steps=round(32/self.control_dt)
        return obs,info

    def setpoint(self):
        t=self.data.time
        return self.sign*(.20 if 2<=t<11 else -.20 if 11<=t<16 else 0.)

    @staticmethod
    def relative(obs, speed):
        result=obs.copy()
        # Convert target speed to wheel radians per second before subtracting it.
        result[2:4]-=speed/.0325
        result[4]-=speed
        return result

    def step(self, action):
        obs,_,fell,end,info=super().step(action)
        target=self.setpoint()
        dt=self.control_dt
        self.reference+=np.clip(target-self.reference,-.18*dt,.18*dt)
        relative=self.relative(obs,self.reference)
        actual=self.reading()
        score=np.exp(-(actual[0]/.08)**2)*(.4+.6*np.exp(-((actual[4]-target)/.05)**2))
        if self.hit and 6<=self.data.time<11:
            good=abs(actual[4]-target)<.05 and abs(actual[0])<np.deg2rad(3)
            self.track=self.track+dt if good else 0.
            self.best_track=max(self.best_track,self.track)
        if self.data.time>=16:
            self.stop_hold=max(self.stop_hold,min(self.data.time-16,self.hold))
        info.update(tracking_s=self.best_track,stop_s=self.stop_hold,
                    is_success=bool(self.hit and not fell and self.best_track>=1.9999 and self.stop_hold>=9.9999))
        return relative,float(dt*score-3*fell),fell,end,info
