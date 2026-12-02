# Apply the frozen impact correction around the PPO driving policy.

import numpy as np


class ImpactDrive:
    def __init__(self, base, gains):
        self.base = base
        self.gains = gains

    def predict(self, obs, deterministic=True):
        base,_ = self.base.predict(obs, deterministic=True)
        pitch,rate,left,right,vx,_ = obs
        # A narrower speed band keeps feedback active while the wheels settle.
        speed_band = self.gains.get('speed_band', .6) if isinstance(self.gains, dict) else .6
        weight = np.clip(max(abs(pitch)/.06,abs(rate)/1.5,abs(vx)/speed_band)-.5,0,1)
        if isinstance(self.gains,dict):
            severity=np.clip(max(abs(pitch)/.4,abs(rate)/4.)-.4,0,1)
            gain=(1-severity)*np.asarray(self.gains["settle"])+severity*np.asarray(self.gains["catch"])
        else:
            gain=self.gains
        catch = gain[0]*pitch+gain[1]*rate+gain[2]*vx+gain[3]*(left+right)*.5
        action = (1-weight)*base[0]+weight*np.clip(catch,-1,1)
        return np.array([action],dtype=np.float32), None
