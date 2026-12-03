"""Receding-horizon privileged benchmark with current-capacity information only."""
from itertools import product
import numpy as np


class CurrentCapacityOracle:
    """Forecast under constant current service; execute only the first action.

    Inputs contain sender-known queued work/deadlines and one current capacity
    scalar. No trace object, actual future frames, or environment RNG is accepted.
    This finite-horizon model-based benchmark is NOT an optimal upper bound.
    """
    def __init__(self, bitrates_bps=(2e6,4e6,9e6,16e6), *, dt=.1, fps=30.,
                 deadline=.1, beta=2., switching_weight=.1, gamma=.95,
                 horizon=3, scenarios=32, planning_seed=4001, utility_reference_bps=None,
                 frame_std_fraction=0.105, frame_min_fraction=0.5, frame_max_fraction=1.5):
        if not (frame_std_fraction > 0 and 0 < frame_min_fraction < 1 < frame_max_fraction):
            raise ValueError("Invalid frame-size distribution parameters")
        self.rates=np.asarray(bitrates_bps,dtype=float)
        self.dt,self.fps,self.deadline=dt,fps,deadline
        self.beta,self.switching_weight,self.gamma=beta,switching_weight,gamma
        self.horizon,self.scenarios=horizon,scenarios
        self.frames_per_step=round(dt*fps)
        if horizon<1 or scenarios<1 or not np.isclose(dt*fps,self.frames_per_step):
            raise ValueError('Need positive horizon/scenarios and integer frames per action')
        reference = self.rates.max() if utility_reference_bps is None else utility_reference_bps
        minimum = self.rates.min()
        self.utilities = np.log1p(self.rates / minimum) / np.log1p(reference / minimum)
        self.plans={h:np.asarray(list(product(range(len(self.rates)),repeat=h)),dtype=int)
                    for h in range(1,horizon+1)}
        # Common random numbers across plans. Fixed independent planning samples
        # make choices reproducible without looking at the actual future draws.
        rng=np.random.default_rng(planning_seed)
        self.multipliers=rng.normal(1,frame_std_fraction,size=(scenarios,horizon*self.frames_per_step))
        bad=(self.multipliers<frame_min_fraction)|(self.multipliers>frame_max_fraction)
        while bad.any():
            self.multipliers[bad]=rng.normal(1,frame_std_fraction,size=bad.sum())
            bad=(self.multipliers<frame_min_fraction)|(self.multipliers>frame_max_fraction)

    def scores(self, capacity_bps, queued_work, previous_action, *, first_action=False,
               remaining_steps=None, radio_delay=0.):
        """queued_work is FIFO (remaining bits, seconds until expiry) at NOW.
        radio_delay: current one-way radio delay (packet trace), assumed constant;
        a new frame must leave the queue this much before its deadline."""
        if not np.isfinite(capacity_bps) or capacity_bps<0:
            raise ValueError('Current capacity must be finite and nonnegative')
        h=self.horizon if remaining_steps is None else min(self.horizon,remaining_steps)
        if h<1:raise ValueError('No remaining actions')
        plans=self.plans[h]
        # Existing frames are the same in every forecast. Their rewards belong
        # to earlier actions, so only their service occupancy affects this score.
        free=0.
        for bits,slack in queued_work:
            if slack<=0:continue
            completion=free+bits/capacity_bps if capacity_bps>0 else np.inf
            free=min(completion,slack)
        free=np.full((len(plans),self.scenarios),free)
        score=np.zeros((len(plans),self.scenarios))
        for step in range(h):
            action=plans[:,step]
            on=np.zeros_like(score)
            for j in range(self.frames_per_step):
                frame=step*self.frames_per_step+j
                arrival=frame/self.fps
                size=(self.rates[action,None]/self.fps)*self.multipliers[None,:,frame]
                start=np.maximum(free,arrival)
                completion=start+size/capacity_bps if capacity_bps>0 else np.full_like(free,np.inf)
                deadline=arrival+self.deadline
                # On time if it also crosses the radio path before the deadline;
                # it occupies the queue until the deadline either way.
                on+=completion<deadline-radio_delay-1e-10  # Same strict expiry convention.
                free=np.minimum(completion,deadline)
            utility=self.utilities[action,None]
            p=on/self.frames_per_step
            switch=np.zeros((len(plans),1)) if first_action and step==0 else self.switching_weight*np.abs(
                utility-self.utilities[previous_action if step==0 else plans[:,step-1]][...,None])
            score+=(self.gamma**step)*(p*utility-self.beta*(1-p)-switch)
        return plans,score.mean(axis=1)

    def __call__(self, capacity_bps, queued_work, previous_action, **kwargs):
        plans,scores=self.scores(capacity_bps,queued_work,previous_action,**kwargs)
        return int(plans[int(np.argmax(scores)),0])
