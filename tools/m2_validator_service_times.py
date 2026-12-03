"""Replay complete source-clock batches and measure the fitted neighbor scorer's service backlog."""

from time import perf_counter

import numpy as np

from m2_validator_neighbors import transform_coordinates


class ServiceReplay:
    def __init__(self,width_ms,size,models):
        self.width=width_ms
        self.models=models
        self.pending=None
        self.processed=0
        self.finished=0.
        self.values=np.empty(size)
        self.delays=np.empty(size,dtype=np.float32)
        self.calls=[]
        self.busy_seconds=0.

    def push(self,t,r,x):
        if not len(t):
            return
        if self.pending is not None:
            pt,pr,px=self.pending
            t,r,x=np.r_[pt,t],np.r_[pr,r],np.concatenate((px,x))
        ticks=t//self.width
        cuts=np.r_[0,np.flatnonzero(ticks[1:]!=ticks[:-1])+1]
        for a,b in zip(cuts[:-1],cuts[1:]):
            self._serve(t[a:b],r[a:b],x[a:b])
        a=cuts[-1]
        self.pending=t[a:].copy(),r[a:].copy(),x[a:].copy()

    def _serve(self,t,r,x):
        started=perf_counter()
        values=np.empty(len(t))
        for group in np.unique(r):
            mask=r==group
            transform,model=self.models[group]
            points=transform_coordinates(x[mask],transform)
            values[mask]=model.kneighbors(points)[0].mean(axis=1)
        seconds=perf_counter()-started
        available=(int(t[0])//self.width+1)*self.width-1
        # Time is in source milliseconds and service duration is wall time for this single worker.
        self.finished=max(self.finished,available)+1000*seconds
        interval=slice(self.processed,self.processed+len(t))
        self.values[interval]=values
        self.delays[interval]=self.finished-t
        self.calls.append(seconds)
        self.busy_seconds+=seconds
        self.processed+=len(t)

    def finish(self):
        if self.pending is not None:
            self._serve(*self.pending)
            self.pending=None
        if self.processed!=len(self.values):
            raise ValueError("The service replay omitted events")
        return {"width_ms":self.width,"events":self.processed,"calls":len(self.calls),
                "busy_seconds":self.busy_seconds,"rows_per_busy_second":self.processed/self.busy_seconds,
                "call_ms_quantiles":(1000*np.quantile(self.calls,[.5,.95,.99,1])).tolist(),
                "event_service_delay_ms_quantiles":np.quantile(self.delays,[.5,.95,.99,1]).tolist(),
                "deadline_misses":{str(ms):int((self.delays>ms).sum()) for ms in (100,1000,60_000,3_600_000)}}
