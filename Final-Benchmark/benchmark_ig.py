"""Fit the fixed-history Isolation Graph with chunked chronological replay."""
import zlib
from types import SimpleNamespace

import numpy as np
import torch
from m1_fixed_preprocessing import adapter
from m2_isolation_graph import FlatTreeForest, IsolationTreeForest, IsolationGraphTGN
from m2_isolation_native_training import blocks, fit_block, by_relation, logits, blend
from run_m2_isolation_native import chunk_features


def prepare(s, testing):
    prep, marker = adapter(s)
    last = np.full(s.nodes*len(s.index.names), -1, np.int64)
    stages = []
    parts = [[] for _ in s.index.names]
    intervals = [(0,s.stop), (s.stop,s.test)]
    if testing:
        intervals.append((s.test,s.end))
    for start,end in intervals:
        stage = []
        for lo,hi,block in blocks(s,start,end,last,True):
            features = chunk_features(s,prep,marker,lo,hi)
            raw = features.raw_values
            if lo == 0:
                schema = features
                count = np.zeros(raw.shape[1], np.int64)
                sums = np.zeros_like(count, dtype=np.float64)
                squares = sums.copy()
            if features.names != schema.names:
                raise ValueError("Feature columns changed during replay")
            if start == 0:
                rel = s.rel[lo:hi]
                for r in np.unique(rel):
                    parts[r].append(zlib.compress(raw[rel == r].tobytes(), 1))
                valid = np.isfinite(raw)
                x = np.where(valid,raw,0)
                count += valid.sum(axis=0)
                sums += x.sum(axis=0,dtype=np.float64)
                squares += np.square(x,dtype=np.float64).sum(axis=0)
            stage.append((lo, block, zlib.compress(raw.tobytes(),1),
                          zlib.compress(features.focal_attrs.tobytes(),1)))
        stages.append(stage)
    mean = sums / np.maximum(count,1)
    sd = np.sqrt(np.maximum(0,squares / np.maximum(count,1)-mean**2))
    mean, sd = mean.astype('f'), np.where(sd>1e-4,sd,1).astype('f')
    width, focal_width = schema.n_features, schema.focal_attrs.shape[1]
    return stages, parts, schema, mean, sd


def candidates(s, r_on, seed, settings, testing, cross_weight):
    prepared = prepare(s, testing)
    return fit_prepared(s, r_on, seed, settings, testing, cross_weight, prepared)


def fit_prepared(s, r_on, seed, settings, testing, cross_weight, prepared, checkpoints=None):
    stages, parts, schema, mean, sd = prepared
    stages = stages[:3 if testing else 2]
    width, focal_width = schema.n_features, schema.focal_attrs.shape[1]
    forests = []
    rng = np.random.default_rng(seed + (10000 if r_on else 0))
    for r, chunks in enumerate(parts):
        raw = np.empty((np.count_nonzero(s.rel[:s.stop] == r),width),np.float32)
        offset = 0
        for chunk in chunks:
            values = np.frombuffer(zlib.decompress(chunk),np.float32).reshape(-1,width)
            raw[offset:offset+len(values)] = values
            offset += len(values)
        forests.append(FlatTreeForest.fit(r,raw,np.isfinite(raw),np.arange(len(raw)),schema.q_ord[r],
                                          schema.q_cross[r],trees=64,psi=256,max_depth=8,use_cross=r_on,rng=rng))
        del raw
    forest = IsolationTreeForest(tuple(forests))
    torch.manual_seed(seed)
    model = IsolationGraphTGN(len(s.index.names),s.actions,focal_width,width,
                              tuple(f.n_internal for f in forests),schema.rel_cols)
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    weight = cross_weight if r_on else 0.
    scores = {}
    restoring = testing and checkpoints is not None
    epochs = settings if restoring else range(1, max(settings)+1)
    for epoch in epochs:
        state = torch.zeros(s.nodes,len(forests),model.hidden)
        if restoring:
            model.load_state_dict(torch.load(checkpoints/f"epoch-{epoch}.pt", weights_only=True))
        else:
            model.train()
            for lo,block,rb,fb in stages[0]:
                raw = np.frombuffer(zlib.decompress(rb),np.float32).reshape(-1,width)
                focal = np.frombuffer(zlib.decompress(fb),np.float32).reshape(-1,focal_width)
                fit_block(model,state,block,SimpleNamespace(events=s.events,first=lo),forest,raw,focal,mean,sd,opt,r_on)
            if epoch not in settings:
                continue
            if checkpoints is not None:
                torch.save(model.state_dict(), checkpoints/f"epoch-{epoch}.pt")
        model.eval()
        state.zero_()
        result = []
        with torch.no_grad():
            for stage_no,stage in enumerate(stages):
                scoring = stage_no == len(stages)-1
                for lo,block,rb,fb in stage:
                    upd,rows,mem = model.replay_waves(block,state,collect_targets=scoring)
                    state.index_copy_(0,block.nodes,upd)
                    if not scoring:
                        continue
                    raw = np.frombuffer(zlib.decompress(rb),np.float32).reshape(-1,width)
                    focal = np.frombuffer(zlib.decompress(fb),np.float32).reshape(-1,focal_width)
                    ordinary = np.zeros(len(raw))
                    cross = np.full(len(raw),np.nan)
                    for loc,sel,r,tr in by_relation(rows.numpy(),s.rel,forest,raw,lo):
                        pred = logits(model,r,tr,sel,raw,focal,mem[loc],mean,sd).numpy()
                        pr = 1/(1+np.exp(-np.clip(pred,-30,30)))
                        surprise = -np.log(np.clip(np.where(tr.branches>=.5,pr,1-pr),1e-6,1-1e-6))
                        for dest, mask in ((ordinary,tr.valid & ~tr.is_cross),(cross,tr.valid & tr.is_cross)):
                            w = mask/(1+tr.depths)
                            den = w.sum((1,2))
                            ok = den>0
                            dest[sel[ok]] = (w*surprise).sum((1,2))[ok]/den[ok]
                    result.append(blend(ordinary,cross,weight))
        scores[epoch] = np.concatenate(result)
    return scores, dict(cross_weight=weight)
