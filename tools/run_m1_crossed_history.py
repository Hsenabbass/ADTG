#!/usr/bin/env python3
"""Compare a crossed-history loss with matched ordinary heads on frozen graph embeddings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from file_context import DAY, HOUR, sha256
from file_context_baselines import dump, selected_queue
from file_context_matched_r import digest
from file_context_order import ACTIONS
from m1_theia_graph import MillisecondHistory, make_model as provenance_model
from m1_cert_learned import history, inputs, make_model
from prepare_m1_splits import MARKS
from run_m1_baselines import load_fold
from run_m1_guarded_r import BUDGET, MODELS, ROOT, read, state_for
import run_m1_spedia as spedia

SEED = 42
EPOCHS = 8
BATCH = 1024
ENCODE_BATCH = 200
HIDDEN = 24
R_WEIGHT = .5
LEARNING_RATE = .001


def queries(sample, rows, times):
    result = sample.query.take(rows)
    return replace(result, time=times)


@dataclass
class History:
    query: object
    layers: tuple
    ticks: int
    count: np.ndarray
    last: np.ndarray

    @classmethod
    def build(cls, sample, query):
        layers = tuple(sample.index.relations.values())
        shape = (len(query.time), len(layers), 3)
        count = np.zeros(shape, dtype=np.int32)
        last = np.full(shape, -1, dtype=np.int64)
        for relation, layer in enumerate(layers):
            keys = layer.keys(query)
            for scope, (key, index) in enumerate(zip(keys, layer.scopes, strict=True)):
                first, stop = index.bounds(key, query.time)
                count[:, relation, scope] = stop - first
                valid = stop > first
                last[valid, relation, scope] = layer.time[index.rows[stop[valid]-1]]
        if np.any((last >= 0) & (last >= query.time[:,None,None])):
            raise ValueError("A history contains an event at or after its cutoff")
        return cls(query, layers, sample.time_scale, count, last)

    def context(self, target, rows=None):
        if rows is None:
            rows = np.arange(len(self.query.time))
        n_types = len(self.layers)
        clock = self.query.time[rows]
        available = np.arange(n_types)[None, :] != target[:, None]
        supported_pair = (self.count[rows, :, 2] > 0) & available
        supported_ends = (self.count[rows, :, :2] > 0).all(axis=2) & available
        via_pair = supported_pair.any(axis=1)
        eligible = np.where(via_pair[:,None], supported_pair, supported_ends)
        last = np.where(via_pair[:,None], self.last[rows,:,2], self.last[rows,:,:2].min(axis=2))
        chosen = np.where(eligible, last, -1).argmax(axis=1)
        has = eligible.any(axis=1)
        level = np.where(has, np.where(via_pair, 2, 1), 0)

        windows = (HOUR, DAY, 7*DAY, 28*DAY) if self.ticks == 1 else (60, 300, HOUR, 4*HOUR)
        features = np.zeros((len(rows), 1 + n_types + 21), dtype=np.float32)
        features[:, 0] = has
        features[np.flatnonzero(has), 1 + chosen[has]] = 1
        count = self.count[rows, chosen]
        stamps = self.last[rows, chosen]
        base = 1 + n_types
        features[:, base:base+3] = np.log1p(count) / 12
        features[:, base+3:base+6] = np.where(stamps >= 0, np.log1p((clock[:, None]-stamps)/self.ticks)/16, 0)
        features[:, base+6:base+9] = stamps >= 0
        for j in np.unique(chosen[has]):
            take = np.flatnonzero(has & (chosen == j))
            query = self.query.take(rows[take])
            layer = self.layers[j]
            for scope, (key, index) in enumerate(zip(layer.keys(query), layer.scopes, strict=True)):
                first, before = index.bounds(key, query.time)
                for w, seconds in enumerate(windows):
                    earlier = index.index.before(key, query.time-seconds*self.ticks, first)
                    features[take, base+9+w*3+scope] = np.log1p(before-first-earlier)/12
        features[~has] = 0
        # Match coarse support, using the pair or the less-recent endpoint on each side.
        matching_count = np.where(via_pair, count[:, 2], count[:, :2].min(axis=1))
        age = np.maximum(0, clock-last[np.arange(len(rows)), chosen]) // self.ticks
        return features, chosen, level, np.floor(np.log2(1+matching_count)).astype(int), np.floor(np.log2(1+age)).astype(int)


def ordinary_contrasts(sample, mark, rng):
    time = sample.events[0]
    fitting = np.arange(sample.first, sample.stop)
    stop = np.searchsorted(time, time[fitting])
    pool = (rng.random((len(fitting), 12)) * stop[:,None]).astype(np.int64)
    changed = (stop[:,None] > 0) & (mark[pool] != mark[fitting,None])
    keep = np.flatnonzero(changed.any(axis=1))
    pivots = pool[keep, changed[keep].argmax(axis=1)]
    left = fitting[keep]
    assert np.all(time[pivots] < time[left]) and np.all(mark[pivots] != mark[left])
    return left, pivots


def crossed_pairs(sample, mark, rows, rng):
    time, relation, _, source, target, _ = sample.events
    width = (HOUR if sample.time_scale == 1 else 300) * sample.time_scale
    if not len(rows):
        raise ValueError("Expected a nonempty period for crossed histories")
    cut = time[rows] // width * width
    # The same captured interval supplies both sides, including the first partial bucket.
    cut = np.maximum(cut, time[0])
    bank = History.build(sample, queries(sample, rows, cut))
    vector, other, supported, volume, age = bank.context(relation[rows])
    del bank
    candidate = np.flatnonzero(supported)
    type_key = (np.zeros(len(rows), dtype=int) if sample.native is None else
                (sample.native.node_types[sample.native.source[rows]] + 1) * (int(sample.native.node_types.max())+2) +
                sample.native.node_types[sample.native.target[rows]] + 1)
    group = np.column_stack((cut, mark[rows], other, supported, volume, age // 2, type_key))
    if not len(candidate):
        return np.empty((0, 2), dtype=np.int64), vector, cut
    shuffled = rng.permutation(candidate)
    distinct_keys = np.column_stack((group, source[rows], target[rows]))
    _, picks = np.unique(distinct_keys[shuffled], axis=0, return_index=True)
    candidates = shuffled[np.sort(picks)]
    sorter = np.lexsort(tuple(group[candidates, k] for k in reversed(range(group.shape[1]))))
    ranked = candidates[sorter]
    stops = np.r_[0, 1+np.flatnonzero(np.any(np.diff(group[ranked], axis=0), axis=1)), len(ranked)]
    pairs = []
    for lo, hi in zip(stops[:-1], stops[1:], strict=True):
        batch = ranked[lo:hi]
        if len(batch) >= 2:
            pairs.append(batch[:len(batch)//2*2].reshape(-1,2))
    pair = np.concatenate(pairs, axis=0) if pairs else np.empty((0,2), dtype=np.int64)
    if len(pair):
        a, b = pair.T
        pair = pair[np.any(vector[a] != vector[b], axis=1)]
        a, b = pair.T
        assert len(np.unique(pair)) == pair.size
        assert np.all(group[a] == group[b])
        assert np.all((source[rows[a]] != source[rows[b]]) | (target[rows[a]] != target[rows[b]]))
        assert np.all(other[a] != relation[rows[a]])
        assert np.all(cut[a] <= np.minimum(time[rows[a]], time[rows[b]]))
    return pair, vector, cut


def encoder_inputs(sample, name, original, checkpoints):
    if sample.native is None:
        frame, actions, mark_columns = original
        src, dst, time, nodes, marks = inputs(frame, sample.events[0], action_schema=actions, mark_columns=mark_columns)
        network = make_model(name, nodes, marks, history(src, dst, time, len(src)))
        checkpoint, selected, expected = checkpoints[name]
    else:
        root = ROOT / f"runs/m1-{sample.dataset}-v1"
        contract = read(root / "contract.json")
        all_types = contract["syscalls" if sample.dataset == "theia" else "operations"]
        name_path = root / f"{name.lower()}-off"
        selected = read(name_path / "result.json")["selected_epoch"]
        checkpoint = name_path / f"epoch-{selected}.pt"
        expected = None
        lookup = np.array([all_types.index(value)+1 for value in sample.index.names])
        codes = np.r_[0, lookup[sample.events[1]]]
        src, dst, time = sample.native.source+1, sample.native.target+1, sample.native.time
        supported = replace(sample.native, source=src, target=dst)
        network = provenance_model(name, MillisecondHistory(supported), codes, len(all_types))
    network.load_state_dict(state_for(checkpoint, selected, expected))
    network.requires_grad_(False).eval()
    return network[0], src, dst, time, checkpoint


def bipartite_inputs(sample, canonical, cert, spedia_path):
    if sample.dataset == "cert":
        record = read(cert / "manifest.json")["pairs"]["october"]
        frame, clock, _, stop = load_fold(cert, record)
        begin = len(frame)-sample.end
        assert begin+sample.test == stop and np.array_equal(clock[begin:], sample.events[0])
        original = frame.iloc[begin:], ACTIONS, MARKS
        models = canonical["cert"]["models"]
        records = {name:models[f"{name} R-off"]["folds"]["october"] for name in MODELS}
    else:
        frame, actions, _ = spedia.load_observations(spedia_path)
        original = frame, actions, ()
        models = canonical["spedia"]["models"]
        records = {name:models[f"{name} R-off"] for name in MODELS}
    checkpoints = {}
    for name, row in records.items():
        directory = (ROOT / row["score_file"]).parent
        fit = read(directory / "fit.json")
        checkpoints[name]=(directory/"checkpoint.pt", fit.get("selected_epoch", 10), fit["checkpoint_sha256"])
    return original, checkpoints


@torch.inference_mode()
def cache_embeddings(sample, name, original, checkpoints):
    model, src, dst, time, checkpoint = encoder_inputs(sample, name, original, checkpoints)
    matrix = np.empty((sample.end, 120 if name=="GraphMixer" else 100), dtype=np.float32)
    options = {"num_neighbors":20, "time_gap":2000} if name=="GraphMixer" else {}
    for lo in range(sample.first, sample.end, ENCODE_BATCH):
        hi = min(lo+ENCODE_BATCH, sample.end)
        left,right = model.compute_src_dst_node_temporal_embeddings(src[lo:hi],dst[lo:hi],time[lo:hi],**options)
        matrix[lo:hi] = torch.cat((left,right),dim=1).numpy()
    matrix[:sample.first] = 0
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite frozen encoder output")
    return matrix, checkpoint


class Scorer(nn.Module):
    def __init__(self, focal, context):
        super().__init__()
        self.focal = nn.Sequential(nn.Linear(focal,HIDDEN),nn.ReLU(),nn.Linear(HIDDEN,HIDDEN))
        self.history = nn.Sequential(nn.Linear(context,HIDDEN),nn.ReLU(),nn.Linear(HIDDEN,HIDDEN))
        self.local = nn.Linear(HIDDEN,1)
        self.context = nn.Linear(HIDDEN,1,bias=False)

    def factors(self, a, b):
        return self.focal(a), self.history(b) * b[:, :1]

    def forward(self, a, b):
        x,h = self.factors(a,b)
        return (self.local(x)+self.context(h)).squeeze(1) + (x*h).sum(1)/np.sqrt(HIDDEN)

    def margin(self, a, b, c, d):
        fa,hc = self.factors(a,c)
        fb,hd = self.factors(b,d)
        # s(A,c) + s(B,d) - s(A,d) - s(B,c), with additive terms canceled exactly.
        return ((fa-fb)*(hc-hd)).sum(1)/np.sqrt(HIDDEN)


@dataclass
class Task:
    left: np.ndarray
    donor: np.ndarray
    positive: torch.Tensor
    negative: torch.Tensor
    pair: np.ndarray
    crossed: torch.Tensor
    held: np.ndarray
    held_context: torch.Tensor
    local: torch.Tensor
    mark: torch.Tensor
    clock: torch.Tensor

    def focal(self, rows, mark_rows=None):
        if mark_rows is None:
            mark_rows = rows
        return torch.cat((self.local[rows], self.clock[rows], self.mark[mark_rows]),dim=1)


def fit_head(net, task, output, use_r, sample):
    initial = digest(*(x.detach().numpy() for x in net.state_dict().values()))
    optimizer = torch.optim.AdamW(net.parameters(),lr=LEARNING_RATE,weight_decay=.001)
    rng = np.random.default_rng(SEED)
    trace = []
    schedule = []
    n_train, n_pairs = len(task.left), len(task.pair)
    steps = (n_train+BATCH-1)//BATCH
    for epoch in range(1,EPOCHS+1):
        ordinary = rng.permutation(n_train)
        pairs = rng.permutation(n_pairs)
        schedule.append(digest(ordinary, pairs))
        accumulation = np.zeros(2)
        fit_wins = 0
        for ix, aux in zip(np.array_split(ordinary,steps),np.array_split(pairs,steps),strict=True):
            rows, marks = task.left[ix], task.donor[ix]
            real = net(task.focal(rows),task.positive[rows])
            invented = net(task.focal(rows,marks),task.negative[ix])
            ordinary_loss = (F.softplus(-real)+F.softplus(invented)).mean()
            loss = ordinary_loss
            accumulation[0] += float(ordinary_loss.detach())*len(ix)
            if use_r and len(aux):
                a,b = task.pair[aux].T
                margin = net.margin(task.focal(a+sample.first),task.focal(b+sample.first),
                                    task.crossed[a],task.crossed[b])
                current = F.softplus(-margin).sum()
                loss = loss + R_WEIGHT*current/len(ix)
                accumulation[1] += float(current.detach())
                fit_wins += int((margin.detach()>0).sum())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        trace.append({"epoch":epoch,"ordinary":float(accumulation[0]/n_train),
                      "cross":float(accumulation[1]/n_pairs) if use_r and n_pairs else None,
                      "cross_fit_fraction":fit_wins/n_pairs if use_r and n_pairs else None})

    @torch.inference_mode()
    def evaluate(model):
        model.eval()
        result = []
        for lo in range(sample.test,sample.end,BATCH):
            rows = np.arange(lo,min(lo+BATCH,sample.end))
            result.append(-model(task.focal(rows),task.positive[rows]).numpy())
        swaps = []
        for lo in range(0,len(task.held),BATCH):
            a,b = task.held[lo:lo+BATCH].T
            swaps.append(model.margin(task.focal(a+sample.test),task.focal(b+sample.test),
                                      task.held_context[a],task.held_context[b]).numpy())
        return np.concatenate(result), np.concatenate(swaps) if swaps else np.array([])

    path = output / "head.pt"
    torch.save(net.state_dict(),path)
    scores,pairs = evaluate(net)
    loaded = deepcopy(net)
    loaded.load_state_dict(torch.load(path,weights_only=True))
    copy_scores,copy_pairs = evaluate(loaded)
    np.testing.assert_array_equal(scores,copy_scores)
    np.testing.assert_array_equal(pairs,copy_pairs)
    exported = np.empty_like(scores)
    exported[sample.order[sample.test:]-sample.test] = scores
    np.save(output/"scores.npy",exported,allow_pickle=False)
    return {"initialization_sha256":initial,"head_sha256":sha256(path),"trace":trace,"schedule":schedule,
            "score_sha256":sha256(output/"scores.npy"),"test_cross_pair_count":len(pairs),
            "test_cross_win_fraction":float((pairs>0).mean()) if len(pairs) else None}


def score_model(sample, name, original, checkpoints, context, output, spedia_frame, prior):
    output.mkdir()
    start = perf_counter()
    native, checkpoint = cache_embeddings(sample,name,original,checkpoints)
    print(sample.dataset,name,"cached frozen encoder outputs",flush=True)
    # Fixed training-prefix normalization is shared by all arms.
    fit = native[sample.first:sample.stop]
    center = fit.mean(axis=0)
    scale = np.maximum(fit.std(axis=0),1e-3)
    local = torch.from_numpy(np.clip((native-center)/scale,-8,8))
    task = replace(context,local=local)
    torch_seed = torch.Generator().manual_seed(SEED)
    net = Scorer(local.shape[1]+task.clock.shape[1]+task.mark.shape[1],task.positive.shape[1])
    with torch.no_grad():
        for layer in net.modules():
            if isinstance(layer,nn.Linear):
                nn.init.kaiming_uniform_(layer.weight,a=np.sqrt(5),generator=torch_seed)
                if layer.bias is not None:
                    width = layer.weight.shape[1]
                    nn.init.uniform_(layer.bias,-1/np.sqrt(width),1/np.sqrt(width),generator=torch_seed)
    copies = {"off":net,"on":deepcopy(net)}
    for key in copies:
        (output/key).mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={arm:pool.submit(fit_head,model,task,output/arm,arm=="on",sample) for arm,model in copies.items()}
        fits={arm:future.result() for arm,future in jobs.items()}
    assert fits["off"]["initialization_sha256"]==fits["on"]["initialization_sha256"]
    assert fits["off"]["schedule"]==fits["on"]["schedule"]
    result = {}
    for arm in copies:
        score = output/arm/"scores.npy"
        assert sha256(score)==fits[arm]["score_sha256"]
        values = np.load(score,allow_pickle=False)
        assert values.shape==(sample.end-sample.test,) and np.isfinite(values).all()
        result[arm]=sample.gold(values)
        if spedia_frame is not None:
            day, keys, flags=spedia_frame
            queue=selected_queue(values,day,keys,BUDGET)
            result[arm].update(event_hits=int(flags[queue].sum()),alerts=len(queue))
    old = prior[sample.dataset][name]["metrics"]["r_off"]
    dump(output/"results.json",{"metrics":result,"old_r_off":old,"fits":fits,
                                 "frozen_checkpoint":str(checkpoint.relative_to(ROOT)),
                                 "checkpoint_sha256":sha256(checkpoint),"seconds":perf_counter()-start,
                                 "embedding_sha256":digest(native)})
    print(sample.dataset,name,"matched scores saved",flush=True)


def run(ds, samples, old, output):
    sys.path.insert(0,str(samples))
    from runner import CERT, SPEDIA, new_sample

    sample=new_sample(ds)
    assert sample.contract()==read(samples/ds/"fixed/sample.json")
    output.mkdir()
    previous=read(old/"comparison.json")
    source=read(ROOT/"runs/m1-canonical-results-v2/results.json")
    original,checkpoint_maps = (bipartite_inputs(sample,source,CERT,SPEDIA) if sample.native is None
                                else (None,None))
    labels=sample.events[1]
    clock_dims=2 if sample.native is not None else 4
    raw_mark=sample.fields[:,clock_dims:].astype(np.float32,copy=False)
    mark=np.unique(raw_mark,axis=0,return_inverse=True)[1]
    left,donor=ordinary_contrasts(sample,mark,np.random.default_rng(SEED))
    if not len(left):
        raise ValueError("No ordinary alternatives available")
    entire=History.build(sample,sample.query)
    positive,*_=entire.context(labels)
    negative,*_=entire.context(labels[donor],left)
    del entire
    pair,crossed,cut=crossed_pairs(sample,mark,np.arange(sample.first,sample.stop),np.random.default_rng(SEED+1))
    held,held_context,_=crossed_pairs(sample,mark,np.arange(sample.test,sample.end),np.random.default_rng(SEED+2))
    if not len(pair):
        raise ValueError("No crossed-history pairs available for fitting")
    dump(output/"contract.json",{"sample":sample.contract(),"ordinary_pairs":len(left),
         "crossed_pairs":len(pair),"crossed_pairs_by_focal_relation":np.bincount(labels[sample.first+pair[:,0]],
             minlength=len(sample.index.names)).tolist(),"evaluation_crossed_pairs":len(held),
         "pairs_sha256":digest(left,donor,pair,cut,held),"seed":SEED,"epochs":EPOCHS,"r_weight":R_WEIGHT,
         "ordinary_corruption":"earlier differing focal mark; same native encoder input",
         "common_cutoff_ticks":(HOUR if sample.time_scale==1 else 300)*sample.time_scale})
    context=Task(left,donor,torch.from_numpy(positive),torch.from_numpy(negative),pair,torch.from_numpy(crossed),
                 held,torch.from_numpy(held_context),None,torch.from_numpy(raw_mark),
                 torch.from_numpy(sample.fields[:,:clock_dims]))
    spedia_frame=None
    if ds=="spedia":
        frame=original[0].iloc[sample.test:]
        spedia_frame=frame.time.to_numpy()//DAY,frame.id.to_numpy(),spedia.labels_for(SPEDIA,frame.id)
    print(ds,f"prepared {len(left):,} ordinary and {len(pair):,} crossed pairs",flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(score_model,sample,name,original,checkpoint_maps,context,output/name.lower(),
                          spedia_frame,previous) for name in MODELS]
        for job in jobs:
            job.result()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=("cert","spedia","theia","atlas"))
    parser.add_argument("--samples",type=Path,default=ROOT/"runs/m1-fixed-preprocessing-comparison-v1")
    parser.add_argument("--previous",type=Path,default=ROOT/"runs/m1-guarded-r-v1")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.dataset,args.samples.resolve(),args.previous.resolve(),args.output.resolve())
