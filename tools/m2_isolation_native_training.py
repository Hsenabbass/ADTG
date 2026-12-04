"""Memory-bounded native replay with the merged branch loss and surprise score."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from matched_r_training import make_block
from m2_isolation_graph import IsolationGraphTGN
from file_context_baselines import dump
from file_context import sha256
from m1_native_samples import MANIFEST, ROOT, native_contract
from m1_native_samples import export_scores, metrics

WEIGHTS = (.5, .25, .75, 0., 1.)
EPOCHS = (1, 3, 5)


def blocks(sample, lo, hi, last, targets):
    times = sample.events[0]
    while lo < hi:
        end = min(lo+4096, hi)
        if end < hi:
            end = min(hi, int(times.searchsorted(times[end-1], side="right")))
        indices = np.arange(lo, end) if targets else np.full(end-lo, -1, np.int64)
        block = make_block((*[v[lo:end] for v in sample.events[:-1]], indices), sample.nodes,
                           len(sample.index.names), sample.actions, last, 0, None, time_scale=sample.time_scale)
        yield lo, end, block
        lo = end


def by_relation(rows, kinds, forest, raw, start):
    for r in np.unique(kinds[rows]):
        rr = np.flatnonzero(kinds[rows] == r)
        for a in range(0, len(rr), 160):
            loc = rr[a:a+160]
            selection = rows[loc] - start
            values = raw[selection]
            trace = forest.forests[r].trace_paths(values, np.isfinite(values))
            yield loc, selection, int(r), trace


def logits(model, r, trace, selection, raw, focal, mem, mean, std):
    vals = raw[selection]
    available = np.isfinite(vals)
    x = np.clip(np.where(available, (vals-mean)/std, 0.), -10, 10)
    roles = tuple(np.unique(trace.mask_rels[trace.valid]).tolist())
    return model.predict_traced_logits(r, torch.from_numpy(focal[selection]), mem,
            torch.from_numpy(x), torch.from_numpy(available.astype(np.float32)), torch.from_numpy(trace.node_ids),
            torch.from_numpy(trace.mask_rels), torch.from_numpy(trace.valid), needed_roles=roles)


def fit_block(model, state, block, sample, forest, raw, focal, mean, std, optimizer, use_r=True):
    upd, rows_t, mem = model.replay_waves(block, state, collect_targets=True)
    rows = rows_t.numpy()
    # Accumulate readout gradients in microbatches, then backpropagate through the shared memory pass once.
    counts = np.zeros(2,dtype=int)
    chunks = []
    for loc, sel, r, tr in by_relation(rows, sample.events[1], forest, raw, sample.first):
        counts[0] += (tr.valid & ~tr.is_cross).sum()
        counts[1] += (tr.valid & tr.is_cross).sum()
        chunks.append((loc, sel, r, tr))
    optimizer.zero_grad(set_to_none=True)
    proxy = mem.detach().requires_grad_(True)
    for loc, sel, r, tr in chunks:
        if not tr.valid.any():
            continue
        pred = logits(model, r, tr, sel, raw, focal, proxy[loc], mean, std)
        target = torch.from_numpy(tr.branches)
        loss = pred.new_zeros(())
        for group, mask in enumerate((tr.valid & ~tr.is_cross, tr.valid & tr.is_cross)):
            if mask.any():
                m = torch.from_numpy(mask)
                loss = loss + (.5 if use_r else 1.) * F.binary_cross_entropy_with_logits(pred[m], target[m], reduction="sum") / int(counts[group])
        loss.backward()
    if counts.sum():
        if mem.requires_grad and proxy.grad is not None:
            mem.backward(proxy.grad)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
    state.index_copy_(0, block.nodes, upd.detach())


def blend(ord_score, r_score, weight):
    return np.where(np.isfinite(r_score), (1-weight)*ord_score + weight*r_score, ord_score)


def tuning_population(sample, labels, fit, test):
    if sample.dataset != "atlas":
        return labels, lambda s:s
    src, dst = sample.events[3][fit:test], sample.events[4][fit:test]
    seen, inverse = np.unique(np.r_[src, dst], return_inverse=True)
    def aggregate(scores):
        node = np.full(len(seen), -np.inf)
        for ids in np.split(inverse,2):
            np.maximum.at(node, ids, scores)
        return node
    return labels[seen], aggregate


def train(sample, labels, cuts, prep, marker, chunk_features, schema, raw, focal, mean, std, forest, out, started, use_r=True):
    fit, graph, cal = cuts
    seed = 42
    truth, aggregate = tuning_population(sample,labels,fit,sample.test)
    grid = []
    weights = WEIGHTS if use_r else (0.,)
    default_weight = .5 if use_r else 0.
    sample_contract = native_contract(sample.dataset)["sample"]
    contract = dict(sample=sample_contract, stages=[sample.first,fit,graph,cal,sample.test,sample.end],
                    seed=seed, trees=64, psi=256, epochs=list(EPOCHS), learning_rate=.003, use_r=use_r, train_cross_weight=default_weight,
                    block_size=4096, score_cross_weights=list(weights), tuning_rows=[fit,sample.test],
                    tuning_unit="node" if sample.dataset=="atlas" else "event", tuning_units=len(truth),
                    tuning_positives=int(truth.sum()), selection="maximum earlier AUROC; ties favor the default score weight then epoch 5; without both classes use the default",
                    sources={str(p.relative_to(ROOT)): sha256(p) for p in (
                        Path(__file__).resolve(), MANIFEST, ROOT / "tools/run_m2_isolation_native.py",
                        ROOT / "tools/m2_isolation_graph.py", ROOT / "tools/m2_native_validator_training.py",
                        ROOT / "tools/m1_native_samples.py", ROOT / "tools/m1_fixed_preprocessing.py",
                    )})
    dump(out/"contract.json",contract)
    print(f"Tuning on {int(truth.sum())}/{len(truth)} positive {contract['tuning_unit']}s",flush=True)
    torch.manual_seed(seed)
    model = IsolationGraphTGN(len(schema.relation_names),sample.actions,focal.shape[1],raw.shape[1],
                              tuple(f.n_internal for f in forest.forests),schema.rel_cols)
    opt = torch.optim.Adam(model.parameters(),lr=.003)
    last = np.full(sample.nodes*len(schema.relation_names),-1,np.int64)
    warm = list(blocks(sample,0,sample.first,last,False))
    train = list(blocks(sample,sample.first,fit,last,True))
    calibration = list(blocks(sample,fit,sample.test,last,True))
    cal_raw = []
    for lo,hi,_ in calibration:
        batch = chunk_features(sample,prep,marker,lo,hi)
        assert batch.names == schema.names
        cal_raw.append((batch.raw_values,batch.focal_attrs))
    def score(model,state, stages, cached=None):
        ordinary, cross = [],[]
        with torch.no_grad():
            for k,(lo,hi,block) in enumerate(stages):
                upd, rows, mem=model.replay_waves(block,state,collect_targets=True)
                state.index_copy_(0,block.nodes,upd)
                if cached is None:
                    batch=chunk_features(sample,prep,marker,lo,hi)
                    assert batch.names==schema.names
                    x,fc=batch.raw_values,batch.focal_attrs
                else:
                    x,fc=cached[k]
                so,sr = np.full(hi-lo,np.nan),np.full(hi-lo,np.nan)
                for loc,sel,r,tr in by_relation(rows.numpy(),sample.events[1],forest,x,lo):
                    pred=logits(model,r,tr,sel,x,fc,mem[loc],mean,std).numpy()
                    pr=1./(1.+np.exp(-np.clip(pred,-30.,30.)))
                    surprise=-np.log(np.clip(np.where(tr.branches>=.5,pr,1.-pr),1e-6,1-1e-6))
                    for dest,mask,missing in ((so,tr.valid & ~tr.is_cross,0.),(sr,tr.valid & tr.is_cross,np.nan)):
                        w=mask/(1.+tr.depths)
                        denom=w.sum((1,2))
                        dest[sel]=np.where(denom>0,(w*surprise).sum((1,2))/np.maximum(1e-6,denom),missing)
                assert np.isfinite(so).all()
                ordinary.append(so)
                cross.append(sr)
        return np.concatenate(ordinary),np.concatenate(cross)
    @torch.no_grad()
    def prefix(stages, state):
        for _,_,block in stages:
            upd,_,_ = model.replay_waves(block,state,collect_targets=False)
            state.index_copy_(0,block.nodes,upd)
    best=None
    for epoch in range(1,6):
        t=perf_counter()
        state=torch.zeros(sample.shape)
        prefix(warm,state)
        model.train()
        for _,_,block in train:
            fit_block(model,state,block,sample,forest,raw,focal,mean,std,opt,use_r)
        if epoch in EPOCHS:
            model.eval()
            state=torch.zeros(sample.shape)
            prefix(warm,state)
            prefix(train,state)
            so,sr=score(model,state,calibration,cal_raw)
            for weight in weights:
                candidate=blend(so,sr,weight)
                auc=float(roc_auc_score(truth,aggregate(candidate))) if np.unique(truth).size==2 else None
                key=(auc if auc is not None else 0.,-abs(weight-default_weight),-abs(epoch-5))
                grid.append(dict(epoch=epoch,weight=weight,auroc=auc))
                if best is None or key>best[0]:
                    best=(key,epoch,weight)
                    torch.save(model.state_dict(),out/"selected.pt")
                    np.save(out/"selected-reference.npy", candidate)
            if epoch==5:
                torch.save(model.state_dict(),out/"default.pt")
                np.save(out/"default-reference.npy", blend(so,sr,default_weight))
        print(f"{sample.dataset}: epoch {epoch}/5 complete in {perf_counter()-t:.1f}s",flush=True)
    _,epoch,weight=best
    dump(out/"selection.json",dict(epoch=epoch,cross_weight=weight,grid=grid))
    del cal_raw
    def evaluate(epoch_path):
        model.load_state_dict(torch.load(epoch_path,map_location="cpu",weights_only=True))
        model.eval()
        state=torch.zeros(sample.shape)
        for stages in (warm,train,calibration):
            prefix(stages,state)
        return score(model,state,blocks(sample,sample.test,sample.end,last.copy(),True))
    so,sr=evaluate(out/"selected.pt")
    selected=export_scores(sample,blend(so,sr,weight))
    if epoch!=5:
        so,sr=evaluate(out/"default.pt")
    default=export_scores(sample,blend(so,sr,default_weight))
    np.savez_compressed(out/"scores.npz",selected=selected,default=default)
    result=dict(selected=metrics(sample,selected),default=metrics(sample,default),
                selected_epoch=epoch,cross_weight=weight,score_sha256=sha256(out/"scores.npz"),seconds=perf_counter()-started)
    dump(out/"result.json",result)
