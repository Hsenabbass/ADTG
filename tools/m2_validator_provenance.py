"""Stream context and temporal validators over the pinned THEIA and ATLAS test populations."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from file_context import sha256
from file_context_baselines import dump
from m2_preprocessing import FAMILIES, Mark, Settings, TypedPreprocessing
from m2_validator_neighbors import fit_coordinates, transform_coordinates
from m2_validator_review import calibrated
from m2_validator_transitions import conditional,fit_profile,predecessor
from run_m1_theia import END, VALIDATION, TEST, metrics
from run_m2_preprocessing import FEATURE_BATCH, ROOT, require_run_path
from typed_evidence import Query


def build(root, stage, dataset, neighbors=False, profiles=False,reference_rows=400_000,extend_fit=False,profile_seed=42,
          service_widths=(), *, return_profile_stream=False, subset_score=None):
    if return_profile_stream and (not profiles or service_widths):
        raise ValueError("A profile replay requires profile fitting and the ordinary score schedule")
    began=perf_counter()
    if dataset == "atlas":
        import duckdb
        from run_m1_atlas import NODE_ROWS
        original = ROOT/"runs/m1-atlas-v1"
        contract = json.loads((original/"contract.json").read_text())
        for name,digest in contract["dataset_sha256"].items():
            if not name.startswith("ground_truth/") and sha256(root/name) != digest:
                raise ValueError("ATLAS observation input changed")
        with duckdb.connect(config={"threads":1}) as db:
            for table in ("event_table",*(f"{k}_node_table" for k in NODE_ROWS)):
                db.read_parquet([str(p) for p in sorted((root/table).glob("*.parquet"))]).create_view(table)
            node_query = " UNION ALL ".join(f"SELECT index_id, {i} AS kind FROM {n}_node_table"
                                           for i,n in enumerate(NODE_ROWS))
            types = db.execute(f"SELECT kind FROM ({node_query}) n ORDER BY index_id").fetchnumpy()["kind"]
            observed = db.execute("SELECT timestamp_rec // 1000000 AS time, "
                "CAST(src_index_id AS INTEGER) AS src, CAST(dst_index_id AS INTEGER) AS dst, operation AS syscall "
                "FROM event_table ORDER BY timestamp_rec, lower(event_uuid), event_uuid").fetchdf()
        _,validation_start,test_start,end = contract["split"]["boundaries"]
        operations=contract["operations"]
        release_hash=sha256(original/"contract.json")
    else:
        original=ROOT/"runs/m1-theia-v1"
        contract=json.loads((original/"contract.json").read_text())
        edge=root/"edges.csv"
        nodes=root/"attributed_nodes.csv"
        if sha256(edge)!=contract["edge_csv_sha256"] or sha256(nodes)!=contract["node_csv_sha256"]:
            raise ValueError("THEIA export changed")
        observed=pd.read_csv(edge,usecols=["src","dst","syscall","time"],
                             dtype={"src":"int32","dst":"int32","syscall":"int8"})
        types=pd.read_csv(nodes,usecols=["type"],dtype="int8").type.to_numpy()
        validation_start,test_start,end=VALIDATION,TEST,END
        operations=contract["syscalls"]
        release_hash=contract["edge_csv_sha256"]
    time=observed.time.to_numpy(dtype=np.int64)
    if len(time)!=end or np.any(np.diff(time)<0) or time[test_start-1]>=time[test_start]:
        raise ValueError("Pinned provenance chronological boundary changed")
    admitted=min(reference_rows,test_start-validation_start)
    start,first,cut=[int(np.searchsorted(time,time[test_start-k])) for k in (admitted,200_000,75_000)]
    if start<validation_start:
        raise ValueError("Validator reference crosses the upstream fitting boundary")
    observation_hours=(int(time[test_start])-int(time[start]))/3_600_000
    if extend_fit:
        first=int(np.searchsorted(time,time[start+200_000]))
    limit = end if subset_score is None else int(np.searchsorted(time, time[(test_start+end)//2], side="right"))
    observed=observed.iloc[start:limit]
    time=time[start:limit]
    first-=start
    cut-=start
    stop=test_start-start
    kinds=np.asarray(operations)
    rel=pd.Index(kinds).get_indexer(observed.syscall)
    if np.any(rel<0):
        raise ValueError("Observed operation is outside the declared schema")
    names=tuple(str(k) for k in kinds)
    src_ids,src=np.unique(observed.src,return_inverse=True)
    dst_ids,dst=np.unique(observed.dst,return_inverse=True)
    marks={"source_type":types[src_ids][src],"target_type":types[dst_ids][dst]}
    configs=[]
    for r,name in enumerate(names):
        for key,value in marks.items():
            vocab=tuple(np.unique(value[:first]).astype(int).tolist())
            configs.append(Mark(key,name,value[rel==r],vocab))
    # The model and validator share edge direction. The two-role feature view has separate namespaces.
    schema=SimpleNamespace(names=names,users=len(src_ids),hosts=len(dst_ids))
    events=(time,rel,rel,src,dst+schema.users,np.arange(len(src)))
    settings=Settings(int(time[0]),(60_000,300_000,3_600_000,14_400_000),ticks_per_second=1000,calendar=False)
    prep=TypedPreprocessing(schema,events,settings,configs)
    query=Query(time,src,dst)
    def families(pos):
        sel=pos if isinstance(pos,slice) else np.asarray(pos)
        columns,blocks=prep.summarize(query.take(sel),rel[sel],{key:v[sel] for key,v in marks.items()})
        features={key:arr for key,arr in zip(FAMILIES,blocks,strict=True) if key in ("context","temporal")}
        columns=columns[FAMILIES.index("context")]
        support=[i for i,k in enumerate(columns) if k.endswith(("reference_support","/available"))]
        features["support"]=features["context"][:,support]
        return features

    rng=np.random.default_rng(42)
    training=np.sort(rng.choice(np.arange(first,cut),size=min(32_768,cut-first),replace=False))
    if subset_score is not None:
        def features(rows):
            batch = families(rows)
            return np.column_stack((batch["temporal"], batch["context"]))
        return subset_score(features, training, first, cut, stop, time, rel, src, dst, len(names),
                            1000, np.arange(len(time)-stop), release_hash)
    fitting={}
    for i in range(0,len(training),FEATURE_BATCH):
        for family,x in families(training[i:i+FEATURE_BATCH]).items():
            fitting.setdefault(family,[]).append(x)
    forests={}
    for family,parts in fitting.items():
        x=np.concatenate(parts)
        avail=np.isfinite(x)
        valid=np.flatnonzero(avail.any(axis=0))
        val_cols=valid[np.nanstd(x[:,valid],axis=0)>1e-7]
        mask_cols=np.flatnonzero(avail.any(axis=0)&~avail.all(axis=0))
        def design(arr,v,m):
            return np.column_stack((np.nan_to_num(arr[:,v]),np.isfinite(arr[:,m]))).astype(np.float32,copy=False)
        model=IsolationForest(n_estimators=256,max_samples=1024,n_jobs=1,random_state=42)
        model.fit(design(x,val_cols,mask_cols))
        forests[family]=(model,val_cols,mask_cols)
    models={}
    mixtures={}
    if neighbors:
        # Match the CERT view, coordinate fit and fallback. Reuse the forest's reference sample.
        train=np.column_stack([np.concatenate(fitting[f]) for f in ("temporal","context")])
        for group in np.unique(rel[first if profiles else cut:]):
            subset=rel[training]==group
            if subset.sum()<128:
                subset=np.ones(len(training),dtype=bool)
            earlier=train[subset]
            transform=fit_coordinates(earlier)
            index=NearestNeighbors(n_neighbors=32,algorithm="brute",n_jobs=1)
            coordinates_fit=transform_coordinates(earlier,transform)
            index.fit(coordinates_fit)
            models[group]=(transform,index)
            if profiles:
                mixtures[group]=fit_profile(coordinates_fit,8,profile_seed)
    del fitting
    from m2_validator_service_times import ServiceReplay
    service={w:ServiceReplay(w,len(time)-stop,models) for w in service_widths}
    raw={f:np.empty(len(time)-cut) for f in forests}
    if neighbors:
        raw["neighbor"]=np.empty(len(time)-cut)
    states=np.empty(len(time)-first,dtype=int) if profiles else None
    if profiles:
        raw["emission"]=np.zeros(len(time)-cut)
    begins=([*range(first,cut,FEATURE_BATCH)] if profiles else [])+list(range(cut,len(time),FEATURE_BATCH))
    for j in begins:
        sl=slice(j,min(j+FEATURE_BATCH,cut if j<cut else len(time)))
        batch=families(sl)
        if j>=cut:
            for f,x in batch.items():
                model,v,m=forests[f]
                raw[f][j-cut:j-cut+len(x)]=-model.score_samples(design(x,v,m))
        if neighbors:
            features=np.column_stack([batch[f] for f in ("temporal","context")])
            if sl.stop>stop:
                offset=max(0,stop-j)
                for replay in service.values():
                    replay.push(time[sl][offset:],rel[sl][offset:],features[offset:])
            for group in np.unique(rel[sl]):
                mask=rel[sl]==group
                transform,index=models[group]
                points=transform_coordinates(features[mask],transform)
                positions=j+np.flatnonzero(mask)
                if j>=cut:
                    raw["neighbor"][positions-cut]=index.kneighbors(points)[0].mean(axis=1)
                if profiles:
                    mix=mixtures[group]
                    states[positions-first]=int(group)*8+mix.predict(points)
                    if j>=cut:
                        raw["emission"][positions-cut]=-mix.score_samples(points)/points.shape[1]
        if ((j-cut)//FEATURE_BATCH)%50==0:
            print("scored rows",j-cut,flush=True)
    prior=original/"adtg-tgn-on"
    fit=json.loads((prior/"result.json").read_text())
    ref_path=prior/"validation-scores.npy"
    test_path=prior/"test-scores.npy"
    if sha256(ref_path)!=fit["validation_sha256"] or sha256(test_path)!=fit["test_sha256"]:
        raise ValueError("Provenance upstream score digest changed")
    baseline=np.load(test_path)
    raw["tgn"]=np.r_[np.load(ref_path)[start+cut-validation_start:],baseline]
    if profiles:
        for label,key in (("source",src),("target",dst)):
            previous,age=predecessor(time[first:],key[first:],states)
            value,prior_value,_=conditional(cut-first,rel[first:],states,previous,age/1000,8,len(names))
            raw[label]=value[cut-first:]
            raw["profile_frequency"]=prior_value[cut-first:]
    boundary=stop-cut
    scored={"baseline":baseline}
    for f,x in raw.items():
        scored[f]=calibrated(x[:boundary],x[boundary:],rel[cut:stop],rel[stop:])
    if service:
        delays={}
        timing={}
        for w,replay in service.items():
            key=f"neighbor-service-{w}ms"
            timing[key]=replay.finish()
            scored[key]=calibrated(raw["neighbor"][:boundary],replay.values,rel[cut:stop],rel[stop:])
            delta=np.abs(scored[key]-scored["neighbor"])
            timing[key].update({"score_differences":int(np.count_nonzero(delta)),"max_score_delta":float(delta.max())})
            delays[key]=replay.delays
        path=stage/"service-delays.npz"
        np.savez_compressed(path,**delays)
        dump(stage/"service.json",{"policies":timing,"delays_sha256":sha256(path),
             "scope":"Single-worker model service on precomputed causal evidence; input preparation time excluded"})
    scored["context_temporal"]=(scored["context"]+scored["temporal"])*.5
    scored["anchor_context_temporal"]=(scored["context"]+scored["temporal"]+scored["tgn"])/3
    if profiles:
        from m2_validator_graph_review import review
        lanes={"both":(scored["source"]+scored["target"])/2,"frequency":scored["profile_frequency"]}
        ranked,_=review(scored["neighbor"],lanes,time[stop:]//1000,np.arange(len(baseline)))
        scored.update({k:v for k,v in ranked.items() if k in ("original","both-10","frequency-10")})
    if any(len(x)!=end-test_start or not np.isfinite(x).all() for x in scored.values()):
        raise ValueError("Incomplete provenance score arrays")
    if return_profile_stream:
        return {"time":time[first:], "relation":rel[first:], "source":src[first:], "target":dst[first:], "state":states,
                "source_rows":[start,start+first,start+cut,test_start,end], "data_sha256":release_hash,
                "scores":{k:scored[k] for k in ("baseline","neighbor","temporal","source","target","profile_frequency")}}
    np.savez_compressed(stage/"scores.npz",**scored)
    dump(stage/"freeze.json",{"dataset":dataset,"data_sha256":release_hash,
         "scores_sha256":sha256(stage/"scores.npz"),"upstream_test_sha256":fit["test_sha256"],
         "code_sha256":sha256(Path(__file__)),"preprocessing_sha256":sha256(Path(__file__).with_name("m2_preprocessing.py")),
         "source_rows":[start,start+first,start+cut,test_start,end],"fit_sample":len(training),"seed":42,
         "window_ms":list(settings.windows),"compact_pairs":prep.pair_keys is not None,
         "neighbors":neighbors,"profiles":profiles,"profile_seed":profile_seed,"observation_hours_before_test":observation_hours,
         "reference_rows_requested":reference_rows,"extended_fit":extend_fit,"seconds":perf_counter()-began})


def evaluate(root,out):
    freeze=json.loads((out/"freeze.json").read_text())
    path=out/"scores.npz"
    if sha256(path)!=freeze["scores_sha256"]:
        raise ValueError("Frozen scores changed")
    if freeze.get("dataset")=="atlas":
        from run_m1_atlas import read_export,atlas_metrics
        data,split,labels,_,hashes=read_export(root)
        contract=ROOT/"runs/m1-atlas-v1/contract.json"
        if sha256(contract)!=freeze["data_sha256"] or hashes!=json.loads(contract.read_text())["dataset_sha256"]:
            raise ValueError("ATLAS evaluation input changed")
        with np.load(path) as scores:
            results={k:atlas_metrics(data,split.boundaries[2],labels,scores[k]) for k in scores.files}
        dump(out/"results.json",results)
        return
    if sha256(root/"edges.csv")!=freeze["data_sha256"]:
        raise ValueError("THEIA scores or population changed")
    obs=pd.read_csv(root/"edges.csv",usecols=["malicious","time","syscall"],dtype={"malicious":bool}).iloc[TEST:]
    y=obs.malicious.to_numpy()
    t=obs.time.to_numpy(dtype=np.int64)
    with np.load(path) as scores:
        results={k:metrics(y,scores[k],t) for k in scores.files}
    dump(out/"results.json",results)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--dataset",choices=["theia","atlas"],default="theia")
    cli.add_argument("--neighbors",action="store_true")
    cli.add_argument("--profiles",action="store_true",help="Fit the profile transition reviewer alongside the neighbor score")
    cli.add_argument("--reference-rows",type=int,default=400_000)
    cli.add_argument("--extend-fit",action="store_true")
    cli.add_argument("--profile-seed",type=int,default=42)
    cli.add_argument("--service-widths",type=int,nargs="+",default=[],help="Measure complete test replay with these positive millisecond batch widths")
    opts=cli.parse_args()
    if opts.reference_rows<400_000 or any(w<1 for w in opts.service_widths):
        cli.error("The matched reference needs 400,000 or more observations")
    require_run_path(opts.output)
    if opts.output.exists():
        raise FileExistsError(opts.output)
    root=ROOT/"Data/THEIA/E3/darpa_theia_0to24"
    if opts.dataset=="atlas":
        root=ROOT/"Data/ATLASv2/EDR"
    with TemporaryDirectory(dir=opts.output.parent) as tmp,threadpool_limits(1):
        stage=Path(tmp)/"study"
        stage.mkdir()
        build(root,stage,opts.dataset,opts.neighbors or opts.profiles or bool(opts.service_widths),opts.profiles,
              opts.reference_rows,opts.extend_fit,opts.profile_seed,opts.service_widths)
        stage.rename(opts.output)
        evaluate(root,opts.output)
