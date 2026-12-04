"""Materialize and verify the shared M3 event stream and separate evaluator inputs."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from file_context import ACTIONS, sha256
from prepare_m1_splits import MARKS, SOURCE_HASHES, read_answers, read_observations, timestamp
from run_m1_atlas import DATA as ATLAS, read_export
from run_m1_spedia import SOURCE_SHA256, FIT_STOP, VAL_STOP, EVENTS, load_observations, labels_for

LOCAL = ROOT / "local_data/m3-benchmark-v1"
MANIFEST = Path(__file__).with_name("m3-benchmark-v1.json")
SIZES = {"cert": (341674, 73214, 73218), "atlas": (612501, 131250, 131250),
         "spedia": (FIT_STOP, VAL_STOP - FIT_STOP, EVENTS - VAL_STOP)}


def bipartite(frame):
    src, users = pd.factorize(frame.user)
    dst, _ = pd.factorize(frame.pc)
    return src + 1, dst + len(users) + 1


def event_data(name):
    if name == "cert":
        start, end = map(timestamp, ("2010-05-24", "2010-08-02"))
        frame = read_observations(ROOT / "Data/CERT/r5.2", start, end)
        annotations = read_answers(ROOT / "Data/CERT/answers", start, end, frame)
        ids = pd.MultiIndex.from_frame(frame[["relation", "id"]])
        member = ids.get_indexer(pd.MultiIndex.from_frame(annotations[["relation", "id"]]))
        assert np.all(member >= 0)
        evaluation = {"label": np.isin(np.arange(len(frame)), member),
                      "event_row": member, "case": annotations.case_id.to_numpy(dtype=str)}
        vocab = ACTIONS
        keys = frame.relation.str.cat(frame.id, sep=":").to_numpy(dtype=str)
        extra = {mark: frame[mark].eq("True").to_numpy() for mark in MARKS}
        hashes = SOURCE_HASHES
        clock = frame.timestamp.to_numpy()
    else:
        path = ROOT / "Data/SPEDIA/v2/logs_SPEDIA_annotated_en.csv"
        assert sha256(path) == SOURCE_SHA256
        frame, vocab, _ = load_observations(path)
        if frame.pc.nunique() != 83:
            raise ValueError("Expected all 83 SPEDIA agents")
        clock = frame.time.to_numpy()
        keys = frame.id.to_numpy(dtype=str)
        evaluation = {"label": labels_for(path, keys).astype(np.int8)}
        hashes, extra = {"source": SOURCE_SHA256}, {}
    relations = sorted(frame.relation.unique())
    src, dst = bipartite(frame)
    obs = dict(time=clock, source=src, target=dst, relation=pd.Categorical(frame.relation, relations).codes,
               action=pd.MultiIndex.from_tuples(vocab).get_indexer(list(zip(frame.relation,frame.activity))),
               **extra)
    assert obs["action"].min() >= 0 and len(np.unique(keys)) == len(frame)
    evaluation["tie_key"] = keys
    return obs, evaluation, dict(relations=relations, actions=list(vocab), source_sha256=hashes,
                                 ticks_per_second=1, label_unit="event")


def atlas_data():
    data, _, cases, _, hashes = read_export(ATLAS)
    begin = np.searchsorted(data.time, data.time[-875000])
    ids, inverse = np.unique(np.r_[data.source[begin:],data.target[begin:]], return_inverse=True)
    src, dst = np.split(inverse + 1, 2)
    kinds = np.r_[-1, data.node_types[ids]]
    obs = dict(time=data.time[begin:], source=src, target=dst, relation=data.relation[begin:],
               action=data.relation[begin:], node_type=kinds)
    seen = set(ids)
    membership = [(np.searchsorted(ids, node)+1, case) for case, group in sorted(cases.items())
                  for node in sorted(seen.intersection(group))]
    nodes, scenarios = zip(*membership)
    evaluation = dict(label=np.isin(np.arange(len(kinds)), nodes), node=np.asarray(nodes),
                      scenario=np.array(scenarios), tie_key=np.arange(begin, len(data.time)))
    return obs, evaluation, dict(relations=list(data.relation_names), actions=list(data.relation_names),
                                 source_sha256=hashes, ticks_per_second=1000, label_unit="node")


def prepare(name, folder):
    obs, evaluation, meta = atlas_data() if name == "atlas" else event_data(name)
    times = obs["time"]
    train, val, test = SIZES[name]
    cuts = [0, train, train+val, len(times)]
    assert len(times) == train+val+test and np.all(times[1:] >= times[:-1])
    assert all(times[k-1] < times[k] for k in cuts[1:3])
    assert np.isin(evaluation["label"], [0, 1]).all()
    support = {}
    for split, lo, hi in zip(("train","validation","test"), cuts[:-1], cuts[1:]):
        ids = (np.unique(np.r_[obs["source"][lo:hi], obs["target"][lo:hi]])
               if name == "atlas" else np.arange(lo,hi))
        labels = evaluation["label"][ids]
        support[split] = dict(events=hi-lo, units=len(ids), positives=int(labels.sum()),
                              first_tick=int(times[lo]), last_tick=int(times[hi-1]))
    folder.mkdir()
    paths = {}
    for key, values in (("observations",obs),("evaluation",evaluation)):
        path = folder / (key+".npz")
        np.savez_compressed(path, **values)
        paths[path.name] = sha256(path)
        with np.load(path, allow_pickle=False) as saved:
            for field in values:
                np.testing.assert_array_equal(saved[field], values[field])
    return dict(**meta, boundaries=cuts, splits=support, files=paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        for name, entry in json.loads(MANIFEST.read_text())["datasets"].items():
            for filename, digest in entry["files"].items():
                if sha256(LOCAL / name / filename) != digest:
                    raise ValueError(f"Digest mismatch for {name}/{filename}")
        print("Verified all six prepared files.")
        return
    if LOCAL.exists():
        raise FileExistsError(f"{LOCAL} already exists. Use --verify.")
    LOCAL.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=LOCAL.parent) as staging:
        staged = Path(staging) / "data"
        staged.mkdir()
        records = {name: prepare(name, staged/name) for name in SIZES}
        meta = dict(version=LOCAL.name, primary_metric="AUROC", alerts_per_day=100, datasets=records)
        encoded = json.dumps(meta, indent=2, sort_keys=True)+"\n"
        if MANIFEST.exists() and MANIFEST.read_text() != encoded:
            raise ValueError("Rebuilt samples differ from the frozen manifest")
        staged.rename(LOCAL)
        if not MANIFEST.exists():
            MANIFEST.write_text(encoded)
        for name, entry in records.items():
            print(name, entry["splits"])


if __name__ == "__main__":
    main()
