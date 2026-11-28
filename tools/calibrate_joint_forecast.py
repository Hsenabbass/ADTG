"""Calibrate a saved one-hop and dyad-count model on their shared fitting observations."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from src.data.pipeline import sha256
from src.eval.study_splits import load_study_frames, partition_facts
from src.models.base import iter_timestamp_group_batches
from src.models.one_hop_training import OneHopDetector
from src.models.relation_forecast import Postings, RelationMix


def neural_reference(checkpoint, frames, batch_size):
    detector = OneHopDetector.restore(torch.load(checkpoint,map_location="cpu",weights_only=True))
    detector.bind_replay(**frames)
    for batch in iter_timestamp_group_batches(frames["warmup"], batch_size=batch_size):
        detector.update_state(batch)
    parts = [detector.score_and_update(batch) for batch in
             iter_timestamp_group_batches(frames["train"], batch_size=batch_size)]
    scores = np.concatenate(parts)
    if len(scores)!=len(frames["train"]) or not np.isfinite(scores).all():
        raise ValueError("Invalid fit-window neural reference")
    return scores


def fitted_checkpoint(attempt, model, step):
    job = json.loads((attempt/"request.json").read_text())
    done = json.loads((attempt/"result.json").read_text())
    if job["stage"]!="fit" or done["status"]!="complete" or job["model"]!=model:
        raise ValueError(f"Expected a completed {model} fitting attempt")
    filename = done["checkpoints"][str(step)]
    path = attempt/filename
    digest = done["artifacts"][filename]
    if sha256(path)!=digest:
        raise ValueError(f"Checkpoint content differs from the fit record: {path}")
    return job,path,digest


def calibrate(neural_attempt, forecast_attempt, step, output):
    if output.exists():
        raise FileExistsError(output)
    neural, weights, neural_sha = fitted_checkpoint(neural_attempt,"one_hop",step)
    forecast, count_state, count_sha = fitted_checkpoint(forecast_attempt,"relation_forecast",1)
    if any(neural[k]!=forecast[k] for k in ("dataset","split","partitions")):
        raise ValueError("Models must share the same registered stream")
    data_identity = neural["provenance"]["preparation"]
    if forecast["provenance"]["preparation"]!=data_identity or forecast["settings"]["scope"]!="pair":
        raise ValueError("Expected a pair forecast fitted on the same canonical preparation")
    frames = load_study_frames(Path(neural["prepared_root"]),neural["dataset"],neural["split"],
                               include_validation=False)
    if frames["train"].attrs["preparation"]!=data_identity or any(
            partition_facts(frame)!=neural["partitions"][name] for name,frame in frames.items()):
        raise ValueError("Loaded observations differ from the recorded fitting history")
    scores = neural_reference(weights,frames,neural["batch_targets"])
    model = RelationMix.restore(json.loads(count_state.read_text())["model"])
    posts = Postings(pd.concat([frames["warmup"],frames["train"]],ignore_index=True),model.vocabulary)
    rates = model.statistics(posts,frames["train"])["tail"].to_numpy()
    # Publish a complete archive; concurrent invocations cannot overwrite an existing one.
    with NamedTemporaryFile(dir=output.parent) as temporary:
        np.savez_compressed(temporary,neural=scores,change=rates,checkpoint=neural_sha,
                            fit_sha=neural["partitions"]["train"]["membership_sha256"],
                            forecast_checkpoint=count_sha)
        temporary.flush()
        os.link(temporary.name,output)


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("neural_fit_attempt",type=Path)
    parser.add_argument("forecast_fit_attempt",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--step",type=int,required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    calibrate(args.neural_fit_attempt,args.forecast_fit_attempt,args.step,args.output)
