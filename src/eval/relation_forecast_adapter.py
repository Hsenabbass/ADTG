"""Shared-runner adapter for the fitted relation-count predictor."""
import json
from hashlib import sha256

import numpy as np
import pandas as pd

from src.models.relation_forecast import Postings, RelationMix


class ForecastReplay:
    fields = ("event_idx", "timestamp", "src_id", "dst_id", "relation_id")

    def __init__(self, model):
        self.model = model

    def bind(self, frames):
        self.prefix_rows = len(frames["warmup"]) + len(frames["train"])
        self.events = pd.concat([frames[name][list(self.fields)] for name in ("warmup", "train", "val")],
                                ignore_index=True)
        self.postings = Postings(self.events, self.model.vocabulary)
        self.reset_state()

    def reset_state(self):
        self.cursor = 0

    def checked_end(self, batch):
        end = self.cursor + len(batch)
        if end > len(self.events):
            raise ValueError("The supplied batch exceeds the registered stream")
        for name in self.fields:
            if not np.array_equal(self.events[name].iloc[self.cursor:end], batch[name]):
                raise ValueError("Expected the next registered observations")
        if end and end < len(self.events) and self.events.timestamp.iat[end-1] == self.events.timestamp.iat[end]:
            raise ValueError("A batch must contain complete timestamp groups")
        return end

    def update_state(self, batch):
        self.cursor = self.checked_end(batch)

    def score_and_update(self, batch):
        if not len(batch):
            return np.empty(0, dtype=np.float64)
        if self.cursor < self.prefix_rows:
            raise ValueError("Replay the observed prefix before ranking validation events")
        end = self.checked_end(batch)
        values = self.model.statistics(self.postings, batch)["tail"].to_numpy()
        self.cursor = end
        return values


class RelationForecastAdapter:
    deterministic = True
    checkpoint_suffix = ".json"

    def normalize(self, candidate):
        if candidate["checkpoints"] != [1] or candidate["variant"] != "standard":
            raise ValueError("A fitted relation forecast has one deterministic state")
        settings = candidate["settings"]
        scope = settings.get("scope", "pair")
        if set(settings) - {"scope"} or scope not in ("pair", "actor"):
            raise ValueError("Choose actor or pair scope for the relation forecast")
        return {"scope": scope}

    def fit(self, job, frames, provenance, output, guard):
        guard.check()
        model = RelationMix.fit(frames["warmup"], frames["train"], job["settings"]["scope"])
        name = "checkpoint_1.json"
        state = {"model":model.checkpoint(), "provenance":provenance}
        (output/name).write_text(json.dumps(state, sort_keys=True) + "\n")
        guard.check_artifacts()
        return {"checkpoints":{"1":name}, "fit_events":len(frames["train"])}

    def restore(self, job, path, frames, provenance, guard):
        state = json.loads(path.read_text())
        if state["provenance"] != provenance or state["model"]["scope"] != job["settings"]["scope"]:
            raise ValueError("Relation forecast checkpoint or preparation mismatch")
        return ForecastReplay(RelationMix.restore(state["model"]))

    def bind(self, detector, job, frames):
        detector.bind(frames)

    def fitted_signature(self, detector):
        return sha256(json.dumps(detector.model.checkpoint(), sort_keys=True).encode()).hexdigest()
