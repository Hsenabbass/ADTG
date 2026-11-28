"""Fixed development windows projected from the canonical preparation."""

import numpy as np
import pandas as pd

from src.data.loaders import load_annotations, load_events
from src.data.pipeline import membership_sha256


PARTITION_FIELDS = ("events", "membership_sha256", "start_inclusive", "last_timestamp_inclusive")
# Zero-based canonical training offsets: fit start, validation start, validation stop.
# April and October use the quarter-position rule in the 6.2 record. July is the
# previously registered split and retains its original identity for artifact reuse.
DEVELOPMENT_WINDOWS = {
    "overnight_1_200k": (455459, 655473, 732621),
    "overnight_1_350k": (305473, 655473, 732621),
    "overnight_1_500k": (155490, 655473, 732621),
    "overnight_2_200k": (786856, 986865, 1062420),
    "overnight_2_350k": (636866, 986865, 1062420),
    "overnight_2_500k": (486874, 986865, 1062420),
    "overnight_3_200k": (1088657, 1288657, 1356789),
    "overnight_3_350k": (938659, 1288657, 1356789),
    "overnight_3_500k": (788665, 1288657, 1356789),
    "overnight_4_200k": (1413847, 1613857, 1686907),
    "overnight_4_350k": (1263857, 1613857, 1686907),
    "overnight_4_500k": (1113859, 1613857, 1686907),
    "train_100k_april": (456432, 556432, 576434),
    "train_100k": (912664, 1012664, 1032670),
    "train_100k_october": (1369256, 1469256, 1489265),
    # Extend the fit backward while preserving each original validation block.
    "train_200k_july": (812664, 1012664, 1032670),
    "train_200k_october": (1269256, 1469256, 1489265),
    # Matched presentations at 500K x 2/4 versus 200K x 5/10.
    "train_500k_july": (512664, 1012664, 1032670),
    "train_500k_october": (969256, 1469256, 1489265),
    "train_200k_may_whole_days": (417215, 617225, 694177),
    "train_200k_september_whole_days": (1088657, 1288657, 1356789),
    "train_200k_december": (1546231, 1746231, 1818091),
}


def partition_facts(frame):
    return {
        "events": len(frame),
        "membership_sha256": membership_sha256(frame.event_idx),
        "start_inclusive": str(frame.timestamp.iloc[0]),
        "last_timestamp_inclusive": str(frame.timestamp.iloc[-1]),
    }


def load_study_frames(root, dataset, split, *, include_validation):
    warmup = load_events(root, "warmup", dataset=dataset)
    train = load_events(root, "train", dataset=dataset)
    preparation = warmup.attrs["preparation"]
    if train.attrs["preparation"] != preparation:
        raise ValueError("Mixed canonical preparation identities")
    frames = {"warmup": warmup, "train": train}
    if split == "canonical":
        if include_validation:
            frames["val"] = load_events(root, "val", dataset=dataset)
        return frames

    first, stop, validation_stop = DEVELOPMENT_WINDOWS[split]
    if not 0 <= first < stop < validation_stop <= len(train):
        raise ValueError("Fixed development window falls outside canonical training")
    for offset in (first, stop, validation_stop):
        if 0 < offset < len(train) and train.timestamp.iloc[offset - 1] >= train.timestamp.iloc[offset]:
            raise ValueError("Fixed development boundaries must preserve whole timestamp groups")

    # Treat the pre-fit prefix as warmup so it supplies only history. The model
    # receives the declared fit window as its entire training partition.
    prefix = train.iloc[:first].copy()
    prefix["split"] = pd.Series("warmup", index=prefix.index, dtype=train.split.dtype)
    frames["warmup"] = pd.concat((warmup, prefix), ignore_index=True)
    frames["train"] = train.iloc[first:stop].copy()
    if include_validation:
        validation = train.iloc[stop:validation_stop].copy()
        validation["split"] = pd.Series("val", index=validation.index, dtype=train.split.dtype)
        frames["val"] = validation

    # Canonical context codes were fit over the full training partition.
    # Recode from the selected fit rows, keeping missing and unknown distinct.
    for column in ("role_id", "dept_id"):
        observed = frames["train"][column].to_numpy()
        vocabulary = pd.Index(np.unique(observed[observed >= 0]))
        for frame in frames.values():
            codes = frame[column].to_numpy()
            ranks = vocabulary.get_indexer(codes)
            frame[column] = np.where(ranks >= 0, ranks, np.where(codes == -1, -1, -2)).astype(codes.dtype)
    for frame in frames.values():
        frame.attrs["preparation"] = preparation
    return frames


def load_study_annotations(root, dataset, split, target):
    if split == "canonical":
        labels = load_annotations(root, "val", dataset=dataset)
    else:
        _, stop, validation_stop = DEVELOPMENT_WINDOWS[split]
        labels = load_annotations(root, "train", dataset=dataset).iloc[stop:validation_stop]
    if labels.attrs["preparation"] != target.attrs["preparation"]:
        raise ValueError("Annotations do not match the study preparation")
    if not np.array_equal(labels.event_idx.to_numpy(), target.event_idx.to_numpy()):
        raise ValueError("Annotations do not match the ordered study validation membership")
    return labels
