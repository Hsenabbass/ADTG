"""Restore the training contract for a saved forest-guided CERT TGN."""

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np

from file_context import sha256
import m2_forest_sampler as sampler
import matched_r_training as tgn
from prepare_m1_splits import DAILY_BUDGET
from three_relation_study import EPOCHS, SEED


def sampler_components(standard, joint, component):
    """Keep both halves of the previous replay dependency union for a factorial comparison."""
    if not np.array_equal(standard.ordinary_valid,joint.ordinary_valid) or not np.array_equal(standard.r_relation,joint.r_relation):
        raise ValueError("A component comparison requires identical ordinary and R eligibility")
    if component == "joint":
        return joint, standard
    if component == "standard":
        return standard, joint
    ordinary_only = replace(standard, ordinary=joint.ordinary)
    r_only = replace(joint, ordinary=standard.ordinary)
    if component == "ordinary":
        return ordinary_only, r_only
    if component == "r":
        return r_only, ordinary_only
    raise ValueError("Unknown sampler component")


@dataclass(frozen=True)
class GuidedRun:
    path: Path
    pair: str
    contract_sha256: str
    config: sampler.ForestSamplerConfig
    arm: str
    split_rows: tuple[int, ...]

    @classmethod
    def read(cls, path, manifest_sha256):
        contract_path = path / "contract.json"
        contract = json.loads(contract_path.read_text())
        if (contract["manifest_sha256"] != manifest_sha256 or contract["daily_budget"] != DAILY_BUDGET
                or contract["seed"] != SEED or contract["epochs"] != EPOCHS or contract["r_weight"] != tgn.R_WEIGHT):
            raise ValueError("The forest sampler run uses a different CERT contract")
        # The original pilot predates the configuration keys and used full R-only guidance.
        config = sampler.ForestSamplerConfig(guide_ordinary=contract.get("guide_ordinary", False),
                                             guide_r=contract.get("guide_r", True),
                                             guided_fraction=contract.get("guided_fraction", 1.0))
        if len(config.arms) != 2 or config.guided_fraction <= 0:
            raise ValueError("Use a run with a trained forest-guided R-on arm")
        return cls(path, contract["pair"], sha256(contract_path), config, config.arms[1],
                   tuple(contract["split_rows"]))

    def frozen_fit(self, first, stop, total):
        if self.split_rows != (first, stop - first, total - stop):
            raise ValueError("The forest sampler's saved split differs from the loaded fold")
        name = f"tgn-{self.arm}"
        source = self.path / name
        fit = json.loads((source / "fit.json").read_text())
        combined = json.loads((self.path / "fits.json").read_text())
        if (fit != combined[name] or fit["checkpoint"] != "checkpoint.pt" or fit["selected_epoch"] != EPOCHS
                or fit["r_weight"] != tgn.R_WEIGHT or sha256(source / "checkpoint.pt") != fit["checkpoint_sha256"]
                or sha256(source / "scores.npy") != fit["score_sha256"]):
            raise ValueError("The saved forest-guided checkpoint or its scores differ from the frozen fit")
        return source, fit

    def training(self, index, events, query, fields, genuine, shape, first, stop, fit, *, component="joint"):
        references = sampler.rarity_references(index, events, query, genuine, first) if self.config.guide_r else ()
        ordinary = (sampler.ordinary_rarity_references(index, events, genuine, first)
                    if self.config.guide_ordinary else ())
        for ref in (*references, *ordinary):
            ref.forest.fit(ref.reference)
        plans, audit = sampler.matched_plans(index, events, query, fields, genuine, first, stop, references,
                                             config=self.config, ordinary_references=ordinary)
        saved_path = self.path / "donor-audit.json"
        saved = json.loads(saved_path.read_text())
        for key in ("fit_targets", "accepted", "changed_donors", "eligible_pool_sha256"):
            if key in saved and audit[key] != saved[key]:
                raise ValueError(f"The reconstructed forest donor audit differs in {key}")
        if self.config.guide_ordinary and audit["ordinary"] != saved["ordinary"]:
            raise ValueError("The reconstructed ordinary guidance differs from the saved audit")
        for relation, targets in saved["by_replacement_then_focal"].items():
            for focal, values in targets.items():
                for key in ("accepted", "changed_donors"):
                    if audit["by_replacement_then_focal"][relation][focal][key] != values[key]:
                        raise ValueError(f"The reconstructed {focal} to {relation} donor counts differ")
        if component != "joint" and not (self.config.guide_ordinary and self.config.guide_r):
            raise ValueError("The factorial control requires a sampler run guiding both families")
        control_key = self.config.arms[0]
        plan, alternate = sampler_components(plans[control_key], plans[self.arm], component)
        plans = {self.arm: plan, control_key: alternate}
        trace = fit["trace"][-1]
        if (int(plan.ordinary_valid.sum()) != trace["ordinary"]
                or int(np.sum(plan.r_relation >= 0)) != trace["cross"]):
            raise ValueError("The replay contrast populations differ from the saved TGN fit")
        tape = sampler.training_tape(events, shape, first, stop, plans, self.arm)
        return plan, tape
