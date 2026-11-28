"""One-hop scorer, chronological fitting, and frozen checkpoint replay."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import isfinite
import os
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.models.base import StreamAnomalyDetector, validate_observed_event_dataframe
from src.models.history import SCOPES, stable_seed
from src.models.one_hop import (
    CURRENT_FIELDS, EDGE_FIELDS, PATH_FIELDS, PATH_MESSAGE_FIELDS, RELATION_NAMES, OneHopConfig, OneHopReplay, OneHopSampler,
    OneHopSampling,
)
from src.models.edge_composition import WIDTH as COMPOSITION_WIDTH
from src.models.partner_allocation import WIDTH_PER_RELATION
from src.models.temporal_rhythm import WIDTH as RHYTHM_WIDTH
from src.models.one_hop_audit import OneHopCrossAudit
from src.models.one_hop_controls import TRAINING_CONTROLS, controlled_plan

CHECKPOINT_FORMAT = "adtg-one-hop-v2.1"


def _execution_device(name):
    device = torch.device(name)
    if device.type not in ("cpu", "mps") or device.index is not None:
        raise ValueError("Use cpu or mps for one-hop execution")
    return device


def _require_backend(device):
    if device.type == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise ValueError("Disable CPU fallback for one-hop MPS execution")
        if not torch.backends.mps.is_available():
            raise RuntimeError("Apple GPU access is unavailable")


@dataclass(frozen=True, slots=True)
class OneHopTraining:
    edge_hidden: int = 16
    edge_output: int = 16
    score_hidden: int = 32
    epochs: int = 1
    block_targets: int = 256
    chunk_targets: int = 64
    learning_rate: float = 0.001
    matrix_decay: float = 0.0001
    clip_norm: float = 1.0
    cross_weight: float = 0.5
    first_target: int = 0
    stop_target: int | None = None

    def __post_init__(self):
        sizes = (self.edge_hidden, self.edge_output, self.score_hidden, self.epochs,
                 self.block_targets, self.chunk_targets)
        if any(type(n) is not int or n <= 0 for n in sizes):
            raise ValueError("Widths, epochs and block/chunk sizes must be positive integers")
        values = (self.learning_rate, self.matrix_decay, self.clip_norm, self.cross_weight)
        if (any(not isfinite(n) for n in values) or self.matrix_decay < 0
                or self.cross_weight < 0 or min(self.learning_rate, self.clip_norm) <= 0):
            raise ValueError("Use a positive learning rate and clipping limit, and nonnegative decay and R weight")
        if (type(self.first_target) is not int or self.first_target < 0
                or (self.stop_target is not None
                    and (type(self.stop_target) is not int or self.stop_target <= self.first_target))):
            raise ValueError("Use a nonempty range of training row offsets")


class OneHopScorer(nn.Module):
    """Average shared edge descriptions within each group and score their joint fit."""

    def __init__(self, vocabularies, relations, config, seed, *, action_recency=False, action_surprise=False, login_hour=False, two_hop=False, path_max=False, activity_change=False, activity_shares=False, rhythm_history=False, partner_allocation=False, edge_composition=False, peer_context=False, query_pool=False, path_attention=False):
        super().__init__()
        self.vocabularies = vocabularies
        self.relations = relations
        self.action_surprise = action_surprise
        self.login_hour = login_hour
        self.two_hop = two_hop
        self.edge_composition = edge_composition
        self.partner_allocation = partner_allocation
        self.rhythm_history = rhythm_history
        self.activity_shares = activity_shares
        self.activity_change = activity_change
        self.path_max = path_max
        self.peer_context = peer_context
        self.query_pool = query_pool
        self.path_attention = path_attention
        self.group_width = config.edge_output
        current_width = CURRENT_FIELDS + sum(len(v) + 2 for v in vocabularies)
        group_scalars = 7 if action_recency else 3
        relation_width = len(SCOPES) * (self.group_width + group_scalars) + 6
        settings = {"device": "cpu", "dtype": torch.float32}
        with torch.random.fork_rng(devices=[]):
            initial_seed = stable_seed("one-hop-v2-init", seed) % (1 << 64)
            torch.random.default_generator.manual_seed(initial_seed)
            self.edge = nn.Sequential(nn.Linear(EDGE_FIELDS, config.edge_hidden, **settings), nn.ReLU(),
                                      nn.Linear(config.edge_hidden, self.group_width, **settings))
            self.head = nn.Sequential(
                nn.Linear(current_width + len(relations) * relation_width, config.score_hidden,
                          **settings),
                nn.ReLU(), nn.Linear(config.score_hidden, 1, **settings),
            )

            extra_fields = int(action_surprise) + 2 * int(login_hour) + int(activity_change) + 4 * int(activity_shares)
            extra_fields += 6 * len(relations) * int(peer_context)
            extra_fields += COMPOSITION_WIDTH * int(edge_composition)
            extra_fields += len(relations) * WIDTH_PER_RELATION * int(partner_allocation)
            extra_fields += RHYTHM_WIDTH * int(rhythm_history)
            if two_hop:
                extra_fields += len(relations) * 2 * PATH_FIELDS
            if path_max:
                self.path_encoder = nn.Sequential(
                    nn.Linear(PATH_MESSAGE_FIELDS, 8, **settings), nn.ReLU(),
                    nn.Linear(8, 8, **settings), nn.ReLU(),
                )
                extra_fields += len(relations) * 2 * 8
            if extra_fields:
                # Start with the exact baseline function and zero the new input column.
                base = self.head[0]
                expanded = nn.Linear(base.in_features + extra_fields, base.out_features, **settings)
                with torch.no_grad():
                    expanded.weight[:, :base.in_features].copy_(base.weight)
                    expanded.weight[:, base.in_features:].zero_()
                    expanded.bias.copy_(base.bias)
                self.head[0] = expanded

            if query_pool:
                self.edge_query = nn.Linear(current_width, self.group_width, **settings)
                nn.init.zeros_(self.edge_query.weight)
                nn.init.zeros_(self.edge_query.bias)
            if path_attention:
                self.path_query = nn.Linear(current_width, 8, **settings)
                nn.init.zeros_(self.path_query.weight)
                nn.init.zeros_(self.path_query.bias)

    @staticmethod
    def _attention(messages, ids, queries, group_count):
        # Bound the scaled dot products for finite normalization on CPU float32.
        logits = (messages * queries.index_select(0,ids)).sum(1) / messages.shape[1]**.5
        weights = torch.exp(logits.clamp(-12,12))
        totals = weights.new_zeros(group_count).index_add(0,ids,weights)
        normalized = weights / totals.index_select(0,ids)
        return messages.new_zeros((group_count,messages.shape[1])).index_add(0,ids,messages*normalized[:,None])

    def _pool_paths(self, blocks, n_inputs, current=None):
        groups = [rows for block in blocks for rows in block.path_groups]
        weight = self.head[0].weight
        pooled = weight.new_zeros((len(groups), 8))
        lengths = [len(rows) for rows in groups]
        if sum(lengths):
            rows = weight.new_tensor([row for group in groups for row in group])
            ids = torch.from_numpy(np.repeat(np.arange(len(groups)), lengths)).to(weight.device)
            messages = self.path_encoder(rows)
            if self.path_attention:
                queries = self.path_query(current).repeat_interleave(len(self.relations)*2,dim=0)
                pooled = self._attention(messages,ids,queries,len(groups))
            else:
                pooled = pooled.scatter_reduce(0, ids[:, None].expand_as(messages), messages, reduce="amax")
        return pooled.reshape(n_inputs, -1)

    def features(self, inputs):
        if not inputs or any(tuple(block.name for block in item.relations) != self.relations
                             for item in inputs):
            raise ValueError("Expected nonempty inputs in the checkpoint's relation order")
        blocks = [block for item in inputs for block in item.relations]
        groups = [group for block in blocks for group in block.groups]
        lengths = np.asarray([len(group.rows) for group in groups], dtype=np.int64)
        weight = self.head[0].weight
        sums = self.head[0].weight.new_zeros((len(groups), self.group_width))
        current = sums.new_tensor([item.current for item in inputs])
        if lengths.sum():
            rows = np.concatenate([group.rows for group in groups])
            group_ids = torch.from_numpy(np.repeat(np.arange(len(groups)), lengths)).to(weight.device)
            packed = torch.from_numpy(rows).to(weight)
            messages = self.edge(packed)
            if self.query_pool:
                queries = self.edge_query(current).repeat_interleave(len(self.relations)*len(SCOPES),dim=0)
                sums = self._attention(messages,group_ids,queries,len(groups))
            else:
                sums = sums.index_add(0, group_ids, messages)
        sizes = torch.from_numpy(lengths.clip(min=1)).to(weight).unsqueeze(1)
        means = sums if self.query_pool else sums / sizes
        scalars = sums.new_tensor([group.scalars for group in groups])
        summaries = torch.cat((means, scalars), dim=1).reshape(len(blocks), -1)
        elapsed = sums.new_tensor([block.elapsed for block in blocks])
        history = torch.cat((summaries, elapsed), dim=1).reshape(len(inputs), -1)
        parts = [current, history]
        if self.action_surprise:
            parts.append(sums.new_tensor([item.surprise for item in inputs]).unsqueeze(1))
        if self.login_hour:
            parts.append(sums.new_tensor([item.login_hour for item in inputs]))
        if self.two_hop:
            parts.append(sums.new_tensor([block.paths for block in blocks]).reshape(len(inputs), -1))
        if self.path_max:
            parts.append(self._pool_paths(blocks, len(inputs), current))
        if self.activity_change:
            parts.append(sums.new_tensor([item.change for item in inputs]).unsqueeze(1))
        if self.activity_shares:
            parts.append(sums.new_tensor([item.shares for item in inputs]))
        if self.rhythm_history:
            parts.append(sums.new_tensor([item.rhythm for item in inputs]))
        if self.partner_allocation:
            parts.append(sums.new_tensor([item.allocation for item in inputs]))
        if self.edge_composition:
            parts.append(sums.new_tensor([item.composition for item in inputs]))
        if self.peer_context:
            parts.append(sums.new_tensor([b.peer for b in blocks]).reshape(len(inputs),-1))
        return torch.cat(parts, dim=1)

    def forward(self, inputs):
        logits = self.head(self.features(inputs)).squeeze(1)
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("One-hop scorer produced a nonfinite logit")
        return logits


def _paired_sum(genuine, changed):
    return (F.softplus(-genuine) + F.softplus(changed)).sum()


def _chunk_losses(model, plans):
    """Score each eligible genuine input once, reusing its logit for a valid swap."""
    event_count = len(plans)
    swapped = [(i, plan.swap.input) for i, plan in enumerate(plans) if plan.swap.input is not None]
    altered_inputs = []
    counts = []
    for plan in plans:
        valid = [alt.input for _, alt in plan.exercises if alt.input is not None]
        altered_inputs.extend(valid)
        counts.append(len(valid))
    stop = event_count + len(altered_inputs)
    logits = model([plan.genuine for plan in plans] + altered_inputs + [item for _, item in swapped])
    genuine, altered = logits[:event_count], logits[event_count:stop]
    if len(altered_inputs) == event_count:
        event_loss = _paired_sum(genuine, altered)
    else:
        weights = altered.new_tensor([1 / n for n in counts for _ in range(n)])
        event_loss = F.softplus(-genuine).sum() + torch.dot(F.softplus(altered), weights)
    if not swapped:
        return event_loss, logits.new_zeros(()), logits.new_empty(0)
    original = genuine[[i for i, _ in swapped]]
    replacements = logits[stop:]
    margins = original.detach().cpu().double() - replacements.detach().cpu().double()
    return event_loss, _paired_sum(original, replacements), margins


class OneHopDetector(StreamAnomalyDetector):
    """Fit the proposed model and score with a separately restored instance."""

    def __init__(self, *, training=OneHopTraining(), history=OneHopConfig(),
                 sampling=OneHopSampling(), provenance=None, guard=None, device="cpu",
                 control="standard"):
        if control not in TRAINING_CONTROLS or (control != "standard" and not training.cross_weight):
            raise ValueError("A matched control requires a supported control name and positive R weight")
        if sampling.all_event_families and control in ("shuffled", "shuffle_support_r_on"):
            raise ValueError("Shuffled-history controls require a donor for each ordinary alteration")
        self.training = training
        self.history = history
        self.sampling = sampling
        self.control = control
        self.provenance = dict(provenance or {})
        self.guard = guard or (lambda: None)
        self.device = self.fit_device = _execution_device(device)
        self.model = None
        self.replay = None
        self.epoch = 0
        self._checkpoint_ready = False
        self.epoch_stats = []
        self.index_seconds = None
        self.preparation = None
        self.initial_weights_sha256 = None
        self.disruption = None
        self.disruption_audit = None

    def get_config(self):
        config = {
            "training": asdict(self.training), "history": asdict(self.history),
            "sampling": asdict(self.sampling), "precision": "float32", "device": self.fit_device.type,
            "optimizer": {"name": "AdamW", "betas": (0.9, 0.999), "epsilon": 1e-8,
                          "bias_decay": 0.0},
        }
        for key in ("peer_context","query_pool","path_attention","spaced_history"):
            if not config["history"][key]:
                del config["history"][key]
        if not config["sampling"]["context_probability"]:
            del config["sampling"]["context_probability"]
        if not self.history.edge_composition:
            del config["history"]["edge_composition"]
        if not self.history.partner_allocation:
            del config["history"]["partner_allocation"]
        if not self.history.rhythm_history:
            del config["history"]["rhythm_history"]
        if not self.sampling.matched_timing:
            del config["sampling"]["matched_timing"]
        if not self.history.activity_shares:
            del config["history"]["activity_shares"]
        if not self.history.activity_change:
            del config["history"]["activity_change"]
        if not self.history.path_max:
            del config["history"]["path_max"]
        if not self.history.two_hop:
            del config["history"]["two_hop"]
        if not self.history.login_hour:
            del config["history"]["login_hour"]
        if not self.history.action_surprise:
            del config["history"]["action_surprise"]
        if not self.history.action_recency:
            # Keep the original checkpoint representation for the default encoder.
            del config["history"]["action_recency"]
        if self.sampling.device_donor_attempts is None:
            del config["sampling"]["device_donor_attempts"]
        if not self.sampling.familiar_probability:
            del config["sampling"]["familiar_probability"]
        if not self.sampling.all_event_families:
            del config["sampling"]["all_event_families"]
        if self.control != "standard":
            config["control"] = self.control
        return config

    def _new_model(self, vocabularies):
        return OneHopScorer(vocabularies, self.history.relations, self.training,
                            self.sampling.seed, action_recency=self.history.action_recency,
                            action_surprise=self.history.action_surprise, login_hour=self.history.login_hour,
                            two_hop=self.history.two_hop, path_max=self.history.path_max,
                            activity_change=self.history.activity_change,
                            activity_shares=self.history.activity_shares, rhythm_history=self.history.rhythm_history,
                            partner_allocation=self.history.partner_allocation,
                            edge_composition=self.history.edge_composition, peer_context=self.history.peer_context,
                            query_pool=self.history.query_pool, path_attention=self.history.path_attention).to(self.device)

    def fit(self, train, *, warmup=None, selection_hook=None):
        if self.model is not None or warmup is None:
            raise ValueError("Fit requires warmup and a fresh one-hop detector")
        _require_backend(self.device)
        self.guard()
        started = perf_counter()
        replay = OneHopReplay(warmup, train, config=self.history)
        self.index_seconds = perf_counter() - started
        self.guard()
        start = self.training.first_target
        stop = len(train) if self.training.stop_target is None else self.training.stop_target
        if start >= stop or stop > len(train):
            raise ValueError("Target window falls outside the training partition")
        for offset in (start, stop):
            if 0 < offset < len(train) and train.timestamp.iloc[offset - 1] == train.timestamp.iloc[offset]:
                raise ValueError("Target window must contain complete timestamp groups")
        self.preparation = replay.preparation
        if self.provenance.get("preparation", self.preparation) != self.preparation:
            raise ValueError("Fitting data differs from the declared preparation")
        self.model = self._new_model(replay.categories)
        initial = sha256()
        for name, weight in self.model.state_dict().items():
            initial.update(name.encode())
            initial.update(weight.detach().cpu().numpy().tobytes())
        self.initial_weights_sha256 = initial.hexdigest()
        matrices, biases = [], []
        for parameter in self.model.parameters():
            (matrices if parameter.ndim == 2 else biases).append(parameter)
        optimizer = torch.optim.AdamW(
            [{"params": matrices, "weight_decay": self.training.matrix_decay},
             {"params": biases, "weight_decay": 0.0}],
            lr=self.training.learning_rate, betas=(0.9, 0.999), eps=1e-8, foreach=False,
        )
        sampler = OneHopSampler(replay, config=self.sampling)
        self._checkpoint_ready = True
        if selection_hook is not None:
            selection_hook(0, self.checkpoint())
        for epoch in range(1, self.training.epochs + 1):
            self._checkpoint_ready = False
            self.epoch_stats.append(self._fit_epoch(replay, sampler, optimizer, epoch,
                                                    len(warmup) + start, len(warmup) + stop))
            self.epoch = epoch
            self._checkpoint_ready = True
            if selection_hook is not None:
                selection_hook(epoch, self.checkpoint())
        self.model.eval()

    def _fit_epoch(self, replay, sampler, optimizer, epoch, start, stop):
        began = perf_counter()
        replay.reset()
        # The indexed prefix contains only validated original observations.
        replay._seek(start)
        prefix_seconds = perf_counter() - began
        attempts = Counter()
        cross_audit = OneHopCrossAudit()
        control_audits = {}
        ordinary_plan, trained_targets, auxiliary_targets, optimizer_boundaries = (sha256() for _ in range(4))
        steps = empty_blocks = event_count = cross_count = block_size = 0
        event_sum = cross_sum = sampling_seconds = optimization_seconds = 0.0
        plans = []
        while replay.committed < stop:
            before = perf_counter()
            group = replay.next_group()
            for event in group:
                self.guard()
                plan = sampler.plan(event, epoch=epoch, include_swap=bool(self.training.cross_weight))
                for family, exercise in plan.exercises:
                    altered = exercise.event
                    description = None if altered is None else (altered.computer, altered.time, altered.action)
                    if altered is not None and self.sampling.context_probability:
                        description += (altered.role, altered.department)
                    _digest_row(ordinary_plan, (event.event_idx, family, description))
                plan, paths = controlled_plan(sampler, plan, self.control)
                for name, path in paths:
                    if name not in control_audits:
                        control_audits[name] = OneHopCrossAudit()
                    control_audits[name].record(path)
                self._record_attempts(attempts, plan)
                cross_audit.record(plan)
                if plan.alteration.input is not None:
                    plans.append(plan)
                    _digest_row(trained_targets, event.event_idx)
                    if plan.swap.input is not None:
                        _digest_row(auxiliary_targets, event.event_idx)
            replay.commit()
            block_size += len(group)
            sampling_seconds += perf_counter() - before
            if block_size >= self.training.block_targets or replay.committed == stop:
                before = perf_counter()
                n_cross = sum(plan.swap.input is not None for plan in plans)
                if plans:
                    _digest_row(optimizer_boundaries, (replay.committed, len(plans)))
                    event_loss, cross_loss = self._step(optimizer, plans, n_cross, cross_audit)
                    event_sum += event_loss
                    cross_sum += cross_loss
                    steps += 1
                else:
                    empty_blocks += 1
                event_count += len(plans)
                cross_count += n_cross
                plans.clear()
                block_size = 0
                optimization_seconds += perf_counter() - before
        return {
            "epoch": epoch, "targets": stop - start, "event_eligible": event_count,
            "cross_eligible": cross_count, "optimizer_steps": steps, "empty_blocks": empty_blocks,
            "mean_event_loss": event_sum / event_count if event_count else None,
            "mean_cross_loss": cross_sum / cross_count if cross_count else 0.0,
            "prefix_seconds": prefix_seconds, "sampling_seconds": sampling_seconds,
            "optimization_seconds": optimization_seconds,
            "sampling_audit": [{"relation": kind, "exercise": task, "metric": metric, "count": n}
                               for (kind, task, metric), n in sorted(attempts.items())],
            "cross_audit": cross_audit.report(),
            "control_audits": {name: audit.report() for name, audit in control_audits.items()},
            "event_plan_sha256": ordinary_plan.hexdigest(),
            "training_targets_sha256": trained_targets.hexdigest(),
            "auxiliary_targets_sha256": auxiliary_targets.hexdigest(),
            "optimizer_boundaries_sha256": optimizer_boundaries.hexdigest(),
        }

    @staticmethod
    def _record_attempts(audit, plan):
        relation = RELATION_NAMES[plan.event.relation]
        for family, exercise in (*plan.exercises, ("R", plan.swap)):
            if exercise.timing_route:
                audit[relation, family, exercise.timing_route] += 1
            if exercise.destination_route:
                audit[relation, family, exercise.destination_route] += 1
                if exercise.input is not None and exercise.input.relations[tuple(b.name for b in exercise.input.relations).index(relation)].prefix_counts[0]:
                    audit[relation, family, "accepted_known_destination"] += 1
            search = exercise.search
            audit[relation, family, search.outcome] += 1
            audit[relation, family, "attempts"] += search.attempts
            for reason, count in search.rejections:
                audit[relation, family, f"rejected_{reason}"] += count

    def _step(self, optimizer, plans, n_cross, cross_audit):
        optimizer.zero_grad(set_to_none=True)
        event_total = cross_total = 0.0
        for start in range(0, len(plans), self.training.chunk_targets):
            self.guard()
            chunk = plans[start:start + self.training.chunk_targets]
            event, cross, margins = _chunk_losses(self.model, chunk)
            loss = event / len(plans)
            if n_cross:
                loss = loss + (self.training.cross_weight / n_cross) * cross
            if not torch.isfinite(loss).item():
                raise FloatingPointError("One-hop training produced a nonfinite loss")
            loss.backward()
            swapped_relations = (plan.event.relation for plan in chunk if plan.swap.input is not None)
            for relation, margin in zip(swapped_relations, margins.tolist(), strict=True):
                cross_audit.record_margin(relation, margin)
            event_total += event.detach().item()
            cross_total += cross.detach().item()
        self.guard()
        nn.utils.clip_grad_norm_(self.model.parameters(), self.training.clip_norm,
                                error_if_nonfinite=True, foreach=False)
        optimizer.step()
        if any(not torch.isfinite(p).all().item() for p in self.model.parameters()):
            raise FloatingPointError("One-hop optimizer produced nonfinite parameters")
        return event_total, cross_total

    def checkpoint(self):
        if not self._checkpoint_ready:
            raise ValueError("A one-hop checkpoint requires initialization or a completed epoch")
        return {
            "format": CHECKPOINT_FORMAT, "epoch": self.epoch, "config": self.get_config(),
            "vocabularies": self.model.vocabularies, "preparation": dict(self.preparation),
            "provenance": deepcopy(self.provenance),
            "weights": {name: value.detach().cpu().clone()
                        for name, value in self.model.state_dict().items()},
        }

    @classmethod
    def restore(cls, checkpoint, *, guard=None, device=None):
        if checkpoint["format"] != CHECKPOINT_FORMAT:
            raise ValueError("Unsupported one-hop checkpoint format")
        config = checkpoint["config"]
        detector = cls(training=OneHopTraining(**config["training"]),
                       history=OneHopConfig(**config["history"]),
                       sampling=OneHopSampling(**config["sampling"]),
                       provenance=checkpoint["provenance"], guard=guard, device=config["device"],
                       control=config.get("control", "standard"))
        epoch = checkpoint["epoch"]
        if config != detector.get_config() or type(epoch) is not int or not 0 <= epoch <= detector.training.epochs:
            raise ValueError("Checkpoint differs from the one-hop training contract")
        detector.preparation = dict(checkpoint["preparation"])
        if detector.provenance.get("preparation", detector.preparation) != detector.preparation:
            raise ValueError("Checkpoint has inconsistent preparation identities")
        detector.epoch = epoch
        if device is not None:
            detector.device = _execution_device(device)
        _require_backend(detector.device)
        detector.model = detector._new_model(checkpoint["vocabularies"])
        detector.model.load_state_dict(checkpoint["weights"], strict=True)
        if any(not torch.isfinite(p).all().item() for p in detector.model.parameters()):
            raise FloatingPointError("One-hop checkpoint has nonfinite parameters")
        detector.model.eval().requires_grad_(False)
        detector._checkpoint_ready = True
        return detector

    def bind_replay(self, warmup, train, val=None, *, test=None):
        if self.model is None or any(p.requires_grad for p in self.model.parameters()) or self.model.training:
            raise ValueError("Scoring requires a separately restored frozen one-hop checkpoint")
        self.guard()
        replay = OneHopReplay(warmup, train, val, test=test, config=self.history)
        self.guard()
        if replay.preparation != self.preparation or replay.categories != self.model.vocabularies:
            raise ValueError("Replay differs from checkpoint preparation or vocabularies")
        self.replay = replay
        self.disruption = None
        self.scoring_split = "test" if test is not None else ("val" if val is not None else "train")
        self.reset_state()

    def reset_state(self):
        if self.replay is not None:
            self.replay.reset()
        self._reset_replay_guard()
        self.disruption_audit = OneHopCrossAudit() if self.disruption is not None else None

    def enable_inference_disruption(self, seed):
        """Use a separate frozen scoring instance for the inference sensitivity."""
        if self.replay is None or self.replay.committed != 0 or self.scoring_split == "train":
            raise ValueError("Enable disruption on a freshly bound frozen validation/test replay")
        self.disruption = OneHopSampler(self.replay, config=replace(self.sampling, seed=seed))
        self.disruption_audit = OneHopCrossAudit()

    def _checked_end(self, batch):
        validate_observed_event_dataframe(batch, context="OneHopDetector replay")
        if not len(batch):
            return
        self._check_replay_boundary(batch)
        if self.replay is None:
            raise ValueError("Bind a frozen replay before updating history")
        return self.replay.checked_batch_end(batch, self.guard)

    def update_state(self, batch):
        end = self._checked_end(batch)
        if end is not None:
            self.replay._seek(end)
            self._last_committed_timestamp = batch.timestamp.iloc[-1]

    def _update_timestamp_group(self, group):
        self.update_state(group)

    def _score_timestamp_group(self, group):
        self._checked_end(group)
        return self._score_group(self.replay.next_group())

    @torch.inference_mode()
    def _score_group(self, events):
        if not events or events[0].split != self.scoring_split:
            raise ValueError(f"Frozen scoring expects the {self.scoring_split} target after replay")
        scores = []
        for start in range(0, len(events), self.training.chunk_targets):
            self.guard()
            inputs = [self._inference_input(event) for event in events[start:start + self.training.chunk_targets]]
            scores.extend(torch.sigmoid(-self.model(inputs)).cpu().tolist())
        return np.asarray(scores, dtype=np.float64)

    def _inference_input(self, event):
        genuine = self.replay.build(event)
        if self.disruption is None:
            return genuine
        other = next(block.name for block in genuine.relations if block.name != RELATION_NAMES[event.relation])
        swap = self.disruption.swap_history(
            event, genuine, other, epoch=0, stream="inference", history_end=self.replay.training_end
        )
        self.disruption_audit.record_swap(event, genuine, swap, "inference")
        return genuine if swap.input is None else swap.input

    def score_and_update(self, batch):
        end = self._checked_end(batch)
        if end is None:
            return np.empty(0, dtype=np.float64)
        start = self.replay.committed
        scores = np.empty(len(batch), dtype=np.float64)
        scored = 0
        try:
            while self.replay.committed < end:
                group = self.replay.next_group()
                scores[scored:scored + len(group)] = self._score_group(group)
                self.replay.commit()
                scored += len(group)
        except Exception:
            self.replay._seek(start)
            raise
        self._last_committed_timestamp = batch.timestamp.iloc[-1]
        return scores


def _digest_row(digest, row):
    digest.update(json.dumps(row, separators=(",", ":")).encode())
    digest.update(b"\n")
