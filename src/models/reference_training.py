"""Shared chronological fitting and frozen replay for the reference family."""

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from src.data.schema import CANONICAL_DTYPES
from src.models.base import StreamAnomalyDetector, validate_observed_event_dataframe
from src.models.contrasts import ContrastSampler, SamplerConfig
from src.models.history import HistoryConfig, HistoryReplay
from src.models.history_inputs import ModelInput
from src.models.reference import EncoderConfig, ReferenceEncoder
from src.models.reference_controls import TrainingAudit, resolve_weight, training_inputs

CHECKPOINT_VERSION = 1


@dataclass(frozen=True, slots=True)
class ReferenceSchedule:
    epochs: int
    checkpoint_epochs: tuple[int, ...]
    block_targets: int = 256
    chunk_targets: int = 32

    def __post_init__(self):
        if (any(type(value) is not int for value in (self.epochs, self.block_targets, self.chunk_targets))
                or self.epochs < 1 or self.block_targets < 1 or not 1 <= self.chunk_targets <= 32):
            raise ValueError("Use a positive schedule and between 1 and 32 targets per chunk")
        if (not self.checkpoint_epochs
                or any(type(epoch) is not int for epoch in self.checkpoint_epochs)
                or tuple(sorted(set(self.checkpoint_epochs))) != self.checkpoint_epochs
                or self.checkpoint_epochs[0] < 1 or self.checkpoint_epochs[-1] > self.epochs):
            raise ValueError("Declare unique candidate epochs in increasing order within the schedule")


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def event_loss_sum(logits, contrast_counts):
    """Gate E unnormalized sum, with one negative mean per eligible target."""
    if (logits.ndim != 1 or any(count < 0 for count in contrast_counts)
            or logits.numel() != sum(contrast_counts) + len(contrast_counts)):
        raise ValueError("Expected one genuine logit and its contrast logits per target")
    losses = [F.softplus(-group[0]) + F.softplus(group[1:]).mean()
              for group in logits.split([count + 1 for count in contrast_counts])
              if group.numel() > 1]
    return torch.stack(losses).sum() if losses else logits.new_zeros(())


def _optimizer(model):
    matrices, other = [], []
    for parameter in model.parameters():
        (matrices if parameter.ndim == 2 else other).append(parameter)
    return torch.optim.AdamW(
        [{"params": matrices, "weight_decay": 0.0001},
         {"params": other, "weight_decay": 0.0}],
        lr=0.001, betas=(0.9, 0.999), eps=1e-8, foreach=False,
    )


def _finite_logits(logits):
    if not torch.isfinite(logits).all().item():
        raise FloatingPointError("Reference produced a nonfinite logit")
    return logits


class ReferenceDetector(StreamAnomalyDetector):
    """Reference family trainer. A separate restored instance binds frozen replay."""

    def __init__(self, schedule, *, encoder=EncoderConfig(), history=HistoryConfig(),
                 sampler=SamplerConfig(), model_seed=42, device="cpu", provenance=None,
                 guard=None, variant="reference", aux_weight=None):
        if encoder.views != sampler.views:
            raise ValueError("Sampler and encoder must use the same views")
        self.variant = variant
        self.aux_weight = resolve_weight(variant, aux_weight)
        self.schedule = schedule
        self.encoder_config = encoder
        self.history_config = history
        self.sampler_config = sampler
        self.model_seed = model_seed
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "mps"):
            raise ValueError("Reference development supports CPU and Apple MPS")
        self.provenance = dict(provenance or {})
        self.guard = guard or (lambda: None)
        self.model = None
        self.replay = None
        self.scoring_split = "val"
        self.preparation = None
        self.epoch = 0
        self.epoch_stats = []
        self.training_audits = []
        self.training_index_seconds = 0.0

    def get_config(self):
        return {
            "encoder": asdict(self.encoder_config), "history": asdict(self.history_config),
            "sampler": asdict(self.sampler_config), "schedule": asdict(self.schedule),
            "model_seed": self.model_seed, "aux_weight": self.aux_weight, "precision": "float32",
            **({"variant": self.variant} if self.variant != "reference" else {}),
            "optimizer": {"name": "AdamW", "lr": 0.001, "betas": [0.9, 0.999],
                          "eps": 1e-8, "matrix_decay": 0.0001, "clip_norm": 1.0},
        }

    def _new_model(self, vocabularies):
        return ReferenceEncoder(vocabularies, len(self.history_config.windows),
                                config=self.encoder_config, seed=self.model_seed)

    def fit(self, train, *, warmup=None, selection_hook=None, initial_checkpoint=None):
        """The external hook receives independent CPU snapshots at epoch 0 and candidates."""
        if warmup is None or self.model is not None:
            raise ValueError("Fit requires warmup and a fresh reference instance")
        self.guard()
        started = perf_counter()
        replay = HistoryReplay(warmup, train, config=self.history_config)
        self.training_index_seconds = perf_counter() - started
        self.guard()
        self.preparation = replay.preparation
        self.model = self._new_model(replay.categories).to(device=self.device, dtype=torch.float32)
        if initial_checkpoint is not None:
            self._load_initial(initial_checkpoint)
        optimizer = _optimizer(self.model)
        sampler = self._training_sampler(replay)
        if selection_hook is not None:
            selection_hook(0, self.checkpoint())
        self.model.train()
        for epoch in range(1, self.schedule.epochs + 1):
            self.epoch_stats.append(self._fit_epoch(replay, sampler, optimizer, epoch))
            self.epoch = epoch
            if selection_hook is not None and epoch in self.schedule.checkpoint_epochs:
                selection_hook(epoch, self.checkpoint())
        self.model.eval()

    def _training_sampler(self, replay):
        return ContrastSampler(replay, config=self.sampler_config, reuse_fixed=self.schedule.epochs > 1)

    def _load_initial(self, checkpoint):
        current, saved = self.get_config(), checkpoint["config"]
        matching = ("encoder", "history", "sampler", "schedule", "model_seed", "precision", "optimizer")
        if (checkpoint["version"] != CHECKPOINT_VERSION or checkpoint["epoch"] != 0
                or checkpoint["preparation"] != self.preparation
                or checkpoint["vocabularies"] != self.model.vocabularies
                or any(saved[key] != current[key] for key in matching)):
            raise ValueError("Initial checkpoint differs from the matched fit configuration")
        self.model.load_state_dict(checkpoint["weights"], strict=True)

    def _fit_epoch(self, replay, sampler, optimizer, epoch):
        audit = TrainingAudit(epoch)
        self.training_audits.append(audit)
        started = perf_counter()
        replay.reset()
        group = replay.next_group()
        while group and group[0].split == "warmup":
            self.guard()
            replay.commit()
            group = replay.next_group()
        warmup_seconds = perf_counter() - started
        started = perf_counter()
        targets = block_targets = block_eligible = eligible = steps = empty_blocks = 0
        aux_targets = block_aux = contrasts = 0
        loss_sum = aux_sum = 0.0
        parameters = tuple(self.model.parameters())
        aux_grads = [None] * len(parameters)
        optimizer.zero_grad(set_to_none=True)

        def finish_block(end_event):
            self.guard()
            if not block_eligible:
                return 0
            with torch.no_grad():
                for parameter, aux_grad in zip(parameters, aux_grads):
                    if parameter.grad is not None:
                        parameter.grad.div_(block_eligible)
                    if aux_grad is not None:
                        weighted = aux_grad.mul_(self.aux_weight / block_aux)
                        if parameter.grad is None:
                            parameter.grad = weighted
                        else:
                            parameter.grad.add_(weighted)
            torch.nn.utils.clip_grad_norm_(
                parameters, 1.0, error_if_nonfinite=True, foreach=False,
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            aux_grads[:] = [None] * len(parameters)
            audit.record_step(end_event, block_eligible)
            return 1

        examples, counts, aux_positions, aux_negatives, relations = [], [], [], [], []

        def backpropagate():
            nonlocal block_eligible, block_aux, eligible, aux_targets, contrasts, loss_sum, aux_sum
            if not counts:
                return
            logits = _finite_logits(self.model(examples + aux_negatives))
            n_eligible = sum(count > 0 for count in counts)
            if n_eligible:
                loss = event_loss_sum(logits[:len(examples)], counts)
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("Reference family produced a nonfinite event loss")
                loss.backward(retain_graph=bool(aux_negatives))
                loss_sum += loss.detach().item()
            if aux_negatives:
                positions = torch.tensor(aux_positions, device=self.device, dtype=torch.long)
                positive = logits.index_select(0, positions)
                negative = logits[len(examples):]
                aux = (F.softplus(-positive) + F.softplus(negative)).sum()
                if not torch.isfinite(aux).item():
                    raise FloatingPointError("Reference family produced a nonfinite auxiliary loss")
                gradients = torch.autograd.grad(aux, parameters, allow_unused=True)
                for i, gradient in enumerate(gradients):
                    if gradient is not None:
                        if aux_grads[i] is None:
                            aux_grads[i] = gradient
                        else:
                            aux_grads[i].add_(gradient)
                margins = positive.detach().cpu().double() - negative.detach().cpu().double()
                for relation, margin in zip(relations, margins.tolist()):
                    audit.record_difficulty(relation, margin)
                aux_sum += aux.detach().item()
            block_eligible += n_eligible
            block_aux += len(aux_negatives)
            eligible += n_eligible
            aux_targets += len(aux_negatives)
            contrasts += sum(counts)
            for pending in (examples, counts, aux_positions, aux_negatives, relations):
                pending.clear()

        shuffled = self.variant == "shuffled"
        while group:
            if block_targets and block_targets + len(group) > self.schedule.block_targets:
                backpropagate()
                updated = finish_block(group[0].event_idx - 1)
                steps += updated
                empty_blocks += 1 - updated
                block_targets = block_eligible = block_aux = 0
            for event in group:
                self.guard()
                plan = sampler.event_plan(event, epoch=epoch)
                controls = sampler.controls(plan, shuffle=shuffled) if self.aux_weight or shuffled else None
                audit.record(plan, controls)
                event_examples, pair = training_inputs(plan, controls, self.variant)
                if pair is not None and self.aux_weight:
                    aux_positions.append(len(examples))
                    aux_negatives.append(pair[1])
                    relations.append(event.relation)
                examples.extend(event_examples)
                counts.append(len(event_examples) - 1)
                if len(counts) == self.schedule.chunk_targets:
                    backpropagate()
            end_event = group[-1].event_idx
            replay.commit()
            block_targets += len(group)
            targets += len(group)
            audit.committed = targets
            group = replay.next_group()
        if block_targets:
            backpropagate()
            updated = finish_block(end_event)
            steps += updated
            empty_blocks += 1 - updated
        synchronize(self.device)
        audit.complete = True
        return {
            "epoch": epoch, "targets": targets, "eligible_targets": eligible, "contrasts": contrasts,
            "auxiliary_targets": aux_targets, "mean_auxiliary_loss": aux_sum / aux_targets if aux_targets else 0.0,
            "optimizer_steps": steps, "empty_blocks": empty_blocks,
            "mean_event_loss": loss_sum / eligible if eligible else None,
            "warmup_seconds": warmup_seconds, "training_seconds": perf_counter() - started,
        }

    def checkpoint(self):
        if self.model is None:
            raise ValueError("Reference parameters are unavailable")
        synchronize(self.device)
        return {
            "version": CHECKPOINT_VERSION, "epoch": self.epoch,
            "config": self.get_config(), "vocabularies": self.model.vocabularies,
            "preparation": dict(self.preparation), "provenance": dict(self.provenance),
            "weights": {k: v.detach().to("cpu", copy=True) for k, v in self.model.state_dict().items()},
        }

    @classmethod
    def restore(cls, checkpoint, *, device="cpu", guard=None):
        if checkpoint["version"] != CHECKPOINT_VERSION:
            raise ValueError("Unsupported reference checkpoint format")
        config = checkpoint["config"]
        detector = cls(
            ReferenceSchedule(**config["schedule"]), encoder=EncoderConfig(**config["encoder"]),
            history=HistoryConfig(**config["history"]), sampler=SamplerConfig(**config["sampler"]),
            model_seed=config["model_seed"], device=device, provenance=checkpoint["provenance"],
            guard=guard, variant=config.get("variant", "reference"), aux_weight=config["aux_weight"],
        )
        if config != detector.get_config() or checkpoint["epoch"] not in (
            0, *detector.schedule.checkpoint_epochs,
        ):
            raise ValueError("Checkpoint is outside the reference contract or declared schedule")
        detector.model = detector._new_model(checkpoint["vocabularies"])
        detector.model.load_state_dict(checkpoint["weights"], strict=True)
        detector.model.to(device=detector.device, dtype=torch.float32).eval().requires_grad_(False)
        detector.preparation = dict(checkpoint["preparation"])
        detector.epoch = checkpoint["epoch"]
        return detector

    def bind_replay(self, warmup, train, val, *, test=None):
        if self.model is None or self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Scoring needs a separately restored frozen checkpoint")
        replay = HistoryReplay(warmup, train, val, test=test, config=self.history_config)
        if replay.preparation != self.preparation or replay.categories != self.model.vocabularies:
            raise ValueError("Replay differs from the checkpoint preparation or vocabulary")
        self.replay = replay
        self.scoring_split = "test" if test is not None else "val"
        self.reset_state()

    def reset_state(self):
        if self.replay is not None:
            self.replay.reset()
        self._reset_replay_guard()

    def _checked_group(self, frame):
        if self.replay is None:
            raise ValueError("Bind the checkpoint to its development replay first")
        group = self.replay.next_group()
        rows = frame[list(CANONICAL_DTYPES)].itertuples(index=False, name=None)
        expected = ((e.event_idx, e.raw_id, e.time, e.user, e.computer, e.relation,
                     e.action, e.split, e.role, e.department) for e in group)
        incoming = ((idx, raw, time.value, *rest) for idx, raw, time, *rest in rows)
        if len(frame) != len(group) or not all(a == b for a, b in zip(incoming, expected)):
            raise ValueError("Expected the next complete observed timestamp group")
        return group

    def _update_timestamp_group(self, timestamp_group):
        self.guard()
        self._checked_group(timestamp_group)
        self.replay.commit()

    def _checked_batch_end(self, batch):
        validate_observed_event_dataframe(batch, context="ReferenceDetector replay")
        self._check_replay_boundary(batch)
        if not len(batch):
            return None
        if self.replay is None:
            raise ValueError("Bind the checkpoint to its development replay first")
        return self.replay.checked_batch_end(batch, self.guard)

    def update_state(self, batch):
        end = self._checked_batch_end(batch)
        if end is not None:
            self.replay._seek(end)
            self._last_committed_timestamp = batch.timestamp.iloc[-1]

    @torch.inference_mode()
    def _score_inputs(self, inputs):
        """Score already constructed causal inputs within the memory chunk limit."""
        pending, scores = [], []
        for example in inputs:
            pending.append(example)
            if len(pending) == self.schedule.chunk_targets:
                self.guard()
                scores.extend(self._input_scores(pending))
                pending.clear()
        if pending:
            self.guard()
            scores.extend(self._input_scores(pending))
        return np.asarray(scores, dtype=np.float64)

    def _input_scores(self, inputs):
        return torch.sigmoid(-_finite_logits(self.model(inputs))).cpu().tolist()

    def score_and_update(self, batch):
        """Build strictly causal inputs, then score across timestamp groups."""
        end = self._checked_batch_end(batch)
        if end is None:
            return np.empty(0, dtype=np.float64)
        if not batch.split.eq(self.scoring_split).all():
            raise ValueError(f"Frozen scoring requires {self.scoring_split} targets after prefix replay")
        replay = self.replay
        start = replay.committed

        def inputs():
            while replay.committed < end:
                self.guard()
                for event in replay.next_group():
                    yield ModelInput.build(replay, event)
                replay.commit()

        try:
            scores = self._score_inputs(inputs())
        finally:
            replay._seek(start)
        if scores.shape != (len(batch),):
            raise ValueError(f"Expected one score per target, got shape {scores.shape}")
        replay._seek(end)
        self._last_committed_timestamp = batch.timestamp.iloc[-1]
        return scores

    @torch.inference_mode()
    def _score_timestamp_group(self, timestamp_group):
        group = self._checked_group(timestamp_group)
        if any(event.split != self.scoring_split for event in group):
            raise ValueError(f"Frozen scoring requires {self.scoring_split} targets after prefix replay")
        scores = []
        for start in range(0, len(group), self.schedule.chunk_targets):
            self.guard()
            examples = [ModelInput.build(self.replay, event)
                        for event in group[start:start + self.schedule.chunk_targets]]
            logits = _finite_logits(self.model(examples))
            scores.extend(torch.sigmoid(-logits).cpu().tolist())
        return np.asarray(scores, dtype=np.float64)

    @torch.inference_mode()
    def score_disrupted_and_update(self, timestamp_group):
        """Score a separate validation intervention and commit the genuine group."""
        if (self.variant != "proposed" or self.aux_weight <= 0
                or self.model is None or self.model.training or self.scoring_split != "val"):
            raise ValueError("Inference disruption needs a frozen proposed checkpoint")
        group = self._checked_group(timestamp_group)
        sampler = ContrastSampler(self.replay, config=self.sampler_config)
        scores, decisions = [], []
        for start in range(0, len(group), self.schedule.chunk_targets):
            self.guard()
            examples = []
            for event in group[start:start + self.schedule.chunk_targets]:
                genuine, replacement = sampler.inference_disruption(event)
                examples.append(genuine if replacement.input is None else replacement.input)
                decisions.append(replacement.search)
            scores.extend(torch.sigmoid(-_finite_logits(self.model(examples))).cpu().tolist())
        self.update_state(timestamp_group)
        return np.asarray(scores, dtype=np.float64), decisions
